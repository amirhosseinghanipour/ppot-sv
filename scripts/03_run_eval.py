"""Evaluates all scorers on cached prototypes; tunes on the speaker-disjoint dev split only."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ppot_sv.codebook import Codebook, PrototypeCache, codebook_path, prototype_cache_path
from ppot_sv.datasets import condition_key, read_voxceleb_trials, speaker_disjoint_split
from ppot_sv.metrics import compute_eer, compute_min_dcf, evaluate, paired_bootstrap
from ppot_sv.ot_solvers import score_trials


class TrialSet:
    def __init__(self, trials, E: PrototypeCache, T: PrototypeCache):
        self.labels = np.array([t.label for t in trials], dtype=np.int64)
        self.ie = torch.tensor([E.index[t.enroll] for t in trials])
        self.it = torch.tensor([T.index[t.test] for t in trials])
        self.trials = trials


class Scorer:
    def __init__(self, E: PrototypeCache, T: PrototypeCache, cb: Codebook, device: str, batch_size: int, n_iters: int):
        self.E, self.T, self.device, self.bs, self.n_iters = E, T, device, batch_size, n_iters
        self.C = cb.C_phon.float().to(device)
        mu = cb.tensors
        self.P = {}
        for name, variant, center in (
            ("uncentered", "proto", None),
            ("global", "proto", mu["mu_global_proto"]),
            ("state", "proto", mu["mu_state_proto"]),
            ("state_shrunk", "proto_shrunk", mu["mu_state_proto_shrunk"]),
        ):
            pe = E.prototypes(variant, center)
            pt = pe if T is E else T.prototypes(variant, center)
            self.P[name] = (pe, pt)

    def global_cosine(self, ts: TrialSet) -> tuple[np.ndarray, None]:
        s = (self.E.global_emb[ts.ie] * self.T.global_emb[ts.it]).sum(1)
        return s.numpy(), None

    @torch.inference_mode()
    def run(self, ts: TrialSet, mode: str, proto: str = "state", **kw) -> tuple[np.ndarray, np.ndarray]:
        pe, pt = self.P[proto]
        S, O = [], []
        for b in range(0, len(ts.ie), self.bs):
            e, t = ts.ie[b : b + self.bs], ts.it[b : b + self.bs]
            s, o = score_trials(
                pe[e].to(self.device),
                pt[t].to(self.device),
                self.E.occupancy[e].to(self.device),
                self.T.occupancy[t].to(self.device),
                self.C,
                mode=mode,
                n_iters=self.n_iters,
                **kw,
            )
            S.append(s.float().cpu())
            O.append(o.float().cpu())
        return torch.cat(S).numpy(), torch.cat(O).numpy()


def _crit(scores, labels, p_target) -> tuple[float, float]:
    return compute_eer(scores, labels), compute_min_dcf(scores, labels, p_target=p_target)


def tune(fn, grid: dict[str, list], labels, p_target) -> tuple[dict, list[dict]]:
    """Grid search on dev trials: minimize EER, tie-break minDCF."""
    best, log = None, []
    keys = list(grid)
    for vals in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, vals))
        s, _ = fn(**params)
        eer, dcf = _crit(s, labels, p_target)
        log.append({**params, "dev_eer": eer, "dev_min_dcf": dcf})
        if best is None or (eer, dcf) < (best[1], best[2]):
            best = (params, eer, dcf)
    return {**best[0], "dev_eer": best[1], "dev_min_dcf": best[2]}, log


def fuse(s_ppot, s_glob, omega, stats, alpha, gamma):
    zp = (s_ppot - stats["ppot_mean"]) / stats["ppot_std"]
    zg = (s_glob - stats["glob_mean"]) / stats["glob_std"]
    lam = alpha * np.clip(omega, 0.0, 1.0) ** gamma
    return lam * zp + (1.0 - lam) * zg


def run_condition(cfg, cond, cb, trials_dev, trials_test, caches, device) -> dict:
    sc = cfg["scoring"]
    grid = sc["grid"]
    p_target = sc["p_target"]
    E = caches[condition_key(cond["enroll"])]
    T = caches[condition_key(cond["test"])]
    scorer = Scorer(E, T, cb, device, sc["batch_size"], sc["n_iters"])
    dev, test = TrialSet(trials_dev, E, T), TrialSet(trials_test, E, T)
    C_all = cb.C_phon.flatten().numpy()
    tau_of = lambda pct: float(np.percentile(C_all, pct))  # noqa: E731

    tuned: dict[str, dict] = {}
    t0 = time.time()
    tuned["dustbin_ppot"], ppot_log = tune(
        lambda tau_percentile, eps: scorer.run(dev, "dustbin_ppot", tau=tau_of(tau_percentile), eps=eps),
        {"tau_percentile": grid["tau_percentile"], "eps": grid["eps"]},
        dev.labels,
        p_target,
    )
    tuned["dustbin_ppot_shrunk"], _ = tune(
        lambda tau_percentile, eps: scorer.run(dev, "dustbin_ppot", proto="state_shrunk", tau=tau_of(tau_percentile), eps=eps),
        {"tau_percentile": grid["tau_percentile"], "eps": grid["eps"]},
        dev.labels,
        p_target,
    )
    tuned["balanced_ot"], _ = tune(lambda eps: scorer.run(dev, "balanced_ot", eps=eps), {"eps": grid["eps"]}, dev.labels, p_target)
    tuned["kl_uot"], _ = tune(
        lambda rho, eps: scorer.run(dev, "kl_uot", rho=rho, eps=eps), {"rho": grid["kl_rho"], "eps": grid["eps"]}, dev.labels, p_target
    )
    tuned["speaker_pot"], _ = tune(
        lambda tau, eps: scorer.run(dev, "speaker_pot", tau=tau, eps=eps),
        {"tau": grid["speaker_tau"], "eps": grid["eps"]},
        dev.labels,
        p_target,
    )
    print(f"  dev tuning of OT scorers: {time.time() - t0:.0f}s", flush=True)

    tp = tuned["dustbin_ppot"]
    ppot_kw = {"tau": tau_of(tp["tau_percentile"]), "eps": tp["eps"]}
    s_dev_ppot, o_dev_ppot = scorer.run(dev, "dustbin_ppot", **ppot_kw)
    s_dev_glob, _ = scorer.global_cosine(dev)
    stats = {
        "ppot_mean": float(s_dev_ppot.mean()),
        "ppot_std": float(s_dev_ppot.std() + 1e-8),
        "glob_mean": float(s_dev_glob.mean()),
        "glob_std": float(s_dev_glob.std() + 1e-8),
    }
    tuned["fusion"], _ = tune(
        lambda alpha, gamma: (fuse(s_dev_ppot, s_dev_glob, o_dev_ppot, stats, alpha, gamma), None),
        {"alpha": grid["alpha"], "gamma": grid["gamma"]},
        dev.labels,
        p_target,
    )
    tuned["fusion"]["standardization"] = stats

    systems: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    systems["Global Cosine"] = scorer.global_cosine(test)
    systems["Hard-PSCM (uncentered)"] = scorer.run(test, "hard_pscm", proto="uncentered")
    systems["Hard-PSCM (global-centered)"] = scorer.run(test, "hard_pscm", proto="global")
    systems["Hard-PSCM (state-centered)"] = scorer.run(test, "hard_pscm", proto="state")
    systems["Hard-PSCM (state-centered, shrunk std)"] = scorer.run(test, "hard_pscm", proto="state_shrunk")
    b = tuned["balanced_ot"]
    systems["Balanced OT"] = scorer.run(test, "balanced_ot", eps=b["eps"])
    k = tuned["kl_uot"]
    systems["KL-UOT"] = scorer.run(test, "kl_uot", rho=k["rho"], eps=k["eps"])
    systems["Dustbin P-POT"] = scorer.run(test, "dustbin_ppot", **ppot_kw)
    systems["Dustbin P-POT (zero-shot default)"] = scorer.run(
        test, "dustbin_ppot", tau=tau_of(sc["default_tau_percentile"]), eps=sc["default_eps"]
    )
    ts = tuned["dustbin_ppot_shrunk"]
    systems["Dustbin P-POT (shrunk std)"] = scorer.run(
        test, "dustbin_ppot", proto="state_shrunk", tau=tau_of(ts["tau_percentile"]), eps=ts["eps"]
    )
    sp = tuned["speaker_pot"]
    systems["Speaker-Only POT"] = scorer.run(test, "speaker_pot", tau=sp["tau"], eps=sp["eps"])
    f = tuned["fusion"]
    s_pp, o_pp = systems["Dustbin P-POT"]
    systems["Overlap-Adaptive Fusion"] = (fuse(s_pp, systems["Global Cosine"][0], o_pp, stats, f["alpha"], f["gamma"]), o_pp)

    y = test.labels
    rows = {name: evaluate(s, y, o, p_target=p_target) for name, (s, o) in systems.items()}
    comparisons = {
        "Overlap-Adaptive Fusion vs Global Cosine": ("Overlap-Adaptive Fusion", "Global Cosine"),
        "Dustbin P-POT vs Global Cosine": ("Dustbin P-POT", "Global Cosine"),
        "Dustbin P-POT vs Hard-PSCM (state-centered)": ("Dustbin P-POT", "Hard-PSCM (state-centered)"),
        "Dustbin P-POT vs Balanced OT": ("Dustbin P-POT", "Balanced OT"),
        "Dustbin P-POT vs Speaker-Only POT": ("Dustbin P-POT", "Speaker-Only POT"),
        "Hard-PSCM state vs uncentered": ("Hard-PSCM (state-centered)", "Hard-PSCM (uncentered)"),
        "Hard-PSCM state vs global": ("Hard-PSCM (state-centered)", "Hard-PSCM (global-centered)"),
    }
    boot = {
        name: paired_bootstrap(systems[a][0], systems[b_][0], y, n_boot=sc["n_bootstrap"], seed=cfg["seed"], p_target=p_target)
        for name, (a, b_) in comparisons.items()
    }
    return {
        "condition": cond,
        "n_dev": len(dev.labels),
        "n_test": len(y),
        "tuned": tuned,
        "ppot_dev_grid": ppot_log,
        "tau_values": {"default_tau": tau_of(sc["default_tau_percentile"]), "tuned_tau": ppot_kw["tau"]},
        "results": rows,
        "bootstrap": boot,
        "active_states": {
            "enroll_mean": float(E.active_states()[test.ie].float().mean()),
            "test_mean": float(T.active_states()[test.it].float().mean()),
        },
        "_scores": {name: (s, o) for name, (s, o) in systems.items()},
        "_labels": y,
    }


def _fmt_boot(b: dict) -> str:
    return (
        f"dEER={b['eer']['delta']:+.3f} [{b['eer']['ci_low']:+.3f},{b['eer']['ci_high']:+.3f}] p={b['eer']['p_value']:.3f} | "
        f"dminDCF={b['min_dcf']['delta']:+.4f} [{b['min_dcf']['ci_low']:+.4f},{b['min_dcf']['ci_high']:+.4f}] p={b['min_dcf']['p_value']:.3f}"
    )


def gate_report(res: dict) -> dict:
    r, bt = res["results"], res["bootstrap"]
    name = res["condition"]["name"]
    print(f"\n=== {name}  (test trials={res['n_test']}, dev trials={res['n_dev']}) ===")
    print(f"{'scorer':42s} {'EER%':>7s} {'minDCF':>7s} {'mu_tar':>7s} {'mu_imp':>7s} {'q95_imp':>7s} {'dOmega':>7s}")
    for k, v in r.items():
        dom = f"{v['delta_omega']:+.4f}" if "delta_omega" in v else "   -   "
        print(f"{k:42s} {v['eer']:7.3f} {v['min_dcf']:7.4f} {v['mu_tar']:7.4f} {v['mu_imp']:7.4f} {v['q95_imp']:7.4f} {dom:>7s}")
    t = res["tuned"]
    print(
        f"dev-tuned: P-POT tau=p{t['dustbin_ppot']['tau_percentile']} ({res['tau_values']['tuned_tau']:.3f}) eps={t['dustbin_ppot']['eps']}; "
        f"Speaker-POT tau={t['speaker_pot']['tau']} eps={t['speaker_pot']['eps']}; BalancedOT eps={t['balanced_ot']['eps']}; "
        f"KL-UOT rho={t['kl_uot']['rho']} eps={t['kl_uot']['eps']}; fusion alpha={t['fusion']['alpha']} gamma={t['fusion']['gamma']}"
    )

    def better(a, b):
        return r[a]["eer"] < r[b]["eer"] and r[a]["min_dcf"] < r[b]["min_dcf"]

    gates = {}
    unc, glo, sta = "Hard-PSCM (uncentered)", "Hard-PSCM (global-centered)", "Hard-PSCM (state-centered)"
    gates["A"] = better(sta, unc) and better(sta, glo)
    print(f"\nGate A (centering): {'PASS' if gates['A'] else 'FAIL'}  state {r[sta]['eer']:.3f}/{r[sta]['min_dcf']:.4f} "
          f"vs uncentered {r[unc]['eer']:.3f}/{r[unc]['min_dcf']:.4f} vs global {r[glo]['eer']:.3f}/{r[glo]['min_dcf']:.4f}")
    print(f"    shrunk-std: Hard-PSCM {r['Hard-PSCM (state-centered, shrunk std)']['eer']:.3f}/{r['Hard-PSCM (state-centered, shrunk std)']['min_dcf']:.4f}, "
          f"P-POT {r['Dustbin P-POT (shrunk std)']['eer']:.3f}/{r['Dustbin P-POT (shrunk std)']['min_dcf']:.4f}")
    print(f"    {'state vs uncentered':28s} {_fmt_boot(bt['Hard-PSCM state vs uncentered'])}")
    print(f"    {'state vs global':28s} {_fmt_boot(bt['Hard-PSCM state vs global'])}")

    pp, spk = r["Dustbin P-POT"], r["Speaker-Only POT"]
    shift = spk["mu_imp"] - pp["mu_imp"]
    gates["B"] = shift > 0 and better("Dustbin P-POT", "Speaker-Only POT")
    print(f"Gate B (exogeneity): {'PASS' if gates['B'] else 'FAIL'}  impostor mean shift (Speaker-POT - P-POT) = {shift:+.4f} "
          f"({shift / max(pp['sd_imp'], 1e-8):+.2f} sd_imp); q95_imp {spk['q95_imp']:.4f} vs {pp['q95_imp']:.4f}; "
          f"EER {spk['eer']:.3f} vs {pp['eer']:.3f}; minDCF {spk['min_dcf']:.4f} vs {pp['min_dcf']:.4f}")
    print(f"    {'P-POT vs Speaker-POT':28s} {_fmt_boot(bt['Dustbin P-POT vs Speaker-Only POT'])}")

    d_om = pp["delta_omega"]
    gates["C"] = d_om <= 0.05
    print(f"Gate C (leakage): {'PASS' if gates['C'] else 'FAIL'}  dOmega = {d_om:+.4f} "
          f"(E[Omega|tar]={pp['omega_tar']:.4f}, E[Omega|imp]={pp['omega_imp']:.4f}; threshold 0.05)")

    fb = bt["Overlap-Adaptive Fusion vs Global Cosine"]
    fused_sig = fb["eer"]["delta"] < 0 and fb["min_dcf"]["delta"] < 0 and fb["eer"]["significant"] and fb["min_dcf"]["significant"]
    beats_base = better("Dustbin P-POT", sta) and better("Dustbin P-POT", "Balanced OT")
    gates["D"] = beats_base and fused_sig
    gates["D_ppot_beats_baselines"] = beats_base
    gates["D_fusion_significant"] = fused_sig
    print(f"Gate D (utility): {'PASS' if gates['D'] else 'FAIL'}  P-POT beats Hard-PSCM & Balanced OT: {beats_base}; "
          f"fusion significantly beats global: {fused_sig}")
    for k in ("Overlap-Adaptive Fusion vs Global Cosine", "Dustbin P-POT vs Global Cosine",
              "Dustbin P-POT vs Hard-PSCM (state-centered)", "Dustbin P-POT vs Balanced OT"):
        print(f"    {k:44s} {_fmt_boot(bt[k])}")
    return gates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    K = cfg["scoring"]["K"]
    cb = Codebook.load(codebook_path(cfg, K))

    trials = read_voxceleb_trials(cfg["paths"]["voxceleb1_trials"])
    dev, test, dev_spk = speaker_disjoint_split(
        trials, cfg["data"]["dev_frac"], cfg["seed"], cfg["data"]["n_dev_target"], cfg["data"]["n_dev_nontarget"]
    )
    print(f"dev speakers={dev_spk}  dev trials={len(dev)}  test trials={len(test)} (of {len(trials)} official)")

    caches: dict[str, PrototypeCache] = {}
    for c in cfg["conditions"]:
        for d in (c["enroll"], c["test"]):
            key = condition_key(d)
            if key not in caches:
                caches[key] = PrototypeCache(prototype_cache_path(cfg, "vox1_o", key, K))

    out_dir = Path(cfg["paths"]["results"]) / cfg["tag"]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, csv_rows = {"tag": cfg["tag"], "dev_speakers": dev_spk, "conditions": {}}, []
    for cond in cfg["conditions"]:
        print(f"\n--- condition {cond['name']} ---", flush=True)
        res = run_condition(cfg, cond, cb, dev, test, caches, device)
        res["gates"] = gate_report(res)
        np.savez_compressed(
            out_dir / f"scores_{cond['name']}.npz",
            labels=res["_labels"],
            **{f"score::{k}": s for k, (s, _) in res["_scores"].items()},
            **{f"omega::{k}": o for k, (_, o) in res["_scores"].items() if o is not None},
        )
        for k, v in res["results"].items():
            csv_rows.append({"condition": cond["name"], "scorer": k, **v})
        summary["conditions"][cond["name"]] = {k: v for k, v in res.items() if not k.startswith("_")}

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    keys = sorted({k for r in csv_rows for k in r}, key=lambda k: (k not in ("condition", "scorer"), k))
    with open(out_dir / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nwrote {out_dir / 'results.json'} and {out_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
