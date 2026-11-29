"""Phase-2 evaluation on attentive per-state statistics.

Scorers: global cosine (official), AS-norm, P-POT family on attentive state prototypes (hard-PSCM,
balanced OT, KL-UOT, dustbin P-POT, speaker-only POT), content-reweighted ASP (CR-ASP: the
phonetic transport plan re-weights the backbone's own pooling on both sides) and score fusions.
All hyper-parameters are selected on the speaker-disjoint dev split only.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ppot_sv.codebook import Codebook, leakage_gap
from ppot_sv.datasets import condition_key, corpus_trial_lists
from ppot_sv.metrics import compute_eer, compute_min_dcf, paired_bootstrap, score_diagnostics
from ppot_sv.models.speaker_extractors import build_speaker_extractor
from ppot_sv.ot_solvers import dustbin_pot_batched, score_trials
from ppot_sv.pooling import plan_state_weights
from ppot_sv.state_cache import StateStatsCache, codebook_id


class DeviceStats:
    """Sparse rows of a StateStatsCache (on GPU if they fit the budget, else CPU) with segment re-pooling.

    Each call gathers the rows of the unique utterances in the batch once and expands them per trial."""

    def __init__(self, c: StateStatsCache, device: str, gpu_budget_gb: float = 4.0):
        self.c, self.device = c, device
        nbytes = sum(v.numel() * v.element_size() for v in c.rows.values())
        self.store = device if nbytes / 1e9 <= gpu_budget_gb else "cpu"
        self.rows = {k: (v.to(self.store) if self.store != "cpu" else v.pin_memory() if device != "cpu" else v) for k, v in c.rows.items()}
        self.start, self.length, self.row_state = c.start, c.length, c.row_state
        self.n_frames = c.n_frames.to(device)

    def _block(self, uu: torch.Tensor):
        """Rows of unique utterances uu (CPU long) -> dict of [R, C] fp32 on device, row->utt-slot, row->state."""
        ln = self.length[uu]
        slot = torch.repeat_interleave(torch.arange(len(uu)), ln)
        off = torch.cumsum(ln, 0) - ln
        pos = torch.arange(int(ln.sum())) - torch.repeat_interleave(off, ln)
        rows = torch.repeat_interleave(self.start[uu], ln) + pos
        idx = rows.to(self.store) if self.store != "cpu" else rows
        blk = {k: v[idx].to(self.device, non_blocking=True).float() for k, v in self.rows.items()}
        return blk, slot.to(self.device), self.row_state[rows].to(self.device), ln, off

    def rows_of(self, u: torch.Tensor):
        """For trial-side utterances u: block rows and trial index per expanded row."""
        u = u.cpu()
        uu, inv = torch.unique(u, return_inverse=True)
        blk, slot, state, ln, off = self._block(uu)
        lt = ln[inv]
        rep = torch.repeat_interleave(torch.arange(len(u)), lt)
        pos = torch.arange(int(lt.sum())) - torch.repeat_interleave(torch.cumsum(lt, 0) - lt, lt)
        brow = (torch.repeat_interleave(off[inv], lt) + pos).to(self.device)
        return blk, brow, rep.to(self.device), state[brow]

    def repool(self, u: torch.Tensor, rho: torch.Tensor | None, std_mode: str = "reweighted"):
        """u [B] utterance ids, rho [B, K] or None (=1). Returns mean, std [B, C] on device."""
        blk, brow, rep, state = self.rows_of(u)
        A, M, V = blk["A"][brow], blk["M"][brow], blk["V"][brow]
        r = torch.ones(len(brow), device=self.device) if rho is None else rho[rep, state]
        B, C = len(u), A.shape[1]

        def pool(rw):
            w = rw.unsqueeze(1) * A
            Z = torch.zeros(B, C, device=self.device).index_add_(0, rep, w).clamp_min(1e-30)
            mean = torch.zeros(B, C, device=self.device).index_add_(0, rep, w * M) / Z
            var = torch.zeros(B, C, device=self.device).index_add_(0, rep, w * (V + (M - mean[rep]) ** 2)) / Z
            return mean, var.clamp_min(1e-12).sqrt()

        mean, std = pool(r)
        if std_mode == "global" and rho is not None:
            _, std = pool(torch.ones_like(r))
        return mean, std


@torch.inference_mode()
def state_prototypes(ds: DeviceStats, head, bs: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Attentive per-state embeddings head([M_k; sigma_u]) as dense [U, K, D] (CPU fp32) and rho=1 globals."""
    c = ds.c
    U, K = len(c.utts), c.K
    P, G = None, []
    for b in range(0, U, bs):
        u = torch.arange(b, min(U, b + bs))
        mean, std = ds.repool(u, None)
        nf = ds.n_frames[u.to(ds.device)]
        G.append(F.normalize(head(mean, std, nf), dim=-1).cpu())
        blk, brow, rep, state = ds.rows_of(u)
        e = head(blk["M"][brow], std[rep], nf[rep])
        if P is None:
            P = torch.zeros(U, K, e.shape[1])
        P[(rep.cpu() + b), state.cpu()] = e.float().cpu()
    return P, torch.cat(G)


def center_normalize(P: torch.Tensor, occ_mask: torch.Tensor, mu: torch.Tensor | None) -> torch.Tensor:
    X = P if mu is None else P - (mu.unsqueeze(0) if mu.dim() == 2 else mu.view(1, 1, -1))
    return (F.normalize(X, dim=-1) * occ_mask.unsqueeze(-1)).half()


class Trials:
    """Trials sorted by (enroll, test) so that re-pooling batches share utterances."""

    def __init__(self, trials, E: StateStatsCache, T: StateStatsCache):
        trials = sorted(trials, key=lambda t: (E.index[t.enroll], T.index[t.test]))
        self.labels = np.array([t.label for t in trials], dtype=np.int64)
        self.ie = torch.tensor([E.index[t.enroll] for t in trials])
        self.it = torch.tensor([T.index[t.test] for t in trials])


class Evaluator:
    def __init__(self, cfg, E, T, cb: Codebook, backbone: str, device: str, cohort: torch.Tensor | None):
        self.cfg, self.E, self.T, self.device = cfg, E, T, device
        self.sc = cfg["scoring"]
        self.spk = build_speaker_extractor(backbone, device=device)
        self.head = self.spk.head
        self.dE = DeviceStats(E, device, self.sc.get("gpu_budget_gb", 4.0))
        self.dT = self.dE if T is E else DeviceStats(T, device, self.sc.get("gpu_budget_gb", 4.0))
        self.C = cb.C_phon.float().to(device)
        self.Call = cb.C_phon.flatten().numpy()
        t0 = time.time()
        PE, GE = state_prototypes(self.dE, self.head)
        PT, GT = (PE, GE) if T is E else state_prototypes(self.dT, self.head)
        self.recon_cos = (float((GE * E.global_emb).sum(1).min()), float((GT * T.global_emb).sum(1).min()))
        mE, mT = (E.occupancy > 0).float(), (T.occupancy > 0).float()
        mu_s, mu_g = cb.tensors[f"mu_state_{backbone}"].float(), cb.tensors[f"mu_global_{backbone}"].float()
        self.P = {
            "uncentered": (center_normalize(PE, mE, None), center_normalize(PT, mT, None)),
            "global": (center_normalize(PE, mE, mu_g), center_normalize(PT, mT, mu_g)),
            "state": (center_normalize(PE, mE, mu_s), center_normalize(PT, mT, mu_s)),
        }
        self.cohort = None if cohort is None else F.normalize(cohort.float(), dim=-1).to(device)
        print(f"  prototypes built in {time.time() - t0:.0f}s; min cos(recomposed, official) E={self.recon_cos[0]:.6f} T={self.recon_cos[1]:.6f}", flush=True)

    def tau(self, pct: float) -> float:
        return float(np.percentile(self.Call, pct))

    def global_cosine(self, ts: Trials) -> np.ndarray:
        return (self.E.global_emb[ts.ie] * self.T.global_emb[ts.it]).sum(1).numpy()

    @torch.inference_mode()
    def ot_family(self, ts: Trials, mode: str, proto: str = "state", **kw):
        pe, pt = self.P[proto]
        S, O = [], []
        bs = self.sc["batch_size"]
        for b in range(0, len(ts.ie), bs):
            e, t = ts.ie[b : b + bs], ts.it[b : b + bs]
            s, o = score_trials(
                pe[e].to(self.device), pt[t].to(self.device),
                self.E.occupancy[e].to(self.device), self.T.occupancy[t].to(self.device),
                self.C, mode=mode, n_iters=self.sc["n_iters"], **kw,
            )
            S.append(s.cpu())
            O.append(o.cpu())
        return torch.cat(S).numpy(), torch.cat(O).numpy()

    @torch.inference_mode()
    def crasp(self, ts: Trials, tau_percentile: float | None, eps: float, beta: float = 1.0, std_mode: str = "reweighted",
              plan: str = "dustbin", asnorm: bool = False, return_emb: bool = False):
        """Content-reweighted ASP. plan: dustbin | intersect. rho' = (1 - beta) + beta * rho."""
        S, O = [], []
        bs = self.sc["repool_batch_size"]
        for b in range(0, len(ts.ie), bs):
            e = ts.ie[b : b + bs]
            t = ts.it[b : b + bs]
            me, mt = self.E.occupancy_all[e].to(self.device), self.T.occupancy_all[t].to(self.device)
            if plan == "dustbin":
                g, om = dustbin_pot_batched(self.C, me, mt, tau=self.tau(tau_percentile), eps=eps, n_iters=self.sc["n_iters"])
                re, rt = plan_state_weights(g, me, mt)
            else:
                shared = (me > 0) & (mt > 0)
                none = ~shared.any(1, keepdim=True)
                shared = shared | none
                re, rt = shared.float(), shared.float()
                om = torch.minimum(me, mt).sum(1)
            re = (1 - beta) + beta * re
            rt = (1 - beta) + beta * rt
            mu_e, sd_e = self.dE.repool(e, re, std_mode)
            mu_t, sd_t = self.dT.repool(t, rt, std_mode)
            ee = F.normalize(self.head(mu_e, sd_e, self.dE.n_frames[e.to(self.device)]), dim=-1)
            et = F.normalize(self.head(mu_t, sd_t, self.dT.n_frames[t.to(self.device)]), dim=-1)
            s = (ee * et).sum(1)
            if asnorm:
                s = self._asnorm(s, ee, et)
            S.append(s.cpu())
            O.append(om.cpu())
        return torch.cat(S).numpy(), torch.cat(O).numpy()

    def _asnorm(self, s, ee, et):
        k = self.sc["asnorm_topk"]
        ce = (ee @ self.cohort.T).topk(k, dim=1).values
        ct = (et @ self.cohort.T).topk(k, dim=1).values
        return 0.5 * ((s - ce.mean(1)) / ce.std(1) + (s - ct.mean(1)) / ct.std(1))

    @torch.inference_mode()
    def global_asnorm(self, ts: Trials) -> np.ndarray:
        S = []
        bs = 4096
        for b in range(0, len(ts.ie), bs):
            ee = self.E.global_emb[ts.ie[b : b + bs]].to(self.device)
            et = self.T.global_emb[ts.it[b : b + bs]].to(self.device)
            S.append(self._asnorm((ee * et).sum(1), ee, et).cpu())
        return torch.cat(S).numpy()


def crit(s, y, p):
    return compute_eer(s, y), compute_min_dcf(s, y, p_target=p)


def tune(fn, grid, y, p):
    best, log = None, []
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(grid, vals))
        s, _ = fn(**kw)
        e, d = crit(s, y, p)
        log.append({**kw, "dev_eer": e, "dev_min_dcf": d})
        if best is None or (e, d) < (best[1], best[2]):
            best = (kw, e, d)
    return {**best[0], "dev_eer": best[1], "dev_min_dcf": best[2]}, log


def zfuse(a, b, stats, lam):
    return lam * (a - stats[0]) / stats[1] + (1 - lam) * (b - stats[2]) / stats[3]


def run_condition(ev: Evaluator, dev: Trials, test: Trials, cfg) -> dict:
    sc, g = cfg["scoring"], cfg["scoring"]["grid"]
    p = sc["p_target"]
    yd, yt = dev.labels, test.labels
    tuned, test_scores = {}, {}
    t0 = time.time()

    test_scores["global_cosine"] = (ev.global_cosine(test), None)
    dev_glob = ev.global_cosine(dev)
    if ev.cohort is not None:
        test_scores["global_asnorm"] = (ev.global_asnorm(test), None)

    for proto in ("uncentered", "global", "state"):
        test_scores[f"hard_pscm_{proto}"] = ev.ot_family(test, "hard_pscm", proto)
    fam = {
        "dustbin_ppot": ({"tau_percentile": g["tau_percentile"], "eps": g["eps"]}, lambda tau_percentile, eps: ev.ot_family(dev, "dustbin_ppot", tau=ev.tau(tau_percentile), eps=eps)),
        "balanced_ot": ({"eps": g["eps"]}, lambda eps: ev.ot_family(dev, "balanced_ot", eps=eps)),
        "kl_uot": ({"rho": g["kl_rho"], "eps": g["eps"]}, lambda rho, eps: ev.ot_family(dev, "kl_uot", rho=rho, eps=eps)),
        "speaker_pot": ({"tau": g["speaker_tau"], "eps": g["eps"]}, lambda tau, eps: ev.ot_family(dev, "speaker_pot", tau=tau, eps=eps)),
    }
    for name, (grid, fn) in fam.items():
        tuned[name], _ = tune(fn, grid, yd, p)
        kw = {k: v for k, v in tuned[name].items() if not k.startswith("dev_")}
        if "tau_percentile" in kw:
            kw = {"tau": ev.tau(kw.pop("tau_percentile")), **kw}
        test_scores[name] = ev.ot_family(test, name, **kw)
    print(f"  OT family tuned in {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    for std_mode in ("reweighted", "global"):
        name = "crasp" if std_mode == "reweighted" else "crasp_gstd"
        tuned[name], _ = tune(
            lambda tau_percentile, eps, beta: ev.crasp(dev, tau_percentile, eps, beta, std_mode),
            {"tau_percentile": g["crasp_tau_percentile"], "eps": g["crasp_eps"], "beta": g["crasp_beta"]}, yd, p,
        )
        tp = tuned[name]
        test_scores[name] = ev.crasp(test, tp["tau_percentile"], tp["eps"], tp["beta"], std_mode)
    tuned["crasp_intersect"], _ = tune(lambda beta: ev.crasp(dev, None, 0.0, beta, "reweighted", plan="intersect"), {"beta": g["crasp_beta"]}, yd, p)
    test_scores["crasp_intersect"] = ev.crasp(test, None, 0.0, tuned["crasp_intersect"]["beta"], "reweighted", plan="intersect")
    d = cfg["scoring"]["crasp_default"]
    test_scores["crasp_zero_shot"] = ev.crasp(test, d["tau_percentile"], d["eps"], d["beta"], "reweighted")
    if ev.cohort is not None:
        tp = tuned["crasp"]
        test_scores["crasp_asnorm"] = ev.crasp(test, tp["tau_percentile"], tp["eps"], tp["beta"], "reweighted", asnorm=True)
    print(f"  CR-ASP tuned in {time.time() - t0:.0f}s", flush=True)

    # Fusions with global cosine (dev-standardized, weight tuned on dev).
    for name in ("dustbin_ppot", "crasp"):
        if name == "dustbin_ppot":
            tp = tuned[name]
            sd, od = ev.ot_family(dev, name, tau=ev.tau(tp["tau_percentile"]), eps=tp["eps"])
        else:
            tp = tuned[name]
            sd, od = ev.crasp(dev, tp["tau_percentile"], tp["eps"], tp["beta"])
        stats = (sd.mean(), sd.std() + 1e-8, dev_glob.mean(), dev_glob.std() + 1e-8)
        best = None
        for alpha in g["alpha"]:
            for gamma in g["gamma"]:
                lam = alpha * np.clip(od, 0, 1) ** gamma
                e, dd = crit(zfuse(sd, dev_glob, stats, lam), yd, p)
                if best is None or (e, dd) < (best[2], best[3]):
                    best = (alpha, gamma, e, dd)
        tuned[f"fusion_{name}"] = {"alpha": best[0], "gamma": best[1], "dev_eer": best[2], "dev_min_dcf": best[3]}
        st_, ot_ = test_scores[name]
        lam = best[0] * np.clip(ot_, 0, 1) ** best[1]
        test_scores[f"fusion_{name}"] = (zfuse(st_, test_scores["global_cosine"][0], stats, lam), ot_)

    results = {}
    for k, (s, o) in test_scores.items():
        e, dcf = crit(s, yt, p)
        results[k] = {"eer": e, "min_dcf": dcf, **score_diagnostics(s, yt, o)}
        if o is not None:
            results[k]["delta_omega"] = leakage_gap(o, yt)
    nb = sc["n_bootstrap"]
    comps = {}
    pairs = [(k, "global_cosine") for k in test_scores if k != "global_cosine"]
    pairs += [("dustbin_ppot", "speaker_pot"), ("dustbin_ppot", "hard_pscm_state"), ("dustbin_ppot", "balanced_ot"),
              ("hard_pscm_state", "hard_pscm_uncentered"), ("hard_pscm_state", "hard_pscm_global"), ("crasp", "crasp_intersect")]
    if "global_asnorm" in test_scores:
        pairs += [("crasp_asnorm", "global_asnorm")]
    for a, b in pairs:
        comps[f"{a}__vs__{b}"] = paired_bootstrap(test_scores[a][0], test_scores[b][0], yt, n_boot=nb, seed=0, p_target=p)
    return {"tuned": tuned, "results": results, "bootstrap": comps, "_scores": test_scores, "_labels": yt}


def print_table(name, res):
    print(f"\n{name}")
    print(f"  {'scorer':26s} {'EER%':>7s} {'minDCF':>7s} {'mu_imp':>7s} {'q95imp':>7s} {'dOmega':>7s}  vs global: dEER [95% CI] / dDCF [95% CI]")
    for k, v in res["results"].items():
        b = res["bootstrap"].get(f"{k}__vs__global_cosine")
        cmp = ""
        if b:
            cmp = f"{b['eer']['delta']:+.3f} [{b['eer']['ci_low']:+.3f},{b['eer']['ci_high']:+.3f}] / {b['min_dcf']['delta']:+.4f} [{b['min_dcf']['ci_low']:+.4f},{b['min_dcf']['ci_high']:+.4f}]"
        do = v.get("delta_omega")
        print(f"  {k:26s} {v['eer']:7.3f} {v['min_dcf']:7.4f} {v['mu_imp']:7.3f} {v['q95_imp']:7.3f} {('%.4f' % do) if do is not None else '   -   ':>7s}  {cmp}")
    for k, b in res["bootstrap"].items():
        if "__vs__global_cosine" in k:
            continue
        print(f"  {k:44s} dEER {b['eer']['delta']:+.3f} [{b['eer']['ci_low']:+.3f},{b['eer']['ci_high']:+.3f}]  dDCF {b['min_dcf']['delta']:+.4f} [{b['min_dcf']['ci_low']:+.4f},{b['min_dcf']['ci_high']:+.4f}]")
    print("  tuned:", json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in res["tuned"].items()}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--store", default="main")
    ap.add_argument("--backbones", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--resume", action="store_true", help="skip backbone/condition pairs already in results.json")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    st = cfg["stores"][args.store]
    cid = codebook_id(st["ssl"], st["layer"], st["cmvn"], st["K"])
    cb = Codebook.load(Path(cfg["paths"]["cache"]) / "codebooks" / f"{cid}.safetensors")
    corpus = cfg.get("corpus", "vox1_o")
    lists, _ = corpus_trial_lists(cfg)
    for name, (dv, ts, spk) in lists.items():
        print(f"codebook={cid} corpus={corpus} list={name} dev speakers={len(spk)} dev={len(dv)} test={len(ts)}", flush=True)
    tag = args.tag or f"{cfg['tag']}_{args.store}"
    out_dir = Path(cfg["paths"]["results"]) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = [c for c in cfg["conditions"] if args.conditions is None or c["name"] in args.conditions]
    summary = {}
    if args.resume and (out_dir / "results.json").exists():
        summary = json.loads((out_dir / "results.json").read_text())
    for b in args.backbones or st["backbones"]:
        conds_b = [c for c in conds if f"{b}/{c['name']}" not in summary]
        if not conds_b:
            continue
        cohort = None
        cp = Path(cfg["paths"]["cache"]) / "cohort" / f"{b}.pt"
        if cp.exists():
            cohort = torch.load(cp)
        loaded: dict[str, StateStatsCache] = {}
        for cond in conds_b:
            for dkey in (condition_key(cond["enroll"]), condition_key(cond["test"])):
                if dkey not in loaded:
                    loaded[dkey] = StateStatsCache(Path(cfg["paths"]["cache"]) / "stats" / corpus / b / cid / dkey, n_min=cfg["scoring"]["n_min"])
            E, T = loaded[condition_key(cond["enroll"])], loaded[condition_key(cond["test"])]
            print(f"\n--- {b} {cond['name']} ---", flush=True)
            ev = Evaluator(cfg, E, T, cb, b, device, cohort)
            dev_t, test_t, _ = lists[cond.get("list", "official")]
            res = run_condition(ev, Trials(dev_t, E, T), Trials(test_t, E, T), cfg)
            res["recon_cos_min"] = ev.recon_cos
            print_table(f"{b} {cond['name']}", res)
            np.savez_compressed(
                out_dir / f"scores_{b}_{cond['name']}.npz", labels=res["_labels"],
                **{f"score::{k}": s for k, (s, _) in res["_scores"].items()},
                **{f"omega::{k}": o for k, (_, o) in res["_scores"].items() if o is not None},
            )
            summary[f"{b}/{cond['name']}"] = {k: v for k, v in res.items() if not k.startswith("_")}
            (out_dir / "results.json").write_text(json.dumps(summary, indent=2, default=float))
            del ev
            torch.cuda.empty_cache()
            for dkey in list(loaded):
                if dkey not in {condition_key(c["enroll"]) for c in conds_b[conds_b.index(cond) + 1 :]} | {condition_key(c["test"]) for c in conds_b[conds_b.index(cond) + 1 :]}:
                    del loaded[dkey]
    print(f"\nwrote {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
