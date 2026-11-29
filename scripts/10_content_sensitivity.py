"""Content-sensitivity analysis: do trial scores depend on enrollment/test phonetic divergence?

For every trial the phonetic divergence D is the entropic OT cost between the two state occupancies
under C_phon (Sinkhorn divergence-free, eps small). We report, per scorer, Spearman correlation of
target and impostor scores with D (raw and partialled on log test frames), and EER/minDCF within D
quartiles. Score files come from 07_eval_repool.py (trial order reconstructed identically).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import rankdata, spearmanr

from ppot_sv.codebook import Codebook
from ppot_sv.datasets import condition_key, read_voxceleb_trials, speaker_disjoint_split
from ppot_sv.metrics import compute_eer, compute_min_dcf
from ppot_sv.ot_solvers import balanced_ot_batched
from ppot_sv.state_cache import StateStatsCache, codebook_id

SCORERS = ("global_cosine", "crasp", "dustbin_ppot", "speaker_pot", "hard_pscm_state")


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after regressing ranks of both on ranks of z."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    Z = np.c_[np.ones_like(rz), rz]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


@torch.inference_mode()
def divergence(C, me, mt, device, eps=0.03, bs=4096):
    out = []
    Cd = C.to(device)
    for b in range(0, len(me), bs):
        e, t = me[b : b + bs].to(device), mt[b : b + bs].to(device)
        g, _ = balanced_ot_batched(Cd, e, t, eps=eps, n_iters=300)
        out.append((g * Cd).sum((1, 2)).cpu())
    return torch.cat(out).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--store", default="main")
    ap.add_argument("--scores", required=True, help="results dir of 07_eval_repool.py")
    ap.add_argument("--backbones", nargs="*", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st = cfg["stores"][args.store]
    cid = codebook_id(st["ssl"], st["layer"], st["cmvn"], st["K"])
    cb = Codebook.load(Path(cfg["paths"]["cache"]) / "codebooks" / f"{cid}.safetensors")
    trials = read_voxceleb_trials(cfg["paths"]["voxceleb1_trials"])
    _, test_t, _ = speaker_disjoint_split(trials, cfg["data"]["dev_frac"], cfg["seed"], cfg["data"]["n_dev_target"], cfg["data"]["n_dev_nontarget"])
    out = {}
    for b in args.backbones or st["backbones"]:
        caches = {}
        for cond in cfg["conditions"]:
            f = Path(args.scores) / f"scores_{b}_{cond['name']}.npz"
            if not f.exists():
                continue
            for d in (cond["enroll"], cond["test"]):
                k = condition_key(d)
                if k not in caches:
                    caches[k] = StateStatsCache(Path(cfg["paths"]["cache"]) / "stats" / "vox1_o" / b / cid / k)
            E, T = caches[condition_key(cond["enroll"])], caches[condition_key(cond["test"])]
            tr = sorted(test_t, key=lambda t: (E.index[t.enroll], T.index[t.test]))
            ie = torch.tensor([E.index[t.enroll] for t in tr])
            it = torch.tensor([T.index[t.test] for t in tr])
            y = np.array([t.label for t in tr]).astype(bool)
            z = np.load(f)
            assert (z["labels"].astype(bool) == y).all(), "trial order mismatch"
            D = divergence(cb.C_phon.float(), E.occupancy_all[ie], T.occupancy_all[it], device)
            nf = np.log(T.n_frames[it].numpy().astype(float) * E.n_frames[ie].numpy().astype(float))
            q = np.quantile(D, [0.25, 0.5, 0.75])
            bins = np.digitize(D, q)
            res = {"D_tar_mean": float(D[y].mean()), "D_imp_mean": float(D[~y].mean()), "D_quartiles": q.tolist()}
            print(f"\n{b} {cond['name']}  D target {D[y].mean():.4f}  impostor {D[~y].mean():.4f}  quartiles {np.round(q, 4).tolist()}")
            for s in SCORERS:
                key = f"score::{s}"
                if key not in z:
                    continue
                sc = z[key]
                r_t = spearmanr(sc[y], D[y]).statistic
                r_i = spearmanr(sc[~y], D[~y]).statistic
                p_t = partial_spearman(sc[y], D[y], nf[y])
                p_i = partial_spearman(sc[~y], D[~y], nf[~y])
                per_bin = [(compute_eer(sc[bins == k], y[bins == k]), compute_min_dcf(sc[bins == k], y[bins == k])) for k in range(4)]
                res[s] = {"rho_tar": r_t, "rho_imp": r_i, "partial_rho_tar": p_t, "partial_rho_imp": p_i, "eer_by_D_quartile": per_bin}
                print(f"  {s:16s} rho_tar {r_t:+.3f} (partial {p_t:+.3f})  rho_imp {r_i:+.3f} (partial {p_i:+.3f})  EER by D quartile " + " ".join(f"{e:.2f}" for e, _ in per_bin))
            out[f"{b}/{cond['name']}"] = res
    (Path(args.scores) / "content_sensitivity.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
