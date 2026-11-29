"""Phonetic-content compensation of global embeddings.

The pooled embedding of utterance u is (to first order) a mixture of its state embeddings weighted by
pooling mass a_u,k; the background means mu_k give the content prior c_u = sum_k a_u,k mu_k. We score
cos(e_u - lam * (c_u - mu_bar), e_v - lam * (c_v - mu_bar)) with lam tuned on the dev split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ppot_sv.codebook import Codebook
from ppot_sv.datasets import condition_key, read_voxceleb_trials, speaker_disjoint_split
from ppot_sv.metrics import compute_eer, compute_min_dcf, paired_bootstrap
from ppot_sv.state_cache import StateStatsCache, codebook_id


def pooling_mass(c: StateStatsCache) -> torch.Tensor:
    """[U, K] channel-averaged pooling mass per state."""
    a = c.rows["A"].float().mean(1)
    m = torch.zeros(len(c.utts), c.K)
    m[c.row_utt, c.row_state] = a
    return m / m.sum(1, keepdim=True).clamp_min(1e-12)


def raw_global(c: StateStatsCache, head, device, bs=128) -> torch.Tensor:
    """Unnormalized rho=1 embeddings recomputed from the statistics."""
    from importlib import import_module

    ev = import_module("07_eval_repool")
    ds = ev.DeviceStats(c, device, 4.0)
    out = []
    for b in range(0, len(c.utts), bs):
        u = torch.arange(b, min(len(c.utts), b + bs))
        mean, std = ds.repool(u, None)
        out.append(head(mean, std, ds.n_frames[u.to(device)]).float().cpu())
    return torch.cat(out)


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--store", default="main")
    ap.add_argument("--backbones", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st = cfg["stores"][args.store]
    cid = codebook_id(st["ssl"], st["layer"], st["cmvn"], st["K"])
    cb = Codebook.load(Path(cfg["paths"]["cache"]) / "codebooks" / f"{cid}.safetensors")
    trials = read_voxceleb_trials(cfg["paths"]["voxceleb1_trials"])
    dev_t, test_t, _ = speaker_disjoint_split(trials, cfg["data"]["dev_frac"], cfg["seed"], cfg["data"]["n_dev_target"], cfg["data"]["n_dev_nontarget"])
    from ppot_sv.models.speaker_extractors import build_speaker_extractor

    lams = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
    out = {}
    for b in args.backbones or st["backbones"]:
        spk = build_speaker_extractor(b, device=device)
        mu = cb.tensors[f"mu_state_{b}"].float()
        mu_bar = cb.tensors[f"mu_global_{b}"].float()
        caches = {}
        for cond in cfg["conditions"]:
            if args.conditions and cond["name"] not in args.conditions:
                continue
            for d in (cond["enroll"], cond["test"]):
                k = condition_key(d)
                if k not in caches:
                    c = StateStatsCache(Path(cfg["paths"]["cache"]) / "stats" / "vox1_o" / b / cid / k)
                    caches[k] = (c, raw_global(c, spk.head, device), pooling_mass(c))
            (E, gE, aE), (T, gT, aT) = caches[condition_key(cond["enroll"])], caches[condition_key(cond["test"])]
            pE, pT = aE @ mu - mu_bar, aT @ mu - mu_bar

            def score(tr, lam):
                ie = torch.tensor([E.index[t.enroll] for t in tr])
                it = torch.tensor([T.index[t.test] for t in tr])
                ee = F.normalize(gE[ie] - lam * pE[ie], dim=1)
                et = F.normalize(gT[it] - lam * pT[it], dim=1)
                return (ee * et).sum(1).numpy(), np.array([t.label for t in tr])

            rows = []
            for lam in lams:
                sd, yd = score(dev_t, lam)
                rows.append((compute_eer(sd, yd), compute_min_dcf(sd, yd), lam))
            best = min(rows)
            s0, yt = score(test_t, 0.0)
            print(f"\n{b} {cond['name']}  dev: " + "  ".join(f"lam={l}:{e:.3f}/{d:.4f}" for e, d, l in rows), flush=True)
            res = {}
            for lam in lams:
                s, _ = score(test_t, lam)
                res[lam] = (compute_eer(s, yt), compute_min_dcf(s, yt))
            print("  test: " + "  ".join(f"lam={l}:{e:.3f}/{d:.4f}" for l, (e, d) in res.items()))
            sb, _ = score(test_t, best[2])
            bt = paired_bootstrap(sb, s0, yt, n_boot=500, seed=0)
            print(f"  dev-selected lam={best[2]}: dEER {bt['eer']['delta']:+.3f} [{bt['eer']['ci_low']:+.3f},{bt['eer']['ci_high']:+.3f}]  dDCF {bt['min_dcf']['delta']:+.4f} [{bt['min_dcf']['ci_low']:+.4f},{bt['min_dcf']['ci_high']:+.4f}]", flush=True)
            out[f"{b}/{cond['name']}"] = {"dev": rows, "test": {str(k): v for k, v in res.items()}, "lam": best[2], "bootstrap": bt}
    Path(cfg["paths"]["results"]).mkdir(parents=True, exist_ok=True)
    (Path(cfg["paths"]["results"]) / "content_compensation.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
