"""LaTeX tables, density/DET figure and failure-case CSVs from 07_eval_repool.py outputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import gaussian_kde, norm

from ppot_sv.datasets import condition_key, condition_utterances, corpus_trial_lists
from ppot_sv.state_cache import StateStatsCache, codebook_id

ROWS = [
    ("global_cosine", "Global cosine"),
    ("global_asnorm", "Global + AS-norm"),
    ("hard_pscm_uncentered", "Hard PSCM (uncentered)"),
    ("hard_pscm_state", "Hard PSCM (centered)"),
    ("balanced_ot", "Balanced OT"),
    ("kl_uot", "KL-UOT"),
    ("speaker_pot", "Speaker POT"),
    ("dustbin_ppot", "P-POT"),
    ("fusion_dustbin_ppot", "Global + P-POT"),
    ("crasp", "CR-ASP"),
    ("crasp_asnorm", "CR-ASP + AS-norm"),
    ("fusion_crasp", "Global + CR-ASP"),
]
FIG = [("speaker_pot", "Speaker POT"), ("dustbin_ppot", "P-POT"), ("crasp", "CR-ASP")]


def latex_table(res: dict, backbone: str, conds: list[str]) -> str:
    """Superscript -/+ marks a significant decrease/increase against global cosine (95% paired bootstrap)."""
    conds = [c for c in conds if f"{backbone}/{c}" in res]
    out = ["\\begin{tabular}{l" + "cc" * len(conds) + "}", "\\toprule"]
    out.append(" & " + " & ".join("\\multicolumn{2}{c}{" + c.replace("_", " ") + "}" for c in conds) + " \\\\")
    out.append("Method & " + " & ".join(["EER & minDCF"] * len(conds)) + " \\\\")
    out.append("\\midrule")
    for key, label in ROWS:
        cells = []
        for c in conds:
            r = res[f"{backbone}/{c}"]
            if key not in r["results"]:
                cells.append("-- & --")
                continue
            m = r["results"][key]
            bt = r["bootstrap"].get(f"{key}__vs__global_cosine")
            pair = []
            for q, fmt in (("eer", "{:.2f}"), ("min_dcf", "{:.3f}")):
                mark = ""
                if bt and bt[q]["ci_low"] * bt[q]["ci_high"] > 0:
                    mark = "$^{-}$" if bt[q]["delta"] < 0 else "$^{+}$"
                pair.append(fmt.format(m[q]) + mark)
            cells.append(" & ".join(pair))
        out.append(label + " & " + " & ".join(cells) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def det_points(s: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = np.argsort(-s, kind="stable")
    t = y[o].astype(bool)
    fnr = 1 - np.cumsum(t) / t.sum()
    fpr = np.cumsum(~t) / (~t).sum()
    ok = (fnr > 1e-4) & (fpr > 1e-4) & (fnr < 0.9) & (fpr < 0.9)
    return norm.ppf(fpr[ok]), norm.ppf(fnr[ok])


def figure(z, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = z["labels"].astype(bool)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    colors = ["#2a78d6", "#d9480f", "#2b8a3e"]
    for (k, label), c in zip(FIG, colors):
        key = f"omega::{k}"
        if key not in z.files or np.ptp(z[key]) < 1e-6:
            continue
        o = z[key]
        g = np.linspace(o.min(), o.max(), 300)
        ax[0].plot(g, gaussian_kde(o[y])(g), color=c, label=f"{label}, target")
        ax[0].plot(g, gaussian_kde(o[~y])(g), color=c, ls="--", label=f"{label}, impostor")
    ax[0].set_xlabel("Transported mass")
    ax[0].set_ylabel("Density")
    ax[0].legend(fontsize=5.5, frameon=False)
    for (k, label), c in zip([("global_cosine", "Global cosine")] + FIG, ["#222222"] + colors):
        ax[1].plot(*det_points(z[f"score::{k}"], y), color=c, lw=1.2, label=label)
    ticks = np.array([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    for f in (ax[1].set_xticks, ax[1].set_yticks):
        f(norm.ppf(ticks), [f"{100 * t:g}" for t in ticks], fontsize=6)
    ax[1].set_xlabel("False acceptance (%)")
    ax[1].set_ylabel("False rejection (%)")
    ax[1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path)


def failure_csv(cfg: dict, store: dict, backbone: str, cond: dict, z, path: Path, method: str, top: int = 100) -> None:
    """Trials ranked by the label-signed change in impostor-z-normalised score between `method` and global cosine."""
    corpus = cfg.get("corpus", "vox1_o")
    cid = codebook_id(store["ssl"], store["layer"], store["cmvn"], store["K"])
    lists, _ = corpus_trial_lists(cfg)
    root = Path(cfg["paths"]["cache"]) / "stats" / corpus / backbone / cid
    caches = {k: StateStatsCache(root / k, keep=u, stats=()) for k, u in condition_utterances(cond, lists).items()}
    E, T = caches[condition_key(cond["enroll"])], caches[condition_key(cond["test"])]
    tr = sorted(lists[cond.get("list", "official")][1], key=lambda t: (E.index[t.enroll], T.index[t.test]))
    y = z["labels"].astype(bool)
    assert (np.array([t.label for t in tr]).astype(bool) == y).all(), "trial order mismatch"

    def zn(s):
        return (s - s[~y].mean()) / s[~y].std()

    sg, sp, om = z["score::global_cosine"], z[f"score::{method}"], z[f"omega::{method}"]
    gain = np.where(y, zn(sp) - zn(sg), zn(sg) - zn(sp))
    order = np.argsort(-gain)
    head = ["group", "rank", "label", "enroll", "test", "gain_z", "global", method, "omega", "enroll_frames",
            "test_frames", "enroll_states", "test_states", "shared_states", "occupancy_overlap"]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for group, ids in (("improved", order[:top]), ("degraded", order[::-1][:top])):
            for r, i in enumerate(ids):
                t = tr[i]
                ie, it = E.index[t.enroll], T.index[t.test]
                a, b = E.occupancy_all[ie], T.occupancy_all[it]
                w.writerow([
                    group, r + 1, t.label, t.enroll, t.test, f"{gain[i]:.4f}", f"{sg[i]:.4f}", f"{sp[i]:.4f}", f"{om[i]:.4f}",
                    int(E.n_frames[ie]), int(T.n_frames[it]), int((a > 0).sum()), int((b > 0).sum()),
                    int(((a > 0) & (b > 0)).sum()), f"{float(a.minimum(b).sum()):.4f}",
                ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--store", default="main")
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure", default=None, help="backbone/condition")
    ap.add_argument("--failures", nargs="*", default=[], help="backbone/condition entries")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    st = cfg["stores"][args.store]
    scores, out = Path(args.scores), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((scores / "results.json").read_text())
    conds = [c["name"] for c in cfg["conditions"]]
    for b in sorted({k.split("/")[0] for k in res}):
        (out / f"table_{scores.name}_{b}.tex").write_text(latex_table(res, b, conds))
    if args.figure:
        b, c = args.figure.split("/")
        figure(np.load(scores / f"scores_{b}_{c}.npz"), out / f"figure_{scores.name}_{b}_{c}.pdf")
    for item in args.failures:
        b, c = item.split("/")
        cond = next(x for x in cfg["conditions"] if x["name"] == c)
        z = np.load(scores / f"scores_{b}_{c}.npz")
        for m in ("dustbin_ppot", "crasp"):
            failure_csv(cfg, st, b, cond, z, out / f"failures_{scores.name}_{b}_{c}_{m}.csv", m)


if __name__ == "__main__":
    main()
