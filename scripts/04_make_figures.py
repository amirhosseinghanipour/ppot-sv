"""Figure 1 (score densities + DET) and LaTeX tables from 03_run_eval outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, norm

from ppot_sv.metrics import compute_det

DENSITY_SCORERS = ["Speaker-Only POT", "Joint-Cost POT", "Dustbin P-POT"]
DET_SCORERS = ["Global Cosine", "Hard-PSCM (state-centered)", "Balanced OT", "Dustbin P-POT", "Overlap-Adaptive Fusion"]


def figure1(npz: Path, out: Path) -> None:
    d = np.load(npz)
    y = d["labels"].astype(bool)
    avail = {k.split("::", 1)[1] for k in d.files if k.startswith("score::")}
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 3.8))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for c, name in zip(colors, [n for n in DENSITY_SCORERS if n in avail]):
        s = d[f"score::{name}"]
        grid = np.linspace(s.min(), s.max(), 400)
        ax0.plot(grid, gaussian_kde(s[y])(grid), color=c, label=f"{name} (target)")
        ax0.plot(grid, gaussian_kde(s[~y])(grid), color=c, ls="--", label=f"{name} (impostor)")
    ax0.set_xlabel("score")
    ax0.set_ylabel("density")
    ax0.legend(fontsize=7)
    ticks = np.array([0.001, 0.01, 0.05, 0.2, 0.5])
    for name in [n for n in DET_SCORERS if n in avail]:
        fpr, fnr = compute_det(d[f"score::{name}"], y)
        ax1.plot(norm.ppf(np.clip(fpr, 1e-6, 1 - 1e-6)), norm.ppf(np.clip(fnr, 1e-6, 1 - 1e-6)), label=name)
    ax1.set_xticks(norm.ppf(ticks), [f"{100 * t:g}" for t in ticks])
    ax1.set_yticks(norm.ppf(ticks), [f"{100 * t:g}" for t in ticks])
    ax1.set_xlim(norm.ppf(0.0005), norm.ppf(0.6))
    ax1.set_ylim(norm.ppf(0.0005), norm.ppf(0.6))
    ax1.set_xlabel("False acceptance rate (%)")
    ax1.set_ylabel("False rejection rate (%)")
    ax1.legend(fontsize=7)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def latex_table(results: dict, out: Path) -> None:
    conds = list(results["conditions"])
    scorers = list(results["conditions"][conds[0]]["results"])
    lines = [
        "\\begin{tabular}{l" + "cc" * len(conds) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{c}}}" for c in conds) + " \\\\",
        "Scorer & " + " & ".join(["EER (\\%) & minDCF"] * len(conds)) + " \\\\",
        "\\midrule",
    ]
    for s in scorers:
        cells = []
        for c in conds:
            r = results["conditions"][c]["results"].get(s)
            cells += [f"{r['eer']:.2f}", f"{r['min_dcf']:.3f}"] if r else ["--", "--"]
        lines.append(f"{s} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="results/<tag> directory")
    ap.add_argument("--condition", default=None)
    args = ap.parse_args()
    rdir = Path(args.results)
    res = json.loads((rdir / "results.json").read_text())
    fig_dir = rdir / "figures"
    fig_dir.mkdir(exist_ok=True)
    conds = [args.condition] if args.condition else list(res["conditions"])
    for c in conds:
        figure1(rdir / f"scores_{c}.npz", fig_dir / f"figure1_{c}.png")
    latex_table(res, fig_dir / "table.tex")
    print(f"wrote figures and table to {fig_dir}")


if __name__ == "__main__":
    main()
