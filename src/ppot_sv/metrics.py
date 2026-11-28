from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import det_curve, roc_curve


def _as_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def compute_eer(scores, labels) -> float:
    """EER in percent: ROC intersection of FPR and FNR with linear interpolation."""
    s, y = _as_np(scores), _as_np(labels).astype(int)
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    idx = int(np.argmax(diff >= 0))
    if idx == 0:
        return float(100.0 * (fpr[0] + fnr[0]) / 2.0)
    x0, x1 = diff[idx - 1], diff[idx]
    w = x0 / (x0 - x1) if x0 != x1 else 0.5
    eer = fpr[idx - 1] + w * (fpr[idx] - fpr[idx - 1])
    return float(100.0 * eer)


def compute_min_dcf(scores, labels, p_target: float = 0.01, c_miss: float = 1.0, c_fa: float = 1.0) -> float:
    s, y = _as_np(scores), _as_np(labels).astype(int)
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1.0 - tpr
    dcf = c_miss * p_target * fnr + c_fa * (1.0 - p_target) * fpr
    c_def = min(c_miss * p_target, c_fa * (1.0 - p_target))
    return float(np.min(dcf) / c_def)


def compute_det(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    fpr, fnr, _ = det_curve(_as_np(labels).astype(int), _as_np(scores))
    return fpr, fnr


def score_diagnostics(scores, labels, omega=None) -> dict[str, float]:
    s, y = _as_np(scores), _as_np(labels).astype(bool)
    out = {
        "mu_tar": float(s[y].mean()),
        "mu_imp": float(s[~y].mean()),
        "sd_tar": float(s[y].std()),
        "sd_imp": float(s[~y].std()),
        "q95_imp": float(np.quantile(s[~y], 0.95)),
    }
    if omega is not None:
        o = _as_np(omega)
        out["omega_tar"] = float(o[y].mean())
        out["omega_imp"] = float(o[~y].mean())
        out["delta_omega"] = out["omega_tar"] - out["omega_imp"]
    return out


def evaluate(scores, labels, omega=None, p_target: float = 0.01) -> dict[str, float]:
    out = {
        "eer": compute_eer(scores, labels),
        "min_dcf": compute_min_dcf(scores, labels, p_target=p_target),
        "n_target": int(_as_np(labels).sum()),
        "n_nontarget": int((1 - _as_np(labels)).sum()),
    }
    out.update(score_diagnostics(scores, labels, omega))
    return out


def paired_bootstrap(
    scores_a,
    scores_b,
    labels,
    n_boot: int = 1000,
    seed: int = 0,
    p_target: float = 0.01,
) -> dict[str, dict[str, float]]:
    """Paired bootstrap over trial indices of metric(a) - metric(b).

    Negative deltas mean system a is better. p is the two-sided bootstrap p-value of delta = 0.
    """
    a, b, y = _as_np(scores_a), _as_np(scores_b), _as_np(labels).astype(int)
    metrics: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
        "eer": compute_eer,
        "min_dcf": lambda s, l: compute_min_dcf(s, l, p_target=p_target),
    }
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = {k: np.empty(n_boot) for k in metrics}
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yi = y[idx]
        if yi.min() == yi.max():
            idx = np.arange(n)
            yi = y
        for k, f in metrics.items():
            deltas[k][i] = f(a[idx], yi) - f(b[idx], yi)
    out = {}
    for k, f in metrics.items():
        d = deltas[k]
        point = f(a, y) - f(b, y)
        p = 2.0 * min((d >= 0).mean(), (d <= 0).mean())
        out[k] = {
            "a": f(a, y),
            "b": f(b, y),
            "delta": float(point),
            "ci_low": float(np.quantile(d, 0.025)),
            "ci_high": float(np.quantile(d, 0.975)),
            "p_value": float(min(1.0, p)),
            "significant": bool(np.quantile(d, 0.975) < 0 or np.quantile(d, 0.025) > 0),
        }
    return out
