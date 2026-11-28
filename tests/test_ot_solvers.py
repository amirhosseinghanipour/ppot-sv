from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.optimize import linprog

from ppot_sv.ot_solvers import (
    MODES,
    balanced_ot_batched,
    dustbin_pot_batched,
    kl_uot_batched,
    score_trials,
)


# eps=1e-3 needs epsilon-scaled Sinkhorn to converge; float32 rounding at this eps leaves ~1e-4 relative marginal error.
LP_ITERS = 3000
LP_MARGINAL_TOL = 2e-4


def _iters(eps: float) -> int:
    return LP_ITERS if eps < 0.01 else 300


def _tol(eps: float) -> float:
    return LP_MARGINAL_TOL if eps < 0.01 else 1e-5


def _random_marginal(rng: np.random.Generator, K: int, n_zero: int) -> np.ndarray:
    m = rng.dirichlet(np.ones(K))
    if n_zero:
        m[rng.choice(K, size=n_zero, replace=False)] = 0.0
        m = m / m.sum()
    return m


def _random_cost(rng: np.random.Generator, K: int) -> np.ndarray:
    X = rng.normal(size=(K, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return 1.0 - X @ X.T


def _lp_partial_objective(C: np.ndarray, m_e: np.ndarray, m_t: np.ndarray, tau: float) -> float:
    K = C.shape[0]
    c = (C - tau).reshape(-1)
    A_rows = np.kron(np.eye(K), np.ones((1, K)))
    A_cols = np.kron(np.ones((1, K)), np.eye(K))
    res = linprog(
        c,
        A_ub=np.vstack([A_rows, A_cols]),
        b_ub=np.concatenate([m_e, m_t]),
        bounds=(0, None),
        method="highs",
    )
    assert res.status == 0
    return float(res.fun)


@pytest.mark.parametrize("seed", range(20))
def test_dustbin_matches_partial_lp(seed: int) -> None:
    rng = np.random.default_rng(seed)
    K = int(rng.integers(5, 13))
    C = _random_cost(rng, K)
    m_e = _random_marginal(rng, K, n_zero=int(rng.integers(0, K // 3)))
    m_t = _random_marginal(rng, K, n_zero=int(rng.integers(0, K // 3)))
    tau = float(rng.uniform(0.3, 1.2))

    lp_obj = _lp_partial_objective(C, m_e, m_t, tau)

    gamma, omega = dustbin_pot_batched(
        torch.tensor(C, dtype=torch.float32),
        torch.tensor(m_e, dtype=torch.float32).unsqueeze(0),
        torch.tensor(m_t, dtype=torch.float32).unsqueeze(0),
        tau=tau,
        eps=1e-3,
        n_iters=LP_ITERS,
    )
    assert gamma.dtype == torch.float32
    g = gamma[0].double().numpy()
    ot_obj = float(((C - tau) * g).sum())
    assert abs(ot_obj - lp_obj) < 1e-3, (ot_obj, lp_obj)
    assert np.all(g.sum(1) <= m_e + LP_MARGINAL_TOL)
    assert np.all(g.sum(0) <= m_t + LP_MARGINAL_TOL)
    assert 0.0 <= float(omega[0]) <= 1.0 + 1e-5


def _one_hot(K: int, idx: list[int], w: list[float] | None = None) -> torch.Tensor:
    m = torch.zeros(K)
    w = w or [1.0 / len(idx)] * len(idx)
    for i, wi in zip(idx, w):
        m[i] = wi
    return m / m.sum()


def _degenerate_cases(K: int) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    rng = np.random.default_rng(0)
    full = torch.tensor(rng.dirichlet(np.ones(K)), dtype=torch.float32)
    return [
        ("single_same", _one_hot(K, [3]), _one_hot(K, [3])),
        ("single_diff", _one_hot(K, [0]), _one_hot(K, [K - 1])),
        ("single_vs_many", _one_hot(K, [2]), _one_hot(K, list(range(K // 2)))),
        ("disjoint", _one_hot(K, list(range(0, K // 2))), _one_hot(K, list(range(K // 2, K)))),
        ("identical_sparse", _one_hot(K, [1, 4, 7], [0.5, 0.3, 0.2]), _one_hot(K, [1, 4, 7], [0.5, 0.3, 0.2])),
        ("identical_full", full, full.clone()),
    ]


def _check_plan(gamma: torch.Tensor, omega: torch.Tensor, m_e: torch.Tensor, m_t: torch.Tensor, tol: float = 1e-5) -> None:
    assert torch.isfinite(gamma).all()
    assert torch.isfinite(omega).all()
    assert (gamma >= 0).all()
    assert (gamma.sum(2) <= m_e + tol).all()
    assert (gamma.sum(1) <= m_t + tol).all()
    assert (omega >= -1e-6).all() and (omega <= 1.0 + tol).all()
    inactive = (m_e == 0).unsqueeze(2) | (m_t == 0).unsqueeze(1)
    assert (gamma[inactive] == 0).all()


@pytest.mark.parametrize("eps", [1e-3, 0.02, 0.03, 0.05])
@pytest.mark.parametrize("K", [10, 100])
def test_dustbin_degenerate_supports(eps: float, K: int) -> None:
    rng = np.random.default_rng(1)
    C = torch.tensor(_random_cost(rng, K), dtype=torch.float32)
    cases = _degenerate_cases(K)
    m_e = torch.stack([c[1] for c in cases])
    m_t = torch.stack([c[2] for c in cases])
    gamma, omega = dustbin_pot_batched(C, m_e, m_t, tau=0.5, eps=eps, n_iters=_iters(eps))
    _check_plan(gamma, omega, m_e, m_t, _tol(eps))
    names = [c[0] for c in cases]
    i_same = names.index("single_same")
    assert omega[i_same] > 0.99
    C_dis = C.clone()
    C_dis[: K // 2, K // 2 :] = 2.0
    C_dis[K // 2 :, : K // 2] = 2.0
    i_dis = names.index("disjoint")
    g2, o2 = dustbin_pot_batched(C_dis, m_e[i_dis : i_dis + 1], m_t[i_dis : i_dis + 1], tau=0.5, eps=eps, n_iters=_iters(eps))
    _check_plan(g2, o2, m_e[i_dis : i_dis + 1], m_t[i_dis : i_dis + 1], _tol(eps))
    assert o2[0] < 1e-3


@pytest.mark.parametrize("eps", [1e-3, 0.03])
def test_dustbin_all_zero_mass_row(eps: float) -> None:
    K = 8
    C = torch.tensor(_random_cost(np.random.default_rng(2), K), dtype=torch.float32)
    m_e = torch.zeros(2, K)
    m_e[1] = _one_hot(K, [0, 1])
    m_t = torch.zeros(2, K)
    m_t[0] = _one_hot(K, [2])
    gamma, omega = dustbin_pot_batched(C, m_e, m_t, tau=0.5, eps=eps, n_iters=_iters(eps))
    assert torch.isfinite(gamma).all() and torch.isfinite(omega).all()
    assert (omega.abs() < 1e-6).all()


@pytest.mark.parametrize("solver", ["balanced", "kl"])
@pytest.mark.parametrize("eps", [0.02, 0.05])
def test_baseline_solvers_degenerate(solver: str, eps: float) -> None:
    K = 50
    C = torch.tensor(_random_cost(np.random.default_rng(3), K), dtype=torch.float32)
    cases = _degenerate_cases(K)
    m_e = torch.stack([c[1] for c in cases])
    m_t = torch.stack([c[2] for c in cases])
    if solver == "balanced":
        gamma, omega = balanced_ot_batched(C, m_e, m_t, eps=eps, n_iters=200)
        assert torch.allclose(omega, torch.ones_like(omega), atol=1e-4)
        assert torch.allclose(gamma.sum(1), m_t, atol=1e-5)
    else:
        gamma, omega = kl_uot_batched(C, m_e, m_t, rho=0.5, eps=eps, n_iters=200)
    assert torch.isfinite(gamma).all() and torch.isfinite(omega).all()
    assert (gamma >= 0).all()
    inactive = (m_e == 0).unsqueeze(2) | (m_t == 0).unsqueeze(1)
    assert (gamma[inactive] == 0).all()


@pytest.mark.parametrize("mode", MODES)
def test_score_trials_finite_and_bounded(mode: str) -> None:
    K, D = 40, 16
    rng = np.random.default_rng(4)
    C = torch.tensor(_random_cost(rng, K), dtype=torch.float32)
    cases = _degenerate_cases(K)
    m_e = torch.stack([c[1] for c in cases])
    m_t = torch.stack([c[2] for c in cases])
    B = m_e.shape[0]
    P_e = torch.nn.functional.normalize(torch.randn(B, K, D), dim=-1) * (m_e > 0).unsqueeze(-1)
    P_t = torch.nn.functional.normalize(torch.randn(B, K, D), dim=-1) * (m_t > 0).unsqueeze(-1)
    scores, omega = score_trials(P_e.half(), P_t.half(), m_e.half(), m_t.half(), C, mode=mode, tau=0.5, eps=0.03)
    assert scores.dtype == torch.float32
    assert torch.isfinite(scores).all() and torch.isfinite(omega).all()
    assert (scores.abs() <= 1.0 + 1e-4).all()
    if mode not in ("hard_pscm", "kl_uot"):
        assert (omega >= -1e-6).all() and (omega <= 1.0 + 1e-4).all()


def test_identical_prototypes_score_one() -> None:
    K, D = 30, 8
    C = torch.tensor(_random_cost(np.random.default_rng(5), K), dtype=torch.float32)
    m = _one_hot(K, [0, 3, 5, 9]).unsqueeze(0)
    P = torch.nn.functional.normalize(torch.randn(1, K, D), dim=-1) * (m > 0).unsqueeze(-1)
    s, _ = score_trials(P, P, m, m, C, mode="hard_pscm")
    assert abs(float(s[0]) - 1.0) < 1e-5
    s, o = score_trials(P, P, m, m, torch.full((K, K), 2.0).fill_diagonal_(0.0), mode="dustbin_ppot", tau=0.5, eps=0.03, n_iters=200)
    assert abs(float(s[0]) - 1.0) < 1e-4 and float(o[0]) > 0.99
