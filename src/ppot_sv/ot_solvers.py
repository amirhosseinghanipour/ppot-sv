from __future__ import annotations

import torch

NEG_INF = -1e9

MODES = ("hard_pscm", "dustbin_ppot", "balanced_ot", "kl_uot", "speaker_pot", "joint_pot")


def _log_marginal(m: torch.Tensor) -> torch.Tensor:
    return torch.where(m > 0, m.clamp_min(1e-12).log(), torch.full_like(m, NEG_INF))


def dustbin_pot_batched(
    C_cost: torch.Tensor,
    m_e: torch.Tensor,
    m_t: torch.Tensor,
    tau: float = 0.35,
    eps: float = 0.03,
    n_iters: int = 40,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Entropic cost-thresholded partial OT via a zero-cost virtual dustbin.

    C_cost: [K, K] shared cost or [B, K, K] per-trial cost.
    m_e, m_t: [B, K] occupancies summing to 1 (zeros on inactive states).
    Returns the real-to-real plan [B, K, K] and transported mass omega [B].
    """
    B, K = m_e.shape
    device = m_e.device
    m_e = m_e.float()
    m_t = m_t.float()

    if C_cost.dim() == 2:
        C_batch = C_cost.float().unsqueeze(0).expand(B, K, K)
    else:
        C_batch = C_cost.float()

    C_aug = torch.full((B, K + 1, K + 1), 0.5 * tau, device=device, dtype=torch.float32)
    C_aug[:, :K, :K] = C_batch
    C_aug[:, K, K] = 0.0
    log_K = -C_aug / eps

    ones = torch.ones((B, 1), device=device, dtype=torch.float32)
    a = torch.cat([m_e, ones], dim=1)
    b = torch.cat([m_t, ones], dim=1)
    log_a = _log_marginal(a)
    log_b = _log_marginal(b)

    u = torch.zeros_like(log_a)
    v = torch.zeros_like(log_b)
    for _ in range(n_iters):
        u = log_a - torch.logsumexp(log_K + v.unsqueeze(1), dim=2)
        v = log_b - torch.logsumexp(log_K + u.unsqueeze(2), dim=1)

    log_gamma_aug = u.unsqueeze(2) + log_K + v.unsqueeze(1)
    gamma = log_gamma_aug[:, :K, :K].exp()
    gamma = gamma * (m_e > 0).unsqueeze(2) * (m_t > 0).unsqueeze(1)
    omega = gamma.sum(dim=(1, 2))
    return gamma, omega


def balanced_ot_batched(
    C_cost: torch.Tensor,
    m_e: torch.Tensor,
    m_t: torch.Tensor,
    eps: float = 0.03,
    n_iters: int = 40,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Balanced log-domain Sinkhorn (no dustbin, all mass transported)."""
    m_e, m_t = m_e.float(), m_t.float()
    log_K = (-C_cost.float() / eps).unsqueeze(0) if C_cost.dim() == 2 else (-C_cost.float() / eps)

    log_a = _log_marginal(m_e)
    log_b = _log_marginal(m_t)

    u = torch.zeros_like(log_a)
    v = torch.zeros_like(log_b)
    for _ in range(n_iters):
        u = torch.where(
            m_e > 0,
            log_a - torch.logsumexp(log_K + v.unsqueeze(1), dim=2),
            torch.full_like(u, NEG_INF),
        )
        v = torch.where(
            m_t > 0,
            log_b - torch.logsumexp(log_K + u.unsqueeze(2), dim=1),
            torch.full_like(v, NEG_INF),
        )

    gamma = (u.unsqueeze(2) + log_K + v.unsqueeze(1)).exp()
    gamma = gamma * (m_e > 0).unsqueeze(2) * (m_t > 0).unsqueeze(1)
    omega = gamma.sum(dim=(1, 2))
    return gamma, omega


def kl_uot_batched(
    C_cost: torch.Tensor,
    m_e: torch.Tensor,
    m_t: torch.Tensor,
    rho: float = 0.5,
    eps: float = 0.03,
    n_iters: int = 40,
) -> tuple[torch.Tensor, torch.Tensor]:
    """KL-unbalanced log-domain Sinkhorn (Chizat et al., 2018)."""
    m_e, m_t = m_e.float(), m_t.float()
    log_K = (-C_cost.float() / eps).unsqueeze(0) if C_cost.dim() == 2 else (-C_cost.float() / eps)

    log_a = _log_marginal(m_e)
    log_b = _log_marginal(m_t)

    scale = rho / (rho + eps)
    u = torch.zeros_like(log_a)
    v = torch.zeros_like(log_b)
    for _ in range(n_iters):
        u = torch.where(
            m_e > 0,
            scale * (log_a - torch.logsumexp(log_K + v.unsqueeze(1), dim=2)),
            torch.full_like(u, NEG_INF),
        )
        v = torch.where(
            m_t > 0,
            scale * (log_b - torch.logsumexp(log_K + u.unsqueeze(2), dim=1)),
            torch.full_like(v, NEG_INF),
        )

    gamma = (u.unsqueeze(2) + log_K + v.unsqueeze(1)).exp()
    gamma = gamma * (m_e > 0).unsqueeze(2) * (m_t > 0).unsqueeze(1)
    omega = gamma.sum(dim=(1, 2))
    return gamma, omega


def score_trials(
    P_e: torch.Tensor,
    P_t: torch.Tensor,
    m_e: torch.Tensor,
    m_t: torch.Tensor,
    C_phon: torch.Tensor,
    mode: str = "dustbin_ppot",
    tau: float = 0.35,
    eps: float = 0.03,
    rho: float = 0.5,
    joint_beta: float = 0.5,
    n_iters: int = 40,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unified batched scorer for P-POT and all baselines.

    P_e, P_t: [B, K, D] centered, L2-normalized prototypes (zero rows on inactive states).
    m_e, m_t: [B, K] occupancies.
    Returns scores [B] and transported mass omega [B].
    """
    P_e_f, P_t_f = P_e.float(), P_t.float()
    m_e, m_t = m_e.float(), m_t.float()
    C_phon = C_phon.float()
    A_spk = torch.bmm(P_e_f, P_t_f.transpose(1, 2))

    if mode == "hard_pscm":
        diag_sim = (P_e_f * P_t_f).sum(dim=-1)
        w = torch.sqrt((m_e * m_t).clamp_min(0.0))
        omega = w.sum(dim=-1)
        scores = (w * diag_sim).sum(dim=-1) / omega.clamp_min(1e-8)
        return scores, omega

    if mode == "dustbin_ppot":
        gamma, omega = dustbin_pot_batched(C_phon, m_e, m_t, tau=tau, eps=eps, n_iters=n_iters)
    elif mode == "balanced_ot":
        gamma, omega = balanced_ot_batched(C_phon, m_e, m_t, eps=eps, n_iters=n_iters)
    elif mode == "kl_uot":
        gamma, omega = kl_uot_batched(C_phon, m_e, m_t, rho=rho, eps=eps, n_iters=n_iters)
    elif mode == "speaker_pot":
        C_spk = 1.0 - A_spk
        gamma, omega = dustbin_pot_batched(C_spk, m_e, m_t, tau=tau, eps=eps, n_iters=n_iters)
    elif mode == "joint_pot":
        C_joint = (1.0 - joint_beta) * C_phon.unsqueeze(0) + joint_beta * (1.0 - A_spk)
        gamma, omega = dustbin_pot_batched(C_joint, m_e, m_t, tau=tau, eps=eps, n_iters=n_iters)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    scores = torch.where(
        omega > 1e-6,
        (gamma * A_spk).sum(dim=(1, 2)) / omega.clamp_min(1e-8),
        torch.zeros_like(omega),
    )
    return scores, omega
