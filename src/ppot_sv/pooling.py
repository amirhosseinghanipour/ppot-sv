"""Exact per-state decomposition of (attentive) statistics pooling and content-reweighted re-pooling.

For a backbone whose utterance embedding is head([mean; std]) with frame weights alpha[c, t]
(channel-wise attention for ECAPA, uniform 1/T for plain statistics pooling), the pooled
statistics decompose over any partition of frames into states k:

    A_k = sum_{t in k} alpha_t,  M_k = sum alpha_t x_t / A_k,  V_k = sum alpha_t (x_t - M_k)^2 / A_k
    mean = sum_k A_k M_k,         var = sum_k A_k V_k + sum_k A_k (M_k - mean)^2

Re-weighting state k by rho_k >= 0 is the same as adding log(rho_k) to the attention logits of
its frames, so rho = 1 reproduces the official embedding exactly.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def upsample_states(states: torch.Tensor, T_s: int) -> torch.Tensor:
    """Nearest-neighbour map of phonetic-rate states [T_c] onto T_s speaker frames."""
    T_c = states.shape[0]
    pos = ((torch.arange(T_s, device=states.device, dtype=torch.float64) + 0.5) * T_c / T_s).floor().long()
    return states[pos.clamp_(0, T_c - 1)]


def state_suff_stats(x: torch.Tensor, alpha: torch.Tensor, states: torch.Tensor, K: int) -> dict[str, torch.Tensor]:
    """x, alpha: [C, T] frames and pooling weights (alpha sums to 1 over T per channel); states: [T].

    Returns idx [M] of occupied states, A/M/V [M, C] and frame counts n [M]."""
    x, alpha = x.float(), alpha.float()
    W = F.one_hot(states, K).float()  # [T, K]
    n = W.sum(0)
    idx = (n > 0).nonzero().squeeze(1)
    W = W[:, idx]
    A = alpha @ W  # [C, M]
    S = (alpha * x) @ W
    Q = (alpha * x * x) @ W
    Asafe = A.clamp_min(1e-30)
    M = S / Asafe
    V = (Q / Asafe - M * M).clamp_min(0.0)
    return {"idx": idx, "A": A.T.contiguous(), "M": M.T.contiguous(), "V": V.T.contiguous(), "n": n[idx]}


def repool(A: torch.Tensor, M: torch.Tensor, V: torch.Tensor, rho: torch.Tensor, std_eps: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched re-pooling. A, M, V: [B, K, C]; rho: [B, K] state weights. Returns mean, std [B, C]."""
    w = rho.unsqueeze(-1) * A
    w = w / w.sum(1, keepdim=True).clamp_min(1e-30)
    mean = (w * M).sum(1)
    var = (w * (V + (M - mean.unsqueeze(1)) ** 2)).sum(1)
    return mean, var.clamp_min(std_eps).sqrt()


def plan_state_weights(gamma: torch.Tensor, m_e: torch.Tensor, m_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fraction of each state's mass that the plan transports: rho_e = (Gamma 1) / m_e, rho_t = (Gamma^T 1) / m_t."""
    rho_e = torch.where(m_e > 0, gamma.sum(2) / m_e.clamp_min(1e-12), torch.zeros_like(m_e))
    rho_t = torch.where(m_t > 0, gamma.sum(1) / m_t.clamp_min(1e-12), torch.zeros_like(m_t))
    return rho_e.clamp(0.0, 1.0), rho_t.clamp(0.0, 1.0)


@torch.inference_mode()
def utterance_state_record(pin: dict[str, torch.Tensor], states_phon: torch.Tensor, K: int) -> dict[str, torch.Tensor]:
    """pin = speaker.extract_pooling_inputs(wav); states_phon: [T_c] phonetic-rate state ids."""
    T_s = pin["x"].shape[1]
    st = state_suff_stats(pin["x"], pin["alpha"], upsample_states(states_phon.to(pin["x"].device), T_s), K)
    count = torch.bincount(states_phon.to(st["idx"].device), minlength=K)[st["idx"]]
    return {
        "idx": st["idx"],
        "count": count,
        "A": st["A"],
        "M": st["M"],
        "V": st["V"],
        "global_emb": pin["global_emb"].float(),
        "n_frames": pin["n_frames"],
    }


@torch.inference_mode()
def state_embeddings(head, rec: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Attentive per-state embeddings head([M_k; sigma_global]) and the global (rho = 1) embedding, unnormalized."""
    A, M, V = rec["A"].unsqueeze(0), rec["M"].unsqueeze(0), rec["V"].unsqueeze(0)
    mean, std = repool(A, M, V, torch.ones(1, A.shape[1], device=A.device))
    n = rec["n_frames"].reshape(1)
    e_states = head(rec["M"], std.expand_as(rec["M"]), n.expand(rec["M"].shape[0]))
    e_glob = head(mean, std, n)
    return e_states, e_glob[0]
