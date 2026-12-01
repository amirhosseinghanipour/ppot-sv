from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from ppot_sv.pooling import plan_state_weights, repool, state_suff_stats, upsample_states


def _wav(seconds: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(int(16000 * seconds)) / 16000
    f0 = 110 + 50 * torch.sin(2 * math.pi * 0.5 * t)
    ph = 2 * math.pi * torch.cumsum(f0, 0) / 16000
    x = sum(torch.sin(k * ph) / k for k in range(1, 10)) * (0.5 + 0.5 * torch.sin(2 * math.pi * 2.5 * t))
    x = x + 0.02 * torch.randn(t.shape, generator=g)
    return (0.1 * x / x.abs().max()).unsqueeze(0).float()


def _random_stats(C=6, T=50, K=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(C, T, generator=g)
    alpha = torch.softmax(torch.randn(C, T, generator=g), dim=1)
    states = torch.randint(0, K, (T,), generator=g)
    return x, alpha, states, K


def _dense(st, K):
    C = st["M"].shape[1]
    out = {k: torch.zeros(1, K, C) for k in ("A", "M", "V")}
    for k in out:
        out[k][0, st["idx"]] = st[k]
    return out


def test_repool_identity_reproduces_weighted_stats() -> None:
    x, alpha, states, K = _random_stats()
    d = _dense(state_suff_stats(x, alpha, states, K), K)
    mean, std = repool(d["A"], d["M"], d["V"], torch.ones(1, K))
    ref_mean = (alpha * x).sum(1)
    ref_std = (alpha * (x - ref_mean.unsqueeze(1)) ** 2).sum(1).sqrt()
    assert torch.allclose(mean[0], ref_mean, atol=1e-6)
    assert torch.allclose(std[0], ref_std, atol=1e-5)


def test_repool_equals_logit_shift() -> None:
    x, alpha, states, K = _random_stats(seed=1)
    rho = torch.rand(K) + 0.05
    rho[2] = 0.0
    d = _dense(state_suff_stats(x, alpha, states, K), K)
    mean, std = repool(d["A"], d["M"], d["V"], rho.unsqueeze(0))
    w = alpha * rho[states].unsqueeze(0)
    w = w / w.sum(1, keepdim=True)
    ref_mean = (w * x).sum(1)
    ref_std = (w * (x - ref_mean.unsqueeze(1)) ** 2).sum(1).sqrt()
    assert torch.allclose(mean[0], ref_mean, atol=1e-6)
    assert torch.allclose(std[0], ref_std, atol=1e-5)


def test_upsample_states_and_plan_weights() -> None:
    s = torch.tensor([0, 1, 2, 3])
    assert upsample_states(s, 8).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert upsample_states(s, 9).shape == (9,)
    gamma = torch.tensor([[[0.2, 0.0], [0.0, 0.3]]])
    re, rt = plan_state_weights(gamma, torch.tensor([[0.4, 0.6]]), torch.tensor([[0.5, 0.0]]))
    assert torch.allclose(re, torch.tensor([[0.5, 0.5]]))
    assert torch.allclose(rt, torch.tensor([[0.4, 0.0]]))


@pytest.fixture(scope="module")
def ecapa():
    pytest.importorskip("speechbrain")
    from ppot_sv.models.speaker_extractors import FrozenSpeechBrainECAPA

    try:
        return FrozenSpeechBrainECAPA(device="cpu")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"ECAPA checkpoint unavailable: {e}")


def test_ecapa_state_decomposition_is_exact(ecapa) -> None:
    for seed in range(3):
        w = _wav(1.5 + seed, seed)
        out = ecapa.extract_pooling_inputs(w)
        off = ecapa.official_embedding(w)
        assert float((out["global_emb"] - off).abs().max()) < 1e-5
        T = out["x"].shape[1]
        states = upsample_states(torch.randint(0, 20, (T // 2,), generator=torch.Generator().manual_seed(seed)), T)
        d = _dense(state_suff_stats(out["x"], out["alpha"], states, 20), 20)
        mean, std = repool(d["A"], d["M"], d["V"], torch.ones(1, 20))
        emb = F.normalize(ecapa.head(mean, std), dim=-1)[0]
        assert float((emb - off).abs().max()) < 1e-5
