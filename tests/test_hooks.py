from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from ppot_sv.codebook import align_frames, state_statistics


def _synthetic_wav(seconds: float = 2.0, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(int(16000 * seconds)) / 16000
    f0 = 120 + 40 * torch.sin(2 * math.pi * 0.7 * t)
    phase = 2 * math.pi * torch.cumsum(f0, 0) / 16000
    x = sum(torch.sin(k * phase) / k for k in range(1, 12))
    x = x * (0.6 + 0.4 * torch.sin(2 * math.pi * 3 * t)) + 0.01 * torch.randn(t.shape, generator=g)
    return (0.1 * x / x.abs().max()).unsqueeze(0).float()


@pytest.fixture(scope="module")
def ecapa():
    pytest.importorskip("speechbrain")
    from ppot_sv.models.speaker_extractors import FrozenSpeechBrainECAPA

    try:
        return FrozenSpeechBrainECAPA(device="cpu")
    except Exception as e:  # pragma: no cover - offline environments
        pytest.skip(f"ECAPA checkpoint unavailable: {e}")


def test_ecapa_manual_pass_matches_official(ecapa) -> None:
    for seed in range(3):
        w = _synthetic_wav(1.5 + seed, seed)
        _, _, gemb = ecapa.extract_frames_and_global(w)
        assert float((gemb - ecapa.official_embedding(w)).abs().max()) < 1e-5


def test_ecapa_head_projection_matches_official_pooling(ecapa) -> None:
    w = _synthetic_wav(2.0, 7)
    emb_model = ecapa.classifier.mods.embedding_model
    frames, gstd, gemb = ecapa.extract_frames_and_global(w)
    lens = torch.ones(1)
    with torch.inference_mode():
        pooled = emb_model.asp(frames.transpose(0, 1).unsqueeze(0), lengths=lens)
    mu = pooled[0, : ecapa.frame_dim, 0]
    assert torch.allclose(pooled[0, ecapa.frame_dim :, 0], gstd, atol=1e-6)
    head = F.normalize(ecapa.project_state_means(mu.unsqueeze(0), gstd), dim=-1).squeeze(0)
    assert float((head - gemb).abs().max()) < 1e-5


def test_ecapa_head_is_row_independent(ecapa) -> None:
    g = torch.Generator().manual_seed(0)
    means = torch.randn(7, ecapa.frame_dim, generator=g)
    std = torch.rand(ecapa.frame_dim, generator=g)
    batch = ecapa.project_state_means(means, std)
    single = torch.cat([ecapa.project_state_means(means[i : i + 1], std) for i in range(7)])
    assert batch.shape == (7, ecapa.emb_dim)
    assert float(((batch - single).norm(dim=1) / single.norm(dim=1)).max()) < 1e-5


def test_shrunk_std_limits(ecapa) -> None:
    g = torch.Generator().manual_seed(1)
    means = torch.randn(3, ecapa.frame_dim, generator=g)
    std = torch.rand(ecapa.frame_dim, generator=g)
    sstd = torch.rand(3, ecapa.frame_dim, generator=g)
    base = ecapa.project_state_means(means, std)
    zero = ecapa.project_state_means(means, std, state_stds=sstd, state_counts=torch.zeros(3), shrinkage_beta=10.0)
    assert float(((base - zero).norm(dim=1) / base.norm(dim=1)).max()) < 1e-5


def test_state_statistics_and_alignment() -> None:
    h = torch.randn(10, 6)
    s = torch.tensor([0, 0, 1, 1, 1, 2, 3, 3, 0, 4])
    st = state_statistics(h, s, K=6, n_min=2)
    assert st["idx"].tolist() == [0, 1, 3]
    assert torch.allclose(st["means"][0], h[[0, 1, 8]].mean(0), atol=1e-6)
    assert torch.allclose(st["stds"][1], h[[2, 3, 4]].std(0, correction=0), atol=1e-5)
    assert abs(float(st["occupancy"].sum()) - 1.0) < 1e-6
    assert torch.allclose(st["occupancy"][[0, 1, 3]], torch.tensor([3, 3, 2]) / 8.0)
    a = align_frames(torch.randn(101, 4), 50)
    assert a.shape == (50, 4)
