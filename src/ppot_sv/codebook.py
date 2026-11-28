from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


@torch.no_grad()
def spherical_kmeans(
    X: torch.Tensor,
    K: int,
    n_iter: int = 50,
    seed: int = 0,
    device: str = "cuda",
    chunk: int = 65536,
    init_sample: int = 50000,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, list[float]]:
    """Spherical k-means (cosine Lloyd iterations, k-means++ init). X: [N, D] unit-norm rows."""
    g = torch.Generator().manual_seed(seed)
    N = X.shape[0]
    Xd = X.to(device=device, dtype=torch.float16 if str(device).startswith("cuda") else torch.float32)

    sub = Xd[torch.randperm(N, generator=g)[: min(init_sample, N)]].float()
    cent = torch.empty(K, X.shape[1], device=device)
    cent[0] = sub[torch.randint(len(sub), (1,), generator=g).item()]
    d2 = (1.0 - sub @ cent[0]).clamp_min(0)
    for k in range(1, K):
        p = (d2 / d2.sum()).cpu()
        cent[k] = sub[torch.multinomial(p, 1, generator=g).item()]
        d2 = torch.minimum(d2, (1.0 - sub @ cent[k]).clamp_min(0))
    del sub

    history: list[float] = []
    for _ in range(n_iter):
        sums = torch.zeros_like(cent)
        counts = torch.zeros(K, device=device)
        total = 0.0
        c_h = cent.to(Xd.dtype)
        for i in range(0, N, chunk):
            xb = Xd[i : i + chunk]
            sim = (xb @ c_h.T).float()
            best, idx = sim.max(dim=1)
            total += float(best.sum())
            sums.index_add_(0, idx, xb.float())
            counts += torch.bincount(idx, minlength=K).float()
        empty = counts == 0
        new = F.normalize(sums, dim=1)
        if empty.any():
            far = torch.randint(N, (int(empty.sum()),), generator=g)
            new[empty] = Xd[far.to(device)].float()
        shift = float((1.0 - (new * cent).sum(1)).max())
        cent = new
        history.append(total / N)
        if shift < tol:
            break
    return F.normalize(cent, dim=1).cpu(), history


def phonetic_cost(centroids: torch.Tensor) -> torch.Tensor:
    c = F.normalize(centroids.float(), dim=1)
    C = (1.0 - c @ c.T).clamp(0.0, 2.0)
    C.fill_diagonal_(0.0)
    return C


def assign_states(z: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    return (z.float() @ centroids.to(z.device).float().T).argmax(dim=1)


def soft_assign(z: torch.Tensor, centroids: torch.Tensor, temperature: float = 0.1, top_k: int = 3) -> torch.Tensor:
    """Top-k temperature-softmax posteriors [T, K]."""
    sim = z.float() @ centroids.to(z.device).float().T
    vals, idx = sim.topk(top_k, dim=1)
    q = torch.zeros_like(sim)
    q.scatter_(1, idx, torch.softmax(vals / temperature, dim=1))
    return q


def align_frames(frames: torch.Tensor, T_c: int) -> torch.Tensor:
    """Linear resampling of speaker frames [T_s, D_f] to T_c frames."""
    x = frames.float().transpose(0, 1).unsqueeze(0)
    x = F.interpolate(x, size=T_c, mode="linear", align_corners=False)
    return x.squeeze(0).transpose(0, 1)


def state_statistics(
    h: torch.Tensor,
    states: torch.Tensor,
    K: int,
    n_min: int = 2,
    posteriors: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Per-state frame means/stds over active states (n >= n_min).

    Returns idx [M], counts [M], means [M, D_f], stds [M, D_f], occupancy [K] (sums to 1 over active).
    With posteriors [T, K] the statistics are posterior-weighted (soft assignment ablation).
    """
    h = h.float()
    if posteriors is None:
        W = F.one_hot(states, K).float()
    else:
        W = posteriors.float()
    n = W.sum(0)
    active = n >= n_min
    if not active.any():
        active = n == n.max()
    idx = active.nonzero().squeeze(1)
    Wa = W[:, idx]
    na = n[idx]
    means = (Wa.T @ h) / na.unsqueeze(1)
    sq = (Wa.T @ (h * h)) / na.unsqueeze(1)
    stds = (sq - means * means).clamp_min(1e-10).sqrt()
    occ = torch.zeros(K, device=h.device)
    occ[idx] = na / na.sum()
    return {"idx": idx, "counts": na, "means": means, "stds": stds, "occupancy": occ}


@torch.inference_mode()
def utterance_prototypes(
    speaker_model,
    speaker_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    z: torch.Tensor,
    centroids: torch.Tensor,
    n_min: int = 2,
    shrinkage_beta: float = 10.0,
) -> dict[str, torch.Tensor]:
    """Aligns speaker frames to phonetic frames z, assigns states and projects state means through
    the frozen head. speaker_out = speaker_model.extract_frames_and_global(wav).
    Prototypes are uncentered and unnormalized."""
    frames, gstd, gemb = speaker_out
    T_c = z.shape[0]
    h = align_frames(frames, T_c)
    states = assign_states(z.to(h.device), centroids)
    st = state_statistics(h, states, centroids.shape[0], n_min=n_min)
    e = speaker_model.project_state_means(st["means"], gstd)
    e_shrunk = speaker_model.project_state_means(
        st["means"], gstd, state_stds=st["stds"], state_counts=st["counts"], shrinkage_beta=shrinkage_beta
    )
    return {
        "idx": st["idx"].cpu(),
        "counts": st["counts"].cpu(),
        "occupancy": st["occupancy"].cpu(),
        "proto": e.float().cpu(),
        "proto_shrunk": e_shrunk.float().cpu(),
        "global_emb": gemb.float().cpu(),
        "n_frames": torch.tensor(T_c),
    }


class BackgroundAccumulator:
    """Accumulates per-state and global cohort means of head-projected state embeddings."""

    def __init__(self, K: int, D: int):
        self.K = K
        self.sum = {v: torch.zeros(K, D, dtype=torch.float64) for v in ("proto", "proto_shrunk")}
        self.n = torch.zeros(K, dtype=torch.float64)

    def add(self, out: dict[str, torch.Tensor]) -> None:
        idx = out["idx"]
        for v in self.sum:
            self.sum[v].index_add_(0, idx, out[v].double())
        self.n.index_add_(0, idx, torch.ones(len(idx), dtype=torch.float64))

    def finalize(self) -> dict[str, torch.Tensor]:
        res = {"bg_state_count": self.n.float()}
        seen = self.n > 0
        for v, s in self.sum.items():
            mu_g = s.sum(0) / self.n.sum()
            mu = torch.where(seen.unsqueeze(1), s / self.n.clamp_min(1).unsqueeze(1), mu_g.unsqueeze(0))
            res[f"mu_state_{v}"] = mu.float()
            res[f"mu_global_{v}"] = mu_g.float()
        return res


@dataclass
class Codebook:
    centroids: torch.Tensor
    C_phon: torch.Tensor
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def K(self) -> int:
        return self.centroids.shape[0]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        t = {"centroids": self.centroids.contiguous(), "C_phon": self.C_phon.contiguous()}
        t.update({k: v.contiguous() for k, v in self.tensors.items()})
        save_file(t, str(path), metadata={"meta": json.dumps(self.meta)})

    @classmethod
    def load(cls, path: str | Path) -> "Codebook":
        from safetensors import safe_open

        t = load_file(str(path))
        with safe_open(str(path), framework="pt") as f:
            meta = json.loads(f.metadata().get("meta", "{}"))
        cent = t.pop("centroids")
        C = t.pop("C_phon")
        return cls(cent, C, t, meta)


def leakage_gap(omega, labels) -> float:
    """Delta-Omega = E[omega | target] - E[omega | impostor]."""
    o = np.asarray(omega, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    return float(o[y].mean() - o[~y].mean())


def save_prototype_cache(path: str | Path, utts: list[str], outs: list[dict[str, torch.Tensor]], K: int, meta: dict) -> int:
    """Packs per-utterance active-state prototypes into one fp16 safetensors file. Returns bytes written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    offsets = [0]
    for o in outs:
        offsets.append(offsets[-1] + len(o["idx"]))
    counts = torch.zeros(len(outs), K, dtype=torch.int16)
    for i, o in enumerate(outs):
        counts[i, o["idx"]] = o["counts"].round().clamp_max(32767).to(torch.int16)
    t = {
        "global_emb": torch.stack([o["global_emb"] for o in outs]).float(),
        "occupancy": torch.stack([o["occupancy"] for o in outs]).half(),
        "counts": counts,
        "row_state": torch.cat([o["idx"] for o in outs]).to(torch.int16),
        "row_offsets": torch.tensor(offsets, dtype=torch.int64),
        "proto": torch.cat([o["proto"] for o in outs]).half(),
        "proto_shrunk": torch.cat([o["proto_shrunk"] for o in outs]).half(),
        "n_frames": torch.stack([o["n_frames"] for o in outs]).to(torch.int32),
    }
    save_file({k: v.contiguous() for k, v in t.items()}, str(path), metadata={"utts": json.dumps(utts), "meta": json.dumps(meta)})
    return path.stat().st_size


class PrototypeCache:
    """Dense view of a packed prototype cache."""

    def __init__(self, path: str | Path):
        from safetensors import safe_open

        t = load_file(str(path))
        with safe_open(str(path), framework="pt") as f:
            md = f.metadata()
        self.utts: list[str] = json.loads(md["utts"])
        self.meta: dict = json.loads(md.get("meta", "{}"))
        self.index = {u: i for i, u in enumerate(self.utts)}
        self.global_emb = t["global_emb"].float()
        self.counts = t["counts"].int()
        occ = self.counts.float()
        self.occupancy = occ / occ.sum(1, keepdim=True).clamp_min(1)
        self.n_frames = t["n_frames"]
        self.K = self.counts.shape[1]
        off = t["row_offsets"]
        self.row_utt = torch.repeat_interleave(torch.arange(len(self.utts)), off[1:] - off[:-1])
        self.row_state = t["row_state"].long()
        self.rows = {"proto": t["proto"], "proto_shrunk": t["proto_shrunk"]}

    def prototypes(self, variant: str = "proto", center: torch.Tensor | None = None) -> torch.Tensor:
        """Dense [U, K, D] fp16 L2-normalized prototypes (zeros on inactive states).

        center: None (uncentered), [D] (global mean) or [K, D] (per-state means mu_k).
        """
        r = self.rows[variant].float()
        if center is not None:
            c = center.float()
            r = r - (c[self.row_state] if c.dim() == 2 else c.unsqueeze(0))
        r = F.normalize(r, dim=1)
        P = torch.zeros(len(self.utts), self.K, r.shape[1], dtype=torch.float16)
        P[self.row_utt, self.row_state] = r.half()
        return P

    def active_states(self) -> torch.Tensor:
        return (self.counts > 0).sum(1)


def codebook_path(cfg: dict, K: int) -> Path:
    p = cfg["phonetic"]
    name = f"{p['model']}_L{p['layer']}_{'cmvn' if p['utt_cmvn'] else 'raw'}_K{K}_{cfg['speaker']['backbone']}"
    return Path(cfg["paths"]["cache"]) / "codebooks" / f"{name}.safetensors"


def prototype_cache_path(cfg: dict, corpus: str, condition: str, K: int) -> Path:
    return Path(cfg["paths"]["cache"]) / "prototypes" / codebook_path(cfg, K).stem / f"{corpus}_{condition}.safetensors"
