"""Sharded fp16 store of per-state pooling statistics (A, M, V) and occupancies."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

STATS = ("A", "M", "V")


def codebook_id(model: str, layer: int, cmvn: bool, K: int) -> str:
    return f"{model}_L{layer}_{'cmvn' if cmvn else 'raw'}_K{K}"


class StateStatsWriter:
    """Appends per-utterance records and flushes shards of `shard_size` utterances."""

    def __init__(self, root: str | Path, K: int, meta: dict, stats: tuple[str, ...] = STATS, shard_size: int = 500):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.K, self.meta, self.stats, self.shard_size = K, meta, stats, shard_size
        self.buf: list[tuple[str, dict]] = []
        self.n_shards = 0
        self.utts: list[str] = []
        self.bytes = 0

    def add(self, utt: str, rec: dict[str, torch.Tensor]) -> None:
        self.buf.append((utt, {k: v.detach().cpu() for k, v in rec.items()}))
        if len(self.buf) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        utts = [u for u, _ in self.buf]
        recs = [r for _, r in self.buf]
        offsets = [0]
        for r in recs:
            offsets.append(offsets[-1] + len(r["idx"]))
        t = {
            "row_state": torch.cat([r["idx"] for r in recs]).to(torch.int16),
            "row_count": torch.cat([r["count"] for r in recs]).to(torch.int32),
            "row_offsets": torch.tensor(offsets, dtype=torch.int64),
            "global_emb": torch.stack([r["global_emb"] for r in recs]).float(),
            "n_frames": torch.stack([r["n_frames"] for r in recs]).to(torch.int32),
        }
        for s in self.stats:
            t[s] = torch.cat([r[s] for r in recs]).half()
        p = self.root / f"shard_{self.n_shards:04d}.safetensors"
        save_file({k: v.contiguous() for k, v in t.items()}, str(p), metadata={"utts": json.dumps(utts)})
        self.bytes += p.stat().st_size
        self.utts += utts
        self.n_shards += 1
        self.buf = []

    def close(self) -> int:
        self.flush()
        (self.root / "index.json").write_text(json.dumps({"K": self.K, "meta": self.meta, "utts": self.utts, "n_shards": self.n_shards, "stats": list(self.stats)}))
        return self.bytes


class StateStatsCache:
    """Loads shards (optionally only the utterances in `keep`) into CPU memory one shard at a time into
    preallocated buffers; `batch` returns dense [B, K, C] statistics."""

    def __init__(self, root: str | Path, n_min: int = 1, keep: set[str] | None = None, stats: tuple[str, ...] | None = None):
        self.root = Path(root)
        idx = json.loads((self.root / "index.json").read_text())
        self.K, self.meta, self.stats = idx["K"], idx["meta"], tuple(idx["stats"]) if stats is None else tuple(stats)
        files = [self.root / f"shard_{i:04d}.safetensors" for i in range(idx["n_shards"])]
        self.utts: list[str] = []
        sels, lens, geo = [], [], []
        for p in files:
            with safe_open(str(p), framework="pt") as f:
                utts = json.loads(f.metadata()["utts"])
                off = f.get_tensor("row_offsets")
                sel = torch.tensor([i for i, u in enumerate(utts) if keep is None or u in keep], dtype=torch.long)
                ln = off[1:] - off[:-1]
                mask = torch.zeros(len(utts), dtype=torch.bool)
                mask[sel] = True
                rmask = torch.repeat_interleave(mask, ln)
                sels.append((sel, rmask))
                lens.append(ln[sel])
                self.utts += [utts[i] for i in sel.tolist()]
                geo.append((f.get_tensor("row_state")[rmask], f.get_tensor("row_count")[rmask], f.get_tensor("global_emb")[sel], f.get_tensor("n_frames")[sel]))
        self.index = {u: i for i, u in enumerate(self.utts)}
        self.length = torch.cat(lens)
        self.start = torch.cumsum(self.length, 0) - self.length
        self.row_state = torch.cat([g[0] for g in geo]).long()
        self.row_count = torch.cat([g[1] for g in geo]).float()
        self.global_emb = torch.cat([g[2] for g in geo])
        self.n_frames = torch.cat([g[3] for g in geo])
        self.rows: dict[str, torch.Tensor] = {}
        at = 0
        for p, (sel, rmask) in zip(files, sels):
            n = int(rmask.sum())
            if n == 0:
                continue
            with safe_open(str(p), framework="pt") as f:
                for s in self.stats:
                    t = f.get_tensor(s)
                    if s not in self.rows:
                        self.rows[s] = torch.empty(len(self.row_state), t.shape[1], dtype=t.dtype)
                    self.rows[s][at : at + n] = t if n == len(t) else t[rmask]
            at += n
        self.row_utt = torch.repeat_interleave(torch.arange(len(self.utts)), self.length)
        counts = torch.zeros(len(self.utts), self.K)
        counts[self.row_utt, self.row_state] = self.row_count
        self.counts = counts
        self.occupancy_all = counts / counts.sum(1, keepdim=True).clamp_min(1)
        self.set_n_min(n_min)
        self.dim = self.rows["M"].shape[1] if "M" in self.rows else None

    def set_n_min(self, n_min: int) -> None:
        c = torch.where(self.counts >= n_min, self.counts, torch.zeros_like(self.counts))
        empty = c.sum(1) == 0
        c[empty] = self.counts[empty]
        self.occupancy = c / c.sum(1, keepdim=True).clamp_min(1)

    def rows_of(self, u: torch.Tensor) -> torch.Tensor:
        ln = self.length[u]
        rep = torch.repeat_interleave(torch.arange(len(u)), ln)
        first = torch.repeat_interleave(self.start[u], ln)
        pos = torch.arange(int(ln.sum())) - torch.repeat_interleave(torch.cumsum(ln, 0) - ln, ln)
        return rep, first + pos

    def batch(self, u: torch.Tensor, device: str, stats: tuple[str, ...] | None = None) -> dict[str, torch.Tensor]:
        """Dense fp32 statistics for utterance indices u: {A, M, V: [B, K, C]}; empty states are zero."""
        rep, rows = self.rows_of(u)
        st = self.row_state[rows]
        out = {}
        for s in stats or self.stats:
            d = torch.zeros(len(u), self.K, self.dim, device=device)
            d[rep.to(device), st.to(device)] = self.rows[s][rows].to(device).float()
            out[s] = d
        return out
