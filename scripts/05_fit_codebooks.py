"""Fits phonetic codebooks for several SSL models / layers / K on LibriSpeech, plus per-backbone
background means of attentive per-state embeddings (for state-centered P-POT)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from ppot_sv.codebook import Codebook, assign_states, phonetic_cost, spherical_kmeans
from ppot_sv.datasets import librispeech_background, prepare_waveform
from ppot_sv.models.phonetic_extractors import FrozenSSLPhoneticExtractor
from ppot_sv.models.speaker_extractors import build_speaker_extractor
from ppot_sv.pooling import state_embeddings, utterance_state_record
from ppot_sv.state_cache import codebook_id


def ssl_groups(cfg: dict) -> dict[str, list[tuple[int, bool]]]:
    groups: dict[str, list[tuple[int, bool]]] = {}
    for e in cfg["ssl"]:
        groups.setdefault(e["model"], []).append((int(e["layer"]), bool(e["cmvn"])))
    return groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cb = cfg["codebook"]
    out_dir = Path(cfg["paths"]["cache"]) / "codebooks"
    out_dir.mkdir(parents=True, exist_ok=True)
    bg = librispeech_background(cfg["paths"]["librispeech"], cb["n_background"], seed=cfg["seed"])
    wavs = None
    print(f"background utterances: {len(bg)}  device={device}", flush=True)

    centroids: dict[str, torch.Tensor] = {}
    for model, keys in ssl_groups(cfg).items():
        todo = [(l, c, K) for (l, c) in keys for K in cb["K"] if not (out_dir / f"{codebook_id(model, l, c, K)}.safetensors").exists()]
        if not todo:
            continue
        phon = FrozenSSLPhoneticExtractor(model, layer=sorted({l for l, _ in keys}), device=device)
        cmvn_flags = tuple(sorted({c for _, c in keys}))
        g = torch.Generator().manual_seed(cfg["seed"])
        samples: dict[tuple[int, bool], list[torch.Tensor]] = {k: [] for k in keys}
        t0 = time.time()
        if wavs is None:
            wavs = [prepare_waveform(p, None, u, vad=cfg["data"]["vad"]) for u, p in bg]
        for i, w in enumerate(wavs):
            zs = phon.extract_all(w, cmvn_flags)
            T = next(iter(zs.values())).shape[0]
            sel = torch.randperm(T, generator=g)[: cb["max_frames_per_utt"]]
            for k in keys:
                samples[k].append(zs[k][sel.to(zs[k].device)].half().cpu())
            if (i + 1) % 500 == 0:
                print(f"  {model} {i + 1}/{len(wavs)} {time.time() - t0:.0f}s", flush=True)
        del phon
        torch.cuda.empty_cache()
        for (l, c) in keys:
            X = torch.cat(samples.pop((l, c)))
            for K in cb["K"]:
                cid = codebook_id(model, l, c, K)
                if (out_dir / f"{cid}.safetensors").exists():
                    continue
                cent, hist = spherical_kmeans(X, K, n_iter=cb["n_iter"], seed=cfg["seed"], device=device)
                centroids[cid] = cent
                print(f"  {cid}: frames {X.shape[0]} mean cos {hist[0]:.4f} -> {hist[-1]:.4f}", flush=True)
            del X

    if not centroids:
        print("all codebooks exist")
        return

    # Background means of attentive state embeddings per (codebook, backbone).
    spks = {b: build_speaker_extractor(b, device=device) for b in cfg["backbones"]}
    acc = {(cid, b): [torch.zeros(int(cid.rsplit("K", 1)[1]), spks[b].emb_dim, dtype=torch.float64), torch.zeros(int(cid.rsplit("K", 1)[1]), dtype=torch.float64)] for cid in centroids for b in spks}
    occ = {cid: torch.zeros(len(c)) for cid, c in centroids.items()}
    t0 = time.time()
    for model, keys in ssl_groups(cfg).items():
        mine = {cid: c for cid, c in centroids.items() if cid.startswith(model + "_L")}
        if not mine:
            continue
        phon = FrozenSSLPhoneticExtractor(model, layer=sorted({l for l, _ in keys}), device=device)
        cmvn_flags = tuple(sorted({c for _, c in keys}))
        for i, w in enumerate(wavs):
            zs = phon.extract_all(w, cmvn_flags)
            pins = {b: s.extract_pooling_inputs(w) for b, s in spks.items()}
            for cid, cent in mine.items():
                l, c = int(cid.split("_L")[1].split("_")[0]), "_cmvn_" in cid
                states = assign_states(zs[(l, c)], cent)
                occ[cid] += torch.bincount(states.cpu(), minlength=len(cent)).float()
                for b, s in spks.items():
                    rec = utterance_state_record(pins[b], states, len(cent))
                    e, _ = state_embeddings(s.head, rec)
                    a = acc[(cid, b)]
                    a[0].index_add_(0, rec["idx"].cpu(), e.double().cpu())
                    a[1].index_add_(0, rec["idx"].cpu(), torch.ones(len(rec["idx"]), dtype=torch.float64))
            if (i + 1) % 500 == 0:
                print(f"  bg {model} {i + 1}/{len(wavs)} {time.time() - t0:.0f}s", flush=True)
        del phon
        torch.cuda.empty_cache()

    for cid, cent in centroids.items():
        K = len(cent)
        tensors = {}
        for b in spks:
            s, n = acc[(cid, b)]
            mu_g = s.sum(0) / n.sum()
            mu = torch.where((n > 0).unsqueeze(1), s / n.clamp_min(1).unsqueeze(1), mu_g.unsqueeze(0))
            tensors[f"mu_state_{b}"] = mu.float()
            tensors[f"mu_global_{b}"] = mu_g.float()
            tensors[f"bg_count_{b}"] = n.float()
        p = occ[cid] / occ[cid].sum()
        C = phonetic_cost(cent)
        off = C[~torch.eye(K, dtype=torch.bool)]
        meta = {
            "id": cid,
            "n_background": len(bg),
            "perplexity": float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())),
            "C_offdiag_p25": float(off.quantile(0.25)),
            "C_offdiag_median": float(off.median()),
        }
        Codebook(cent, C, tensors, meta).save(out_dir / f"{cid}.safetensors")
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
