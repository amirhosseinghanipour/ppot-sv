"""Fits the spherical k-means phonetic codebook and per-state cohort means on LibriSpeech."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from ppot_sv.codebook import (
    BackgroundAccumulator,
    Codebook,
    assign_states,
    codebook_path,
    phonetic_cost,
    spherical_kmeans,
    utterance_prototypes,
)
from ppot_sv.datasets import librispeech_background, prepare_waveform
from ppot_sv.models.phonetic_extractors import FrozenSSLPhoneticExtractor
from ppot_sv.models.speaker_extractors import build_speaker_extractor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    cb, pc = cfg["codebook"], cfg["phonetic"]
    Ks = cb["K"] if isinstance(cb["K"], list) else [cb["K"]]
    todo = [K for K in Ks if not codebook_path(cfg, K).exists()]
    if not todo:
        print("all codebooks exist:", [str(codebook_path(cfg, K)) for K in Ks])
        return

    bg = librispeech_background(cfg["paths"]["librispeech"], cb["n_background"], seed=cfg["seed"])
    print(f"background utterances: {len(bg)}  device={device}")

    phon = FrozenSSLPhoneticExtractor(pc["model"], layer=pc["layer"], utt_cmvn=pc["utt_cmvn"], device=device)
    g = torch.Generator().manual_seed(cfg["seed"])
    zs, sample = [], []
    t0 = time.time()
    for i, (uid, path) in enumerate(bg):
        w = prepare_waveform(path, None, uid, vad=cfg["data"]["vad"])
        z = phon.extract(w).half().cpu()
        zs.append(z)
        n = cb["max_frames_per_utt"]
        sample.append(z if z.shape[0] <= n else z[torch.randperm(z.shape[0], generator=g)[:n]])
        if (i + 1) % 200 == 0:
            print(f"  ssl {i + 1}/{len(bg)}  {time.time() - t0:.0f}s", flush=True)
    del phon
    if device == "cuda":
        torch.cuda.empty_cache()
    X = torch.cat(sample)
    print(f"k-means frames: {tuple(X.shape)}")

    books = {}
    for K in todo:
        cent, hist = spherical_kmeans(X, K, n_iter=cb["n_iter"], seed=cfg["seed"], device=device)
        books[K] = cent
        print(f"  K={K}: mean cos {hist[0]:.4f} -> {hist[-1]:.4f} in {len(hist)} iters")
    del X, sample

    spk = build_speaker_extractor(cfg["speaker"]["backbone"], device=device)
    accs = {K: BackgroundAccumulator(K, spk.emb_dim) for K in todo}
    occ_hist = {K: torch.zeros(K) for K in todo}
    t0 = time.time()
    for i, (uid, path) in enumerate(bg):
        w = prepare_waveform(path, None, uid, vad=cfg["data"]["vad"])
        sout = spk.extract_frames_and_global(w)
        z = zs[i].float().to(device)
        for K in todo:
            out = utterance_prototypes(
                spk, sout, z, books[K].to(device), n_min=cb["n_min"], shrinkage_beta=cfg["speaker"]["shrinkage_beta"]
            )
            accs[K].add(out)
            occ_hist[K] += torch.bincount(assign_states(z, books[K]).cpu(), minlength=K).float()
        if (i + 1) % 200 == 0:
            print(f"  spk {i + 1}/{len(bg)}  {time.time() - t0:.0f}s", flush=True)

    for K in todo:
        fin = accs[K].finalize()
        p = occ_hist[K] / occ_hist[K].sum()
        perplexity = float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()))
        C = phonetic_cost(books[K])
        meta = {
            "K": K,
            "phonetic": pc,
            "speaker": cfg["speaker"]["backbone"],
            "n_background": len(bg),
            "n_min": cb["n_min"],
            "shrinkage_beta": cfg["speaker"]["shrinkage_beta"],
            "state_perplexity": perplexity,
            "states_unseen": int((fin["bg_state_count"] == 0).sum()),
        }
        Codebook(books[K], C, fin, meta).save(codebook_path(cfg, K))
        off = C[~torch.eye(K, dtype=torch.bool)]
        print(json.dumps({**meta, "C_offdiag_p25": float(off.quantile(0.25)), "C_offdiag_median": float(off.median())}))
        print(f"saved {codebook_path(cfg, K)}")


if __name__ == "__main__":
    main()
