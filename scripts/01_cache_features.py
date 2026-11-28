"""Extracts compact fp16 per-state prototypes, occupancies and global embeddings for an eval corpus."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import yaml

from ppot_sv.codebook import Codebook, codebook_path, prototype_cache_path, save_prototype_cache, utterance_prototypes
from ppot_sv.datasets import condition_key, prepare_waveform, read_voxceleb_trials, voxceleb_utterances
from ppot_sv.models.phonetic_extractors import FrozenSSLPhoneticExtractor
from ppot_sv.models.speaker_extractors import build_speaker_extractor


def cache_path(cfg: dict, corpus: str, dur: float | None, K: int) -> Path:
    return prototype_cache_path(cfg, corpus, condition_key(dur), K)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--corpus", default="vox1_o")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    cb_cfg, pc = cfg["codebook"], cfg["phonetic"]
    Ks = cb_cfg["K"] if isinstance(cb_cfg["K"], list) else [cb_cfg["K"]]

    books = {}
    for K in Ks:
        p = codebook_path(cfg, K)
        if not p.exists():
            raise FileNotFoundError(f"codebook missing: {p} (run scripts/02_fit_codebook.py first)")
        books[K] = Codebook.load(p).centroids.to(device)

    if args.corpus != "vox1_o":
        raise ValueError(f"unsupported corpus {args.corpus}")
    trials = read_voxceleb_trials(cfg["paths"]["voxceleb1_trials"])
    utts = voxceleb_utterances(trials)[: args.limit]
    wav_root = Path(cfg["paths"]["voxceleb1_wav"])

    durs = []
    for c in cfg["conditions"]:
        for d in (c["enroll"], c["test"]):
            if d not in durs:
                durs.append(d)
    durs = [d for d in durs if not all(cache_path(cfg, args.corpus, d, K).exists() for K in Ks)]
    if not durs:
        print("all caches exist")
        return
    print(f"utterances={len(utts)} conditions={[condition_key(d) for d in durs]} K={Ks} device={device}")

    phon = FrozenSSLPhoneticExtractor(pc["model"], layer=pc["layer"], utt_cmvn=pc["utt_cmvn"], device=device)
    spk = build_speaker_extractor(cfg["speaker"]["backbone"], device=device)

    for d in durs:
        outs = {K: [] for K in Ks}
        t0 = time.time()
        for i, u in enumerate(utts):
            w = prepare_waveform(wav_root / u, d, u, vad=cfg["data"]["vad"], mode=cfg["data"]["crop_mode"])
            z = phon.extract(w)
            sout = spk.extract_frames_and_global(w)
            for K in Ks:
                outs[K].append(
                    utterance_prototypes(
                        spk, sout, z, books[K], n_min=cb_cfg["n_min"], shrinkage_beta=cfg["speaker"]["shrinkage_beta"]
                    )
                )
            if (i + 1) % 250 == 0:
                print(f"  {condition_key(d)} {i + 1}/{len(utts)}  {time.time() - t0:.0f}s", flush=True)
        for K in Ks:
            meta = {"corpus": args.corpus, "condition": condition_key(d), "K": K, "phonetic": pc, "speaker": cfg["speaker"]["backbone"]}
            path = cache_path(cfg, args.corpus, d, K)
            nbytes = save_prototype_cache(path, utts, outs[K], K, meta)
            n_act = sum(len(o["idx"]) for o in outs[K]) / len(utts)
            print(f"saved {path}  {nbytes / 1e6:.1f} MB  {nbytes / len(utts):.0f} B/utt  mean active states {n_act:.1f}")


if __name__ == "__main__":
    main()
