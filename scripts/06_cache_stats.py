"""Caches per-state attentive pooling statistics (fp16) for an eval corpus and every configured store."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import yaml

from ppot_sv.codebook import Codebook, assign_states
from ppot_sv.datasets import condition_key, condition_utterances, corpus_trial_lists, corpus_utterances, prepare_waveform
from ppot_sv.models.phonetic_extractors import FrozenPhoneOracle, FrozenSSLPhoneticExtractor
from ppot_sv.models.speaker_extractors import build_speaker_extractor
from ppot_sv.pooling import utterance_state_record
from ppot_sv.state_cache import StateStatsWriter, codebook_id


def stats_root(cfg: dict, corpus: str, backbone: str, cid: str, dur) -> Path:
    return Path(cfg["paths"]["cache"]) / "stats" / corpus / backbone / cid / condition_key(dur)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stores", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stores = {k: v for k, v in cfg["stores"].items() if args.stores is None or k in args.stores}
    args.corpus = cfg.get("corpus", "vox1_o")
    utts, resolve = corpus_utterances(cfg)
    lists, _ = corpus_trial_lists(cfg)
    needed: dict[str, set] = {}
    for c in cfg["conditions"]:
        for k, v in condition_utterances(c, lists).items():
            needed.setdefault(k, set()).update(v)

    books = {}
    for s in stores.values():
        cid = codebook_id(s["ssl"], s["layer"], s["cmvn"], s["K"])
        books[cid] = Codebook.load(Path(cfg["paths"]["cache"]) / "codebooks" / f"{cid}.safetensors").centroids.to(device)
        s["cid"] = cid

    durs = []
    for s in stores.values():
        for d in s["durations"]:
            if d not in durs:
                durs.append(d)
    ssl_layers: dict[str, set] = {}
    for s in stores.values():
        ssl_layers.setdefault(s["ssl"], set()).add((s["layer"], s["cmvn"]))
    phons = {
        m: FrozenPhoneOracle(device=device) if m == "phone_oracle" else FrozenSSLPhoneticExtractor(m, layer=sorted({l for l, _ in v}), device=device)
        for m, v in ssl_layers.items()
    }
    backbones = sorted({b for s in stores.values() for b in s["backbones"]})
    spks = {b: build_speaker_extractor(b, device=device) for b in backbones}
    print(f"corpus={args.corpus} utts={len(utts)} durations={[condition_key(d) for d in durs]} stores={list(stores)}", flush=True)

    for d in durs:
        todo = [u for u in utts if u in needed.get(condition_key(d), ())][: args.limit]
        if not todo:
            continue
        jobs = []
        for s in stores.values():
            if d not in s["durations"]:
                continue
            for b in s["backbones"]:
                root = stats_root(cfg, args.corpus, b, s["cid"], d)
                if (root / "index.json").exists() and args.limit is None:
                    continue
                meta = {"corpus": args.corpus, "backbone": b, "codebook": s["cid"], "condition": condition_key(d)}
                jobs.append((s, b, StateStatsWriter(root, s["K"], meta)))
        if not jobs:
            continue
        need_ssl = {s["ssl"] for s, _, _ in jobs}
        need_spk = {b for _, b, _ in jobs}
        t0 = time.time()
        for i, u in enumerate(todo):
            w = prepare_waveform(resolve(u), d, u, vad=cfg["data"]["vad"], mode=cfg["data"]["crop_mode"])
            zs = {m: phons[m].extract_all(w, (False, True)) for m in need_ssl}
            pins = {b: spks[b].extract_pooling_inputs(w) for b in need_spk}
            states_cache = {}
            for s, b, wr in jobs:
                if s["cid"] not in states_cache:
                    states_cache[s["cid"]] = assign_states(zs[s["ssl"]][(s["layer"], s["cmvn"])], books[s["cid"]])
                wr.add(u, utterance_state_record(pins[b], states_cache[s["cid"]], s["K"]))
            if (i + 1) % 500 == 0:
                print(f"  {condition_key(d)} {i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
        for s, b, wr in jobs:
            nbytes = wr.close()
            print(f"saved {wr.root}  {nbytes / 1e9:.2f} GB  {nbytes / len(todo) / 1e3:.0f} kB/utt", flush=True)


if __name__ == "__main__":
    main()
