"""AS-norm cohort: full-length official embeddings of VoxCeleb1 dev-part speakers (disjoint from Vox1-O)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from ppot_sv.datasets import prepare_waveform, read_voxceleb_trials, speaker_of, voxceleb_utterances
from ppot_sv.models.speaker_extractors import build_speaker_extractor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--per_speaker", type=int, default=2)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(cfg["paths"]["voxceleb1_wav"])
    test_spk = {speaker_of(u) for u in voxceleb_utterances(read_voxceleb_trials(cfg["paths"]["voxceleb1_trials"]))}
    utts = []
    for spk in sorted(p.name for p in root.iterdir() if p.is_dir()):
        if spk in test_spk:
            continue
        sessions = sorted(p for p in (root / spk).iterdir() if p.is_dir())
        for sess in sessions[: args.per_speaker]:
            wavs = sorted(sess.glob("*.wav"))
            if wavs:
                utts.append(str(wavs[0].relative_to(root)))
    print(f"cohort utterances: {len(utts)} from {len({speaker_of(u) for u in utts})} speakers", flush=True)
    out = Path(cfg["paths"]["cache"]) / "cohort"
    out.mkdir(parents=True, exist_ok=True)
    for b in cfg["backbones"]:
        if (out / f"{b}.pt").exists():
            continue
        spk = build_speaker_extractor(b, device=device)
        embs = []
        for i, u in enumerate(utts):
            w = prepare_waveform(root / u, None, u, vad=cfg["data"]["vad"])
            embs.append(spk.extract_pooling_inputs(w)["global_emb"].float().cpu())
            if (i + 1) % 500 == 0:
                print(f"  {b} {i + 1}/{len(utts)}", flush=True)
        torch.save(torch.stack(embs), out / f"{b}.pt")
        print(f"saved {out / f'{b}.pt'}", flush=True)


if __name__ == "__main__":
    main()
