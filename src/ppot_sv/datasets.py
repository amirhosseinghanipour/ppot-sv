from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR = 16000


def load_wav(path: str | Path, sr: int = SR) -> torch.Tensor:
    """Mono float32 waveform [1, N] at `sr`."""
    x, fs = sf.read(str(path), dtype="float32", always_2d=True)
    w = torch.from_numpy(x.mean(axis=1)).unsqueeze(0)
    if fs != sr:
        import torchaudio.functional as AF

        w = AF.resample(w, fs, sr)
    return w


def energy_vad(
    wav: torch.Tensor,
    sr: int = SR,
    win_ms: float = 25.0,
    hop_ms: float = 10.0,
    rel_db: float = 40.0,
    floor_margin_db: float = 6.0,
    hangover_ms: float = 100.0,
    min_seg_ms: float = 50.0,
    min_keep_s: float = 0.3,
) -> torch.Tensor:
    """Deterministic energy VAD. Returns the concatenated active-speech waveform [1, N']."""
    x = wav.squeeze(0)
    win, hop = int(sr * win_ms / 1000), int(sr * hop_ms / 1000)
    if x.numel() < win:
        return wav
    frames = x.unfold(0, win, hop)
    e = 10.0 * torch.log10(frames.pow(2).mean(dim=1) + 1e-10)
    thr = max(float(e.max()) - rel_db, float(torch.quantile(e, 0.1)) + floor_margin_db)
    speech = (e > thr).float()
    hang = int(hangover_ms / hop_ms)
    if hang > 0:
        speech = torch.nn.functional.max_pool1d(speech[None, None], 2 * hang + 1, 1, hang)[0, 0]
    speech = speech.bool()

    mask = torch.zeros_like(x, dtype=torch.bool)
    min_seg = int(min_seg_ms / hop_ms)
    i, n = 0, speech.numel()
    while i < n:
        if not speech[i]:
            i += 1
            continue
        j = i
        while j < n and speech[j]:
            j += 1
        if j - i >= min_seg:
            mask[i * hop : min((j - 1) * hop + win, x.numel())] = True
        i = j
    if mask.sum() < min_keep_s * sr:
        return wav
    return x[mask].unsqueeze(0)


def _seed(key: str) -> int:
    return int.from_bytes(hashlib.sha1(key.encode()).digest()[:4], "little")


def crop(wav: torch.Tensor, dur_s: float | None, key: str, mode: str = "random", sr: int = SR) -> torch.Tensor:
    """Deterministic crop of `dur_s` seconds (seeded by key) or the full waveform when dur_s is None."""
    if dur_s is None:
        return wav
    L = int(round(dur_s * sr))
    N = wav.shape[1]
    if N <= L:
        return wav
    if mode == "center":
        start = (N - L) // 2
    else:
        start = random.Random(_seed(f"{key}|{dur_s}")).randint(0, N - L)
    return wav[:, start : start + L]


def condition_key(dur_s: float | None) -> str:
    return "full" if dur_s is None else f"{dur_s:.1f}s"


def prepare_waveform(path: str | Path, dur_s: float | None, key: str, vad: bool = True, mode: str = "random") -> torch.Tensor:
    w = load_wav(path)
    if vad:
        w = energy_vad(w)
    return crop(w, dur_s, key, mode=mode)


def librispeech_background(root: str | Path, n_utts: int = 2000, seed: int = 0) -> list[tuple[str, Path]]:
    """Seeded random subset of LibriSpeech train-clean-100 utterances: [(utt_id, path)]."""
    root = Path(root)
    files = sorted(root.rglob("*.flac"))
    if not files:
        raise FileNotFoundError(f"No .flac files under {root}")
    rng = random.Random(seed)
    pick = sorted(rng.sample(files, min(n_utts, len(files))))
    return [(p.stem, p) for p in pick]


@dataclass(frozen=True)
class Trial:
    label: int
    enroll: str
    test: str


def speaker_of(utt: str) -> str:
    return utt.split("/")[0]


def session_of(utt: str) -> str:
    return "/".join(utt.split("/")[:2])


def read_voxceleb_trials(path: str | Path) -> list[Trial]:
    out = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 3:
            out.append(Trial(int(parts[0]), parts[1], parts[2]))
    return out


def voxceleb_utterances(trials: list[Trial]) -> list[str]:
    return sorted({t.enroll for t in trials} | {t.test for t in trials})


def speaker_disjoint_split(
    trials: list[Trial],
    dev_frac: float = 0.1,
    seed: int = 0,
    n_dev_target: int = 5000,
    n_dev_nontarget: int = 5000,
) -> tuple[list[Trial], list[Trial], list[str]]:
    """Holds out `dev_frac` of speakers as a dev set.

    Test trials: official trials whose two speakers are both outside the dev set.
    Dev trials: seeded cross-session target pairs and impostor pairs drawn only from dev-speaker
    utterances, so no test speaker or test trial is ever seen during tuning.
    """
    utts = voxceleb_utterances(trials)
    speakers = sorted({speaker_of(u) for u in utts})
    rng = random.Random(seed)
    n_dev = max(2, int(round(dev_frac * len(speakers))))
    dev_spk = sorted(rng.sample(speakers, n_dev))
    dev_set = set(dev_spk)

    test = [t for t in trials if speaker_of(t.enroll) not in dev_set and speaker_of(t.test) not in dev_set]

    by_spk = defaultdict(list)
    for u in utts:
        if speaker_of(u) in dev_set:
            by_spk[speaker_of(u)].append(u)
    tar, non = [], []
    for s, us in by_spk.items():
        for i in range(len(us)):
            for j in range(i + 1, len(us)):
                if session_of(us[i]) != session_of(us[j]):
                    tar.append((us[i], us[j]))
    spk_list = sorted(by_spk)
    for a in range(len(spk_list)):
        for b in range(a + 1, len(spk_list)):
            for u in by_spk[spk_list[a]]:
                for v in by_spk[spk_list[b]]:
                    non.append((u, v))
    rng.shuffle(tar)
    rng.shuffle(non)
    dev = []
    for lab, pairs, n in ((1, tar, n_dev_target), (0, non, n_dev_nontarget)):
        for u, v in pairs[:n]:
            if rng.random() < 0.5:
                u, v = v, u
            dev.append(Trial(lab, u, v))
    dev.sort(key=lambda t: (t.enroll, t.test))
    return dev, test, dev_spk
