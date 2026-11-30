from __future__ import annotations

import hashlib
import itertools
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


# ---------------------------------------------------------------- VCTK (text-controlled lists)

_STOP = set(
    "a an the and or but if of to in on at by for with from as is are was were be been being it its this that these those "
    "i you he she we they me him her us them my your his our their not no so do does did have has had will would can could "
    "there here what which who whom when where why how all any some than then too very just also into about over up down out".split()
)


def normalize_text(t: str) -> str:
    return " ".join("".join(ch.lower() if ch.isalnum() or ch == "'" else " " for ch in t).split())


def content_words(t: str) -> frozenset:
    return frozenset(w for w in normalize_text(t).split() if w not in _STOP)


def vctk_corpus(root: str | Path, mic: str = "mic1") -> dict[str, tuple[Path, str]]:
    """{utt 'pXXX/pXXX_NNN': (flac path, transcript)} for utterances that have a transcript."""
    root = Path(root)
    out = {}
    for txt in sorted((root / "txt").glob("*/*.txt")):
        spk, stem = txt.parent.name, txt.stem
        wav = root / "wav48_silence_trimmed" / spk / f"{stem}_{mic}.flac"
        if wav.exists():
            out[f"{spk}/{stem}"] = (wav, txt.read_text(encoding="utf-8", errors="ignore").strip())
    return out


def _sample_pairs(rng: random.Random, pool: list, n: int, ok, max_tries: int = 200) -> list:
    """Draws n distinct (u, v) pairs uniformly from `pool` x `pool` satisfying ok(u, v)."""
    seen, out = set(), []
    tries = 0
    while len(out) < n and tries < n * max_tries:
        tries += 1
        u, v = rng.choice(pool), rng.choice(pool)
        if u == v or (u, v) in seen or (v, u) in seen or not ok(u, v):
            continue
        seen.add((u, v))
        out.append((u, v))
    return out


def build_vctk_lists(root: str | Path, seed: int = 0, dev_frac: float = 0.1, n_test: int = 5000, n_dev: int = 2000) -> dict:
    """Three balanced, speaker-disjoint dev/test lists on VCTK:

    shared_text:   impostors read exactly the same prompt as the enrollment; targets read a different
                   shared prompt (content similarity favours impostors).
    disjoint_text: targets and impostors read texts with no common content word.
    overlap_text:  targets and impostors share at least half of their content words (but not the same prompt).
    Returns {list: {"dev": [Trial], "test": [Trial], "dev_speakers": [...]}} and the corpus dict.
    """
    corpus = vctk_corpus(root)
    text = {u: normalize_text(t) for u, (_, t) in corpus.items()}
    words = {u: content_words(t) for u, (_, t) in corpus.items()}
    speakers = sorted({speaker_of(u) for u in corpus})
    rng = random.Random(seed)
    dev_spk = sorted(rng.sample(speakers, max(2, int(round(dev_frac * len(speakers))))))
    readers = defaultdict(set)
    for u, t in text.items():
        readers[t].add(speaker_of(u))
    shared = {t for t, s in readers.items() if len(s) >= 10}

    def jacc(u, v):
        a, b = words[u], words[v]
        return len(a & b) / max(1, len(a | b))

    lists = {}
    for split, spk_set, n in (("dev", set(dev_spk), n_dev), ("test", set(speakers) - set(dev_spk), n_test)):
        utts = sorted(u for u in corpus if speaker_of(u) in spk_set)
        by_spk = defaultdict(list)
        for u in utts:
            by_spk[speaker_of(u)].append(u)
        sh = [u for u in utts if text[u] in shared]
        by_text = defaultdict(list)
        for u in sh:
            by_text[text[u]].append(u)
        r = random.Random(f"{seed}|{split}")
        same = lambda u, v: speaker_of(u) == speaker_of(v)  # noqa: E731
        defs = {
            "shared_text": (
                _sample_pairs(r, sh, n, lambda u, v: same(u, v) and text[u] != text[v]),
                [(u, v) for t in sorted(by_text) for u, v in itertools.combinations(sorted(by_text[t]), 2) if not same(u, v)],
            ),
            "disjoint_text": (
                _sample_pairs(r, utts, n, lambda u, v: same(u, v) and not (words[u] & words[v]) and len(words[u]) > 1 and len(words[v]) > 1),
                _sample_pairs(r, utts, n, lambda u, v: not same(u, v) and not (words[u] & words[v]) and len(words[u]) > 1 and len(words[v]) > 1),
            ),
            "overlap_text": (
                _sample_pairs(r, utts, n, lambda u, v: same(u, v) and text[u] != text[v] and jacc(u, v) >= 0.5),
                _sample_pairs(r, utts, n, lambda u, v: not same(u, v) and text[u] != text[v] and jacc(u, v) >= 0.5),
            ),
        }
        for name, (tar, non) in defs.items():
            if len(non) > n:
                non = r.sample(non, n)
            tr = [Trial(1, *p) for p in tar] + [Trial(0, *p) for p in non]
            tr = [t if r.random() < 0.5 else Trial(t.label, t.test, t.enroll) for t in tr]
            lists.setdefault(name, {"dev_speakers": dev_spk})[split] = sorted(tr, key=lambda t: (t.enroll, t.test))
    return lists, corpus


# ---------------------------------------------------------------- CN-Celeb (evaluation set)


def read_cnceleb_eval(root: str | Path) -> tuple[list[Trial], dict[str, Path]]:
    """Official CN-Celeb(E) trials. Enrollment ids map to eval/enroll/<id>.flac, tests to eval/test/<file>.
    Utterance keys are '<speaker>/<file stem>' so that speaker_of() works."""
    root = Path(root)
    paths: dict[str, Path] = {}
    trials = []
    for line in (root / "eval" / "lists" / "trials.lst").read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        enr, tst, lab = parts[0], parts[1], int(parts[2])
        e_spk = enr.split("-")[0]
        e_key = f"{e_spk}/{enr}"
        paths[e_key] = root / "eval" / "enroll" / f"{enr}.flac"
        t_name = Path(tst).name
        t_key = f"{t_name.split('-')[0]}/{Path(t_name).stem}"
        paths[t_key] = root / "eval" / "test" / f"{Path(t_name).stem}.flac"
        trials.append(Trial(lab, e_key, t_key))
    return trials, paths


def cnceleb_split(
    trials: list[Trial], dev_frac: float = 0.1, seed: int = 0, max_nontarget: int | None = None
) -> tuple[list[Trial], list[Trial], list[str]]:
    """Speaker-disjoint split of the official list: dev = trials whose enrollment and test speakers are both
    dev speakers; test = trials with neither speaker in dev. With max_nontarget, every target trial is kept
    and a seeded random subset of non-target trials is drawn (for both splits)."""
    spks = sorted({speaker_of(t.enroll) for t in trials})
    rng = random.Random(seed)
    dev_spk = sorted(rng.sample(spks, max(2, int(round(dev_frac * len(spks))))))
    d = set(dev_spk)
    dev = [t for t in trials if speaker_of(t.enroll) in d and speaker_of(t.test) in d]
    test = [t for t in trials if speaker_of(t.enroll) not in d and speaker_of(t.test) not in d]
    if max_nontarget:
        out = []
        for part in (dev, test):
            tar = [t for t in part if t.label == 1]
            non = [t for t in part if t.label == 0]
            if len(non) > max_nontarget:
                non = rng.sample(non, max_nontarget)
            out.append(sorted(tar + non, key=lambda t: (t.enroll, t.test)))
        dev, test = out
    return dev, test, dev_spk


# ---------------------------------------------------------------- corpus registry


def corpus_trial_lists(cfg: dict) -> tuple[dict[str, tuple[list[Trial], list[Trial], list[str]]], callable]:
    """{list name: (dev, test, dev_speakers)} and a resolver utt -> waveform path for cfg['corpus']."""
    corpus = cfg.get("corpus", "vox1_o")
    d = cfg["data"]
    if corpus == "vox1_o":
        trials = read_voxceleb_trials(cfg["paths"]["voxceleb1_trials"])
        dev, test, spk = speaker_disjoint_split(trials, d["dev_frac"], cfg["seed"], d["n_dev_target"], d["n_dev_nontarget"])
        root = Path(cfg["paths"]["voxceleb1_wav"])
        return {"official": (dev, test, spk)}, lambda u: root / u
    if corpus == "vctk":
        lists, corp = build_vctk_lists(cfg["paths"]["vctk"], cfg["seed"], d["dev_frac"], d["n_test_per_class"], d["n_dev_per_class"])
        return {k: (v["dev"], v["test"], v["dev_speakers"]) for k, v in lists.items()}, lambda u: corp[u][0]
    if corpus == "cnceleb":
        trials, paths = read_cnceleb_eval(cfg["paths"]["cnceleb"])
        dev, test, spk = cnceleb_split(trials, d["dev_frac"], cfg["seed"], d.get("max_nontarget"))
        return {"official": (dev, test, spk)}, lambda u: paths[u]
    raise ValueError(f"unknown corpus {corpus}")


def corpus_utterances(cfg: dict) -> tuple[list[str], callable]:
    lists, resolve = corpus_trial_lists(cfg)
    utts = sorted({u for dev, test, _ in lists.values() for t in dev + test for u in (t.enroll, t.test)})
    return utts, resolve


def condition_utterances(cond: dict, lists: dict) -> dict[str, set[str]]:
    """Utterances needed per cached duration key for one evaluation condition."""
    dev, test, _ = lists[cond.get("list", "official")]
    need: dict[str, set[str]] = {}
    need.setdefault(condition_key(cond["enroll"]), set()).update(t.enroll for t in dev + test)
    need.setdefault(condition_key(cond["test"]), set()).update(t.test for t in dev + test)
    return need
