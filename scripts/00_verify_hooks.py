"""Hard gate: manual frame -> head passes must reproduce the official embeddings (< 1e-5)."""
from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from ppot_sv.datasets import energy_vad, load_wav
from ppot_sv.models.phonetic_extractors import PHONETIC_MODELS, FrozenSSLPhoneticExtractor
from ppot_sv.models.speaker_extractors import FrozenSpeechBrainECAPA, FrozenWavLMSV, build_speaker_extractor
from ppot_sv.pooling import repool, state_suff_stats, upsample_states

TOL = 1e-5


def find_wavs(cfg: dict, n: int) -> list[Path]:
    found: list[Path] = []
    trials = Path(cfg["paths"].get("voxceleb1_trials", ""))
    wav_root = Path(cfg["paths"].get("voxceleb1_wav", ""))
    if trials.is_file() and wav_root.is_dir():
        seen: list[str] = []
        for line in trials.read_text().splitlines():
            for u in line.split()[1:]:
                if u not in seen:
                    seen.append(u)
            if len(seen) >= n:
                return [wav_root / u for u in seen[:n]]
    for key, pat in (("voxceleb1_wav", "*.wav"), ("librispeech", "*.flac")):
        root = Path(cfg["paths"].get(key, ""))
        if root.is_dir():
            for p in sorted(root.rglob(pat)):
                found.append(p)
                if len(found) >= n:
                    return found
    return found


def check_ecapa(wavs: list[torch.Tensor], device: str) -> bool:
    m = FrozenSpeechBrainECAPA(device=device)
    emb_model = m.classifier.mods.embedding_model
    ok = True
    for i, w in enumerate(wavs):
        _, gstd, gemb = m.extract_frames_and_global(w)
        off = m.official_embedding(w)
        d_emb = float((gemb - off).abs().max())

        with torch.inference_mode():
            mods = m.classifier.mods
            lens = torch.ones(1, device=device)
            feats = mods.mean_var_norm(mods.compute_features(w.to(device)), lens)
            x = feats.transpose(1, 2)
            xl = []
            for layer in emb_model.blocks:
                try:
                    x = layer(x, lengths=lens)
                except TypeError:
                    x = layer(x)
                xl.append(x)
            pooled = emb_model.asp(emb_model.mfa(torch.cat(xl[1:], dim=1)), lengths=lens)
        mu = pooled[0, : m.frame_dim, 0]
        head = F.normalize(m.project_state_means(mu.unsqueeze(0), gstd), dim=-1).squeeze(0)
        d_head = float((head - off).abs().max())
        passed = d_emb < TOL and d_head < TOL
        ok &= passed
        print(f"[ecapa] wav{i} T={w.shape[1] / 16000:.2f}s  |manual-official|={d_emb:.2e}  |head-official|={d_head:.2e}  {'PASS' if passed else 'FAIL'}")
    if not ok:
        print(inspect.getsource(emb_model.forward))
    return ok


def check_wavlm_sv(wavs: list[torch.Tensor], device: str) -> bool:
    m = FrozenWavLMSV(device=device)
    ok = True
    for i, w in enumerate(wavs):
        frames, gstd, gemb = m.extract_frames_and_global(w)
        off = m.official_embedding(w)
        d_emb = float((gemb - off).abs().max())
        head = F.normalize(m.project_state_means(frames.mean(0, keepdim=True), gstd), dim=-1).squeeze(0)
        d_head = float((head - off).abs().max())
        passed = d_emb < TOL and d_head < TOL
        ok &= passed
        print(f"[wavlm_sv] wav{i} frames={tuple(frames.shape)}  |manual-official|={d_emb:.2e}  |head-official|={d_head:.2e}  {'PASS' if passed else 'FAIL'}")
    if not ok:
        print(inspect.getsource(m.model.forward))
    return ok


def check_repool(wavs: list[torch.Tensor], device: str, backbone: str, K: int = 50) -> bool:
    """Per-state attentive statistics recombined with rho = 1 must reproduce the official embedding."""
    m = build_speaker_extractor(backbone, device=device)
    ok = True
    g = torch.Generator().manual_seed(0)
    for i, w in enumerate(wavs):
        pin = m.extract_pooling_inputs(w)
        off = m.official_embedding(w)
        T = pin["x"].shape[1]
        states = upsample_states(torch.randint(0, K, (max(1, T // 2),), generator=g), T).to(pin["x"].device)
        st = state_suff_stats(pin["x"], pin["alpha"], states, K)
        dense = {k: torch.zeros(1, K, pin["x"].shape[0], device=pin["x"].device) for k in ("A", "M", "V")}
        for k in dense:
            dense[k][0, st["idx"]] = st[k]
        mean, std = repool(dense["A"], dense["M"], dense["V"], torch.ones(1, K, device=pin["x"].device))
        emb = F.normalize(m.head(mean, std, pin["n_frames"].reshape(1)), dim=-1)[0]
        d_glob = float((pin["global_emb"] - off).abs().max())
        d_rep = float((emb - off).abs().max())
        passed = d_glob < TOL and d_rep < TOL
        ok &= passed
        print(f"[{backbone} repool] wav{i} T={T}  |pooling-inputs-official|={d_glob:.2e}  |state-repool-official|={d_rep:.2e}  {'PASS' if passed else 'FAIL'}")
    return ok


def check_phonetic(wavs: list[torch.Tensor], device: str, model: str, layer: int) -> bool:
    from transformers import AutoModel

    trunc = FrozenSSLPhoneticExtractor(model, layer=layer, utt_cmvn=False, device=device, amp=False)
    full = AutoModel.from_pretrained(PHONETIC_MODELS.get(model, model)).to(device).eval()
    ok = True
    for i, w in enumerate(wavs):
        z = trunc.extract(w)
        with torch.inference_mode():
            x = w.to(device)
            x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-7)
            ref = F.normalize(full(x, output_hidden_states=True).hidden_states[layer].squeeze(0).float(), dim=-1)
        d = float((z - ref).abs().max())
        passed = d < 1e-4
        ok &= passed
        print(f"[{model} L{layer}] wav{i} T={z.shape[0]}  |truncated-full|={d:.2e}  {'PASS' if passed else 'FAIL'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/day1_killswitch.yaml")
    ap.add_argument("--wavs", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--backbones", nargs="*", default=["ecapa", "wavlm_sv", "campplus"])
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    paths = [Path(p) for p in args.wavs] if args.wavs else find_wavs(cfg, args.n)
    if len(paths) < args.n:
        print(f"need at least {args.n} real waveforms, found {len(paths)}")
        return 2
    wavs = [energy_vad(load_wav(p)) for p in paths[: args.n]]
    print(f"device={device}  files={[str(p) for p in paths[: args.n]]}")

    results = {}
    if "ecapa" in args.backbones:
        results["ecapa"] = check_ecapa(wavs, device)
    if "wavlm_sv" in args.backbones:
        results["wavlm_sv"] = check_wavlm_sv(wavs, device)
    for b in args.backbones:
        results[f"{b}_repool"] = check_repool(wavs, device, b)
    results["phonetic"] = check_phonetic(wavs, device, cfg["phonetic"]["model"], cfg["phonetic"]["layer"])
    print("SUMMARY " + "  ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in results.items()))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
