from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _shrunk_std(
    std_rep: torch.Tensor,
    state_stds: torch.Tensor | None,
    state_counts: torch.Tensor | None,
    shrinkage_beta: float,
) -> torch.Tensor:
    if state_stds is None or state_counts is None:
        return std_rep
    w = state_counts.float().unsqueeze(-1)
    return (w * state_stds + shrinkage_beta * std_rep) / (w + shrinkage_beta)


class FrozenSpeechBrainECAPA(nn.Module):
    """Frozen SpeechBrain ECAPA-TDNN.

    Exposes pre-pooling MFA frames (100 Hz; width read from the checkpoint, 3072 for
    spkrec-ecapa-voxceleb), the ASP global std, the official L2-normalized embedding (192-dim)
    and the frozen asp_bn -> fc head for state means.
    """

    name = "ecapa"
    frame_rate = 100

    def __init__(self, device: str = "cuda", savedir: str | None = None):
        super().__init__()
        from speechbrain.inference.speaker import EncoderClassifier

        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=savedir or "pretrained_models/spkrec-ecapa-voxceleb",
            run_opts={"device": device},
        )
        self.classifier.eval()
        for p in self.classifier.parameters():
            p.requires_grad_(False)
        self.device = device
        emb_model = self.classifier.mods.embedding_model
        self.frame_dim = emb_model.asp_bn.norm.num_features // 2
        self.emb_dim = emb_model.fc.conv.out_channels

    @torch.inference_mode()
    def extract_frames_and_global(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """wav: [1, N] 16 kHz float32. Returns mfa_frames [T, D_f], global_std [D_f], global_emb [D]."""
        wav = wav.to(self.device).float()
        mods = self.classifier.mods
        lens = torch.ones(wav.shape[0], device=self.device)
        feats = mods.compute_features(wav)
        feats = mods.mean_var_norm(feats, lens)

        emb_model = mods.embedding_model
        x = feats.transpose(1, 2)
        xl = []
        for layer in emb_model.blocks:
            try:
                x = layer(x, lengths=lens)
            except TypeError:
                x = layer(x)
            xl.append(x)

        x = torch.cat(xl[1:], dim=1)
        mfa = emb_model.mfa(x)

        pooled = emb_model.asp(mfa, lengths=lens)
        global_std = pooled[0, self.frame_dim :, 0]

        global_emb = emb_model.fc(emb_model.asp_bn(pooled)).squeeze(-1)
        global_emb = F.normalize(global_emb, p=2, dim=-1).squeeze(0)
        return mfa.squeeze(0).transpose(0, 1), global_std, global_emb

    @torch.inference_mode()
    def official_embedding(self, wav: torch.Tensor) -> torch.Tensor:
        emb = self.classifier.encode_batch(wav.to(self.device).float())
        return F.normalize(emb.squeeze(), dim=-1)

    @torch.inference_mode()
    def project_state_means(
        self,
        state_means: torch.Tensor,
        global_std: torch.Tensor,
        state_stds: torch.Tensor | None = None,
        state_counts: torch.Tensor | None = None,
        shrinkage_beta: float = 10.0,
    ) -> torch.Tensor:
        """state_means [M, D_f] -> unnormalized state embeddings [M, D]."""
        emb_model = self.classifier.mods.embedding_model
        state_means = state_means.to(self.device).float()
        std_rep = global_std.to(self.device).float().unsqueeze(0).expand_as(state_means)
        std_use = _shrunk_std(std_rep, state_stds, state_counts, shrinkage_beta)
        cat = torch.cat([state_means, std_use], dim=-1).unsqueeze(-1)
        return emb_model.fc(emb_model.asp_bn(cat)).squeeze(-1)

    @torch.inference_mode()
    def extract_pooling_inputs(self, wav: torch.Tensor) -> dict[str, torch.Tensor]:
        """MFA frames x [C, T] (100 Hz), ASP channel-wise attention alpha [C, T] and the official embedding."""
        wav = wav.to(self.device).float()
        mods = self.classifier.mods
        lens = torch.ones(wav.shape[0], device=self.device)
        feats = mods.mean_var_norm(mods.compute_features(wav), lens)
        emb_model = mods.embedding_model
        x = feats.transpose(1, 2)
        xl = []
        for layer in emb_model.blocks:
            try:
                x = layer(x, lengths=lens)
            except TypeError:
                x = layer(x)
            xl.append(x)
        x = emb_model.mfa(torch.cat(xl[1:], dim=1))
        asp = emb_model.asp
        L = x.shape[-1]
        mean = x.mean(dim=2, keepdim=True)
        std = torch.sqrt(((x - mean) ** 2).mean(dim=2, keepdim=True).clamp(asp.eps))
        attn = torch.cat([x, mean.repeat(1, 1, L), std.repeat(1, 1, L)], dim=1)
        alpha = F.softmax(asp.conv(asp.tanh(asp.tdnn(attn))), dim=2)
        pooled = asp(x, lengths=lens)
        emb = F.normalize(emb_model.fc(emb_model.asp_bn(pooled)).squeeze(-1), dim=-1).squeeze(0)
        return {"x": x.squeeze(0), "alpha": alpha.squeeze(0), "global_emb": emb, "n_frames": torch.tensor(L)}

    @torch.inference_mode()
    def head(self, mean: torch.Tensor, std: torch.Tensor, n_frames: torch.Tensor | None = None) -> torch.Tensor:
        """[B, C] pooled mean/std -> unnormalized embeddings [B, D]."""
        emb_model = self.classifier.mods.embedding_model
        cat = torch.cat([mean.to(self.device).float(), std.to(self.device).float()], dim=-1).unsqueeze(-1)
        return emb_model.fc(emb_model.asp_bn(cat)).squeeze(-1)


class FrozenWavLMSV(nn.Module):
    """Frozen microsoft/wavlm-base-plus-sv x-vector model.

    Pre-pooling frames are the last TDNN layer outputs (1500-dim, 50 Hz); the head is the
    post-statistics-pooling linear layer (3000 -> 512).
    """

    name = "wavlm_sv"
    frame_rate = 50
    frame_dim = 1500
    emb_dim = 512

    def __init__(self, device: str = "cuda", model_id: str = "microsoft/wavlm-base-plus-sv"):
        super().__init__()
        from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

        self.processor = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = AutoModelForAudioXVector.from_pretrained(model_id).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.frame_dim = self.model.config.tdnn_dim[-1]
        self.emb_dim = self.model.config.xvector_output_dim

    def _inputs(self, wav: torch.Tensor) -> torch.Tensor:
        x = self.processor(
            wav.squeeze(0).float().cpu().numpy(), sampling_rate=16000, return_tensors="pt"
        ).input_values
        return x.to(self.device)

    @torch.inference_mode()
    def extract_frames_and_global(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.model
        x = self._inputs(wav)
        outputs = m.wavlm(x, output_hidden_states=m.config.use_weighted_layer_sum)
        if m.config.use_weighted_layer_sum:
            hs = torch.stack(outputs.hidden_states, dim=1)
            w = F.softmax(m.layer_weights, dim=-1)
            hs = (hs * w.view(-1, 1, 1)).sum(dim=1)
        else:
            hs = outputs[0]
        hs = m.projector(hs)
        for tdnn_layer in m.tdnn:
            hs = tdnn_layer(hs)
        frames = hs.squeeze(0)
        mean = frames.mean(dim=0)
        global_std = frames.std(dim=0)
        global_emb = m.feature_extractor(torch.cat([mean, global_std], dim=-1))
        return frames, global_std, F.normalize(global_emb, p=2, dim=-1)

    @torch.inference_mode()
    def official_embedding(self, wav: torch.Tensor) -> torch.Tensor:
        emb = self.model(self._inputs(wav)).embeddings
        return F.normalize(emb.squeeze(0), dim=-1)

    @torch.inference_mode()
    def project_state_means(
        self,
        state_means: torch.Tensor,
        global_std: torch.Tensor,
        state_stds: torch.Tensor | None = None,
        state_counts: torch.Tensor | None = None,
        shrinkage_beta: float = 10.0,
    ) -> torch.Tensor:
        state_means = state_means.to(self.device).float()
        std_rep = global_std.to(self.device).float().unsqueeze(0).expand_as(state_means)
        std_use = _shrunk_std(std_rep, state_stds, state_counts, shrinkage_beta)
        return self.model.feature_extractor(torch.cat([state_means, std_use], dim=-1))

    @torch.inference_mode()
    def extract_pooling_inputs(self, wav: torch.Tensor) -> dict[str, torch.Tensor]:
        """TDNN frames x [C, T] (50 Hz) with uniform pooling weights; std is unbiased in the official head."""
        frames, _, gemb = self.extract_frames_and_global(wav)
        T = frames.shape[0]
        x = frames.T.contiguous()
        alpha = torch.full_like(x, 1.0 / T)
        return {"x": x, "alpha": alpha, "global_emb": gemb, "n_frames": torch.tensor(T)}

    @torch.inference_mode()
    def head(self, mean: torch.Tensor, std: torch.Tensor, n_frames: torch.Tensor | None = None) -> torch.Tensor:
        std = std.to(self.device).float()
        if n_frames is not None:
            n = n_frames.to(self.device).float().clamp_min(2).unsqueeze(-1)
            std = std * torch.sqrt(n / (n - 1))
        return self.model.feature_extractor(torch.cat([mean.to(self.device).float(), std], dim=-1))


def _import_wespeaker_campplus():
    """Imports wespeaker.models.campplus without running wespeaker/__init__ (which pulls in CLI deps)."""
    import importlib
    import importlib.util
    import sys
    import types
    from pathlib import Path

    if "wespeaker.models.campplus" in sys.modules:
        return sys.modules["wespeaker.models.campplus"]
    spec = importlib.util.find_spec("wespeaker")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("wespeaker is not installed")
    root = Path(list(spec.submodule_search_locations)[0])
    for name, path in (("wespeaker", root), ("wespeaker.models", root / "models")):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(path)]
            sys.modules[name] = m
    return importlib.import_module("wespeaker.models.campplus")


class FrozenCAMPPlus(nn.Module):
    """Frozen WeSpeaker CAM++ (VoxCeleb2-dev). Frames: 512-dim at 50 Hz before TSTP; head: dense (linear + BN)."""

    name = "campplus"
    frame_rate = 50

    def __init__(self, device: str = "cuda", repo_id: str = "Wespeaker/wespeaker-voxceleb-campplus"):
        super().__init__()
        import yaml
        from huggingface_hub import hf_hub_download

        campplus = _import_wespeaker_campplus()
        cfg = yaml.safe_load(open(hf_hub_download(repo_id, "config.yaml")))
        self.model = campplus.CAMPPlus(**cfg["model_args"])
        state = torch.load(hf_hub_download(repo_id, "avg_model.pt"), map_location="cpu")
        missing, _ = self.model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"CAM++ checkpoint is missing keys: {missing[:5]}")
        self.model = self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.frame_dim = self.model.pool.in_dim
        self.emb_dim = cfg["model_args"]["embed_dim"]

    def _fbank(self, wav: torch.Tensor) -> torch.Tensor:
        import torchaudio.compliance.kaldi as kaldi

        f = kaldi.fbank(wav.float().cpu() * (1 << 15), num_mel_bins=80, frame_length=25, frame_shift=10,
                        dither=0.0, sample_frequency=16000, window_type="hamming", use_energy=False)
        return (f - f.mean(dim=0)).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def _frames(self, wav: torch.Tensor) -> torch.Tensor:
        x = self._fbank(wav).permute(0, 2, 1)
        x = self.model.head(x)
        for layer in self.model.xvector[:-2]:
            x = layer(x)
        return x.squeeze(0)  # [C, T]

    @torch.inference_mode()
    def official_embedding(self, wav: torch.Tensor) -> torch.Tensor:
        out = self.model(self._fbank(wav))
        out = out[-1] if isinstance(out, tuple) else out
        return F.normalize(out.squeeze(0), dim=-1)

    @torch.inference_mode()
    def extract_pooling_inputs(self, wav: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self._frames(wav)
        T = x.shape[1]
        stats = self.model.xvector.stats(x.unsqueeze(0))
        emb = F.normalize(self.model.xvector.dense(stats).squeeze(0), dim=-1)
        return {"x": x, "alpha": torch.full_like(x, 1.0 / T), "global_emb": emb, "n_frames": torch.tensor(T)}

    @torch.inference_mode()
    def head(self, mean: torch.Tensor, std: torch.Tensor, n_frames: torch.Tensor | None = None) -> torch.Tensor:
        """std is the biased weighted std from re-pooling; TSTP uses sqrt(unbiased var + 1e-7)."""
        var = std.to(self.device).float() ** 2
        if n_frames is not None:
            n = n_frames.to(self.device).float().clamp_min(2).unsqueeze(-1)
            var = var * n / (n - 1)
        sd = torch.sqrt(var + 1e-7)
        return self.model.xvector.dense(torch.cat([mean.to(self.device).float(), sd], dim=-1))


def build_speaker_extractor(name: str, device: str = "cuda") -> nn.Module:
    if name == "ecapa":
        return FrozenSpeechBrainECAPA(device=device)
    if name == "wavlm_sv":
        return FrozenWavLMSV(device=device)
    if name == "campplus":
        return FrozenCAMPPlus(device=device)
    raise ValueError(f"Unknown speaker backbone: {name}")
