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


def build_speaker_extractor(name: str, device: str = "cuda") -> nn.Module:
    if name == "ecapa":
        return FrozenSpeechBrainECAPA(device=device)
    if name == "wavlm_sv":
        return FrozenWavLMSV(device=device)
    raise ValueError(f"Unknown speaker backbone: {name}")
