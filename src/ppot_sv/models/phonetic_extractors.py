from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

PHONETIC_MODELS = {
    "hubert_large": "facebook/hubert-large-ll60k",
    "wavlm_large": "microsoft/wavlm-large",
    "mhubert_147": "utter-project/mHuBERT-147",
}


class FrozenSSLPhoneticExtractor(nn.Module):
    """50 Hz phonetic frames from a frozen SSL layer (HuBERT-Large, WavLM-Large, mHuBERT-147)."""

    def __init__(
        self,
        model_id: str = "facebook/hubert-large-ll60k",
        layer: int = 9,
        utt_cmvn: bool = True,
        device: str = "cuda",
        amp: bool = True,
    ):
        super().__init__()
        model_id = PHONETIC_MODELS.get(model_id, model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        layers = self.model.encoder.layers
        if layer < len(layers):
            # hidden_states[layer] is the raw output of block `layer`; later blocks are unused.
            self.model.encoder.layers = layers[: layer + 1]
        self.layer = layer
        self.utt_cmvn = utt_cmvn
        self.device = device
        self.amp = amp and str(device).startswith("cuda")

    @torch.inference_mode()
    def extract(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [1, N] 16 kHz float32. Returns z: [T_50hz, D_c] L2-normalized."""
        wav = wav.to(self.device).float()
        wav_norm = (wav - wav.mean(dim=-1, keepdim=True)) / (wav.std(dim=-1, keepdim=True) + 1e-7)
        ctx = torch.autocast("cuda", dtype=torch.float16) if self.amp else contextlib.nullcontext()
        with ctx:
            out = self.model(wav_norm, output_hidden_states=True)
        z = out.hidden_states[self.layer].squeeze(0).float()
        if self.utt_cmvn and z.shape[0] > 4:
            z = (z - z.mean(dim=0, keepdim=True)) / (z.std(dim=0, keepdim=True) + 1e-6)
        return F.normalize(z, p=2, dim=-1)
