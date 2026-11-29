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
        layer: int | list[int] = 9,
        utt_cmvn: bool = True,
        device: str = "cuda",
        amp: bool = True,
    ):
        super().__init__()
        model_id = PHONETIC_MODELS.get(model_id, model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.layers = list(layer) if isinstance(layer, (list, tuple)) else [layer]
        top = max(self.layers)
        blocks = self.model.encoder.layers
        if top < len(blocks):
            # hidden_states[l] is the raw output of block l; later blocks are unused.
            self.model.encoder.layers = blocks[: top + 1]
        self.layer = self.layers[0]
        self.utt_cmvn = utt_cmvn
        self.device = device
        self.amp = amp and str(device).startswith("cuda")

    @staticmethod
    def _post(z: torch.Tensor, utt_cmvn: bool) -> torch.Tensor:
        if utt_cmvn and z.shape[0] > 4:
            z = (z - z.mean(dim=0, keepdim=True)) / (z.std(dim=0, keepdim=True) + 1e-6)
        return F.normalize(z, p=2, dim=-1)

    @torch.inference_mode()
    def _hidden(self, wav: torch.Tensor):
        wav = wav.to(self.device).float()
        wav_norm = (wav - wav.mean(dim=-1, keepdim=True)) / (wav.std(dim=-1, keepdim=True) + 1e-7)
        ctx = torch.autocast("cuda", dtype=torch.float16) if self.amp else contextlib.nullcontext()
        with ctx:
            return self.model(wav_norm, output_hidden_states=True).hidden_states

    @torch.inference_mode()
    def extract(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [1, N] 16 kHz float32. Returns z: [T_50hz, D_c] L2-normalized."""
        return self._post(self._hidden(wav)[self.layer].squeeze(0).float(), self.utt_cmvn)

    @torch.inference_mode()
    def extract_all(self, wav: torch.Tensor, cmvn: tuple[bool, ...] = (True,)) -> dict[tuple[int, bool], torch.Tensor]:
        """One forward pass; returns {(layer, utt_cmvn): z} for every configured layer."""
        hs = self._hidden(wav)
        return {(l, c): self._post(hs[l].squeeze(0).float(), c) for l in self.layers for c in cmvn}


class FrozenPhoneOracle(nn.Module):
    """Supervised phone oracle: a frozen CTC phone recognizer (wav2vec2 fine-tuned on espeak IPA phones).

    extract_all() returns one-hot frame labels (argmax over non-blank phone tokens) at 50 Hz, so a codebook
    with identity centroids and 0/1 cost assigns every frame to its recognized phone."""

    def __init__(self, model_id: str = "facebook/wav2vec2-lv-60-espeak-cv-ft", device: str = "cuda", **_):
        super().__init__()
        from transformers import AutoModelForCTC, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForCTC.from_pretrained(model_id).to(device).eval()
        vocab = self.processor.tokenizer.get_vocab()
        special = {self.processor.tokenizer.pad_token, self.processor.tokenizer.unk_token, "<s>", "</s>", "|", " "}
        self.phones = sorted((i, t) for t, i in vocab.items() if t not in special)
        self.keep = torch.tensor([i for i, _ in self.phones], device=device)
        self.K = len(self.phones)
        self.device = device
        self.layers = [0]

    @torch.inference_mode()
    def extract_all(self, wav: torch.Tensor, cmvn=(True,)) -> dict[tuple[int, bool], torch.Tensor]:
        x = self.processor(wav.squeeze(0).cpu().numpy(), sampling_rate=16000, return_tensors="pt").input_values.to(self.device)
        logits = self.model(x).logits.squeeze(0).float()[:, self.keep]
        z = F.one_hot(logits.argmax(1), self.K).float()
        return {(0, c): z for c in cmvn}
