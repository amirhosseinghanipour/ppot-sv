"""Writes the supervised phone-oracle codebook: identity centroids over recognized phones, 0/1 phone cost,
and per-backbone background means of attentive per-phone embeddings on the LibriSpeech background set."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from ppot_sv.codebook import Codebook
from ppot_sv.datasets import librispeech_background, prepare_waveform
from ppot_sv.models.phonetic_extractors import FrozenPhoneOracle
from ppot_sv.models.speaker_extractors import build_speaker_extractor
from ppot_sv.pooling import state_embeddings, utterance_state_record
from ppot_sv.state_cache import codebook_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_background", type=int, default=1000)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    oracle = FrozenPhoneOracle(device=device)
    K = oracle.K
    cid = codebook_id("phone_oracle", 0, True, K)
    out = Path(cfg["paths"]["cache"]) / "codebooks" / f"{cid}.safetensors"
    spks = {b: build_speaker_extractor(b, device=device) for b in cfg["backbones"]}
    acc = {b: [torch.zeros(K, s.emb_dim, dtype=torch.float64), torch.zeros(K, dtype=torch.float64)] for b, s in spks.items()}
    occ = torch.zeros(K)
    for i, (u, p) in enumerate(librispeech_background(cfg["paths"]["librispeech"], args.n_background, seed=cfg["seed"])):
        w = prepare_waveform(p, None, u, vad=cfg["data"]["vad"])
        states = oracle.extract_all(w)[(0, True)].argmax(1)
        occ += torch.bincount(states.cpu(), minlength=K).float()
        for b, s in spks.items():
            rec = utterance_state_record(s.extract_pooling_inputs(w), states, K)
            e, _ = state_embeddings(s.head, rec)
            acc[b][0].index_add_(0, rec["idx"].cpu(), e.double().cpu())
            acc[b][1].index_add_(0, rec["idx"].cpu(), torch.ones(len(rec["idx"]), dtype=torch.float64))
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}", flush=True)
    tensors = {}
    for b, (s, n) in acc.items():
        mu_g = s.sum(0) / n.sum()
        tensors[f"mu_state_{b}"] = torch.where((n > 0).unsqueeze(1), s / n.clamp_min(1).unsqueeze(1), mu_g.unsqueeze(0)).float()
        tensors[f"mu_global_{b}"] = mu_g.float()
        tensors[f"bg_count_{b}"] = n.float()
    C = 1.0 - torch.eye(K)
    p = occ / occ.sum()
    meta = {"id": cid, "phones": [t for _, t in oracle.phones], "perplexity": float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())), "phones_seen": int((occ > 0).sum())}
    Codebook(torch.eye(K), C, tensors, meta).save(out)
    print(cid, {k: v for k, v in meta.items() if k != "phones"})


if __name__ == "__main__":
    main()
