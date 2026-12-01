"""Scoring latency (ms/trial, single and batched) and storage (bytes/utterance)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
import yaml

from ppot_sv.codebook import Codebook
from ppot_sv.datasets import condition_key, condition_utterances, corpus_trial_lists
from ppot_sv.state_cache import StateStatsCache, codebook_id


def timed(fn, device: str, n: int, reps: int = 5) -> float:
    fn()
    ts = []
    for _ in range(reps):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts)) / n


def main() -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    ev07 = import_module("07_eval_repool")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--store", default="main")
    ap.add_argument("--backbone", default="ecapa")
    ap.add_argument("--condition", default="full_vs_1.5s")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    st = cfg["stores"][args.store]
    cid = codebook_id(st["ssl"], st["layer"], st["cmvn"], st["K"])
    cb = Codebook.load(Path(cfg["paths"]["cache"]) / "codebooks" / f"{cid}.safetensors")
    cond = next(c for c in cfg["conditions"] if c["name"] == args.condition)
    test = corpus_trial_lists(cfg)[0][cond.get("list", "official")][1][:512]
    root = Path(cfg["paths"]["cache"]) / "stats" / cfg.get("corpus", "vox1_o") / args.backbone / cid
    need = condition_utterances({**cond, "list": "official"}, {"official": ([], test, [])})
    caches = {k: StateStatsCache(root / k, n_min=cfg["scoring"]["n_min"], keep=u) for k, u in need.items()}
    E, T = caches[condition_key(cond["enroll"])], caches[condition_key(cond["test"])]
    out: dict = {"cpu_threads": torch.get_num_threads(), "bytes_global": E.global_emb.shape[1] * 2}
    for name, c in (("enroll", E), ("test", T)):
        rows = c.length.float().mean().item()
        out[f"{name}_states_per_utt"] = rows
        out[f"{name}_bytes_full_stats"] = rows * (3 * c.dim * 2 + 4)
        out[f"{name}_bytes_prototypes"] = rows * (c.global_emb.shape[1] * 2 + 4)
    for device in ("cuda", "cpu") if torch.cuda.is_available() else ("cpu",):
        cfg["scoring"]["batch_size"] = cfg["scoring"]["repool_batch_size"] = 256
        ev = ev07.Evaluator(cfg, E, T, cb, args.backbone, device, None)
        tau = ev.tau(25)
        for n in (1, 256):
            ts = ev07.Trials(test, E, T)
            ts.ie, ts.it = ts.ie[:n], ts.it[:n]
            fns = {
                "global_cosine": lambda: ev.global_cosine(ts),
                "dustbin_ppot": lambda: ev.ot_family(ts, "dustbin_ppot", tau=tau, eps=0.05),
                "balanced_ot": lambda: ev.ot_family(ts, "balanced_ot", eps=0.05),
                "crasp": lambda: ev.crasp(ts, 25, 0.05),
            }
            for k, f in fns.items():
                out[f"{device}_batch{n}_{k}_ms_per_trial"] = timed(f, device, n)
        del ev
    print(json.dumps(out, indent=2))
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
