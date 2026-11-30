import torch

from ppot_sv.datasets import Trial, condition_utterances
from ppot_sv.state_cache import StateStatsCache, StateStatsWriter


def _write(root, n=11, K=6, C=4, shard=4):
    g = torch.Generator().manual_seed(0)
    w = StateStatsWriter(root, K, {}, shard_size=shard)
    for i in range(n):
        m = int(torch.randint(1, K + 1, (1,), generator=g))
        idx = torch.randperm(K, generator=g)[:m].sort().values
        w.add(f"u{i}", {
            "idx": idx, "count": torch.randint(1, 9, (m,), generator=g),
            "A": torch.rand(m, C, generator=g), "M": torch.rand(m, C, generator=g), "V": torch.rand(m, C, generator=g),
            "global_emb": torch.rand(3, generator=g), "n_frames": torch.tensor(10 + i),
        })
    w.close()


def test_filtered_load_matches_full(tmp_path):
    _write(tmp_path)
    full = StateStatsCache(tmp_path)
    for keep in ({"u1", "u5", "u10"}, {"u0"}, {"u4", "u5", "u6", "u7"}):
        sub = StateStatsCache(tmp_path, keep=keep)
        assert sub.utts == [u for u in full.utts if u in keep]
        fi = torch.tensor([full.index[u] for u in sub.utts])
        si = torch.arange(len(sub.utts))
        a, b = full.batch(fi, "cpu"), sub.batch(si, "cpu")
        for k in a:
            assert torch.equal(a[k], b[k])
        assert torch.equal(full.counts[fi], sub.counts)
        assert torch.equal(full.occupancy_all[fi], sub.occupancy_all)
        assert torch.equal(full.global_emb[fi], sub.global_emb)
        assert torch.equal(full.n_frames[fi], sub.n_frames)
    everything = StateStatsCache(tmp_path, keep=set(full.utts))
    for k in full.rows:
        assert torch.equal(full.rows[k], everything.rows[k])


def test_condition_utterances_split_by_side():
    lists = {"official": ([Trial(1, "a", "b")], [Trial(0, "c", "d")], [])}
    need = condition_utterances({"enroll": None, "test": 1.5}, lists)
    assert sorted(need["full"]) == ["a", "c"] and sorted(need["1.5s"]) == ["b", "d"]
    assert sorted(condition_utterances({"enroll": None, "test": None}, lists)["full"]) == ["a", "b", "c", "d"]
