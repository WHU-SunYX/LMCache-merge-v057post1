# SPDX-License-Identifier: Apache-2.0

# Standard
from pathlib import Path
import json

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm.gpu_coarse_pq import (
    encode_torch,
    score_torch,
    score_torch_topm,
    train_torch,
)
from lmcache.integration.vllm.gpu_coarse_selector import (
    CANDIDATE_KEYS,
    CoarseOptions,
    GpuCoarseSelector,
)


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("top_m", [3, 12])
def test_pq_head_shards_match_full_head_scoring(tp_size: int, top_m: int) -> None:
    rng = torch.Generator().manual_seed(5411)
    keys = torch.randn(24, 4, 8, generator=rng).bfloat16()
    query = torch.randn(8, 8, generator=rng).bfloat16()
    books = train_torch(keys, subspaces=2, codewords=4, iterations=2)
    codes = encode_torch(books, keys.reshape(6, 4, 4, 8))
    expected = score_torch(books, codes, query, 0.5, top_m)

    rank_scores = []
    heads_per_rank = keys.shape[1] // tp_size
    for rank in range(tp_size):
        first = rank * heads_per_rank
        last = first + heads_per_rank
        local_keys = keys[:, first:last]
        local_books = train_torch(
            local_keys, subspaces=2, codewords=4, iterations=2, head_offset=first
        )
        local_codes = encode_torch(
            local_books, local_keys.reshape(6, 4, heads_per_rank, 8)
        )
        assert torch.equal(local_books, books[first:last])
        assert torch.equal(local_codes, codes[:, :, first:last])
        rank_scores.append(
            score_torch_topm(
                local_books, local_codes, query[2 * first : 2 * last], top_m
            )
        )

    gathered = torch.cat(rank_scores, dim=1)
    actual = gathered.topk(top_m, dim=1).values.mean(dim=1) * 0.5
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("mode", ["shadow", "on"])
def test_tp_pq_uses_request_local_descriptors_and_recall(
    mode: str, tmp_path: Path
) -> None:
    trace = tmp_path / "coarse.jsonl"
    options = CoarseOptions.from_extra(
        {
            "lmcache.aissd_gpu_coarse_mode": mode,
            "lmcache.aissd_gpu_coarse_algorithm": "pq_codebook_lookup_topm",
            "lmcache.aissd_gpu_coarse_candidates": 3,
            "lmcache.aissd_gpu_coarse_keep_recent": 1,
            "lmcache.aissd_gpu_coarse_shadow_budgets": "3",
            "lmcache.aissd_gpu_coarse_trace_path": str(trace),
        },
        chunk_size=4,
        top_n=2,
    )
    selector = GpuCoarseSelector(options)
    assert not selector.needs_scoring(2)
    assert selector.needs_scoring(5)
    assert selector.needs_scoring(6)

    starts = torch.tensor(
        [[0, 4, 8, 12, 16, 20], [0, 4, 0, 0, 0, 0], [0, 4, 8, 12, 16, 0]],
        dtype=torch.int32,
    )
    descriptors = torch.arange(36, dtype=torch.int64).reshape(3, 6, 2) + 100
    counts = torch.tensor([6, 2, 5], dtype=torch.int32)
    ids = torch.tensor(
        [[20, 21, 22, 23, 24, 25], [40, 41, 0, 0, 0, 0], [60, 61, 62, 63, 64, 0]],
        dtype=torch.int32,
    )
    context = {
        **{key: descriptors for key in CANDIDATE_KEYS},
        "aissd_candidate_count": counts,
        "aissd_candidate_token_start": starts,
        "aissd_candidate_token_end": starts + 4,
        "aissd_candidate_chunk_ids": ids,
        "aissd_top_m": 2,
        "aissd_score_mode_code": 1,
        "aissd_tp_size": 4,
        "aissd_tp_coarse_rows": ((0, 6), (2, 5)),
        "aissd_tp_decode_steps": (2, 0, 7),
        "req_ids": ["warm-a", "short", "warm-b"],
        "chunk_size": 4,
        "top_n_chunks": 2,
    }
    rank_scores = torch.tensor(
        [[1, 1], [0, 0], [9, 0], [6, 6], [2, 2], [-1, -1]]
        + [[1, 1], [4, 4], [2, 2], [9, 2], [-1, -1]],
        dtype=torch.float32,
    )
    rank_scores = torch.cat((rank_scores, torch.full((11, 6), -100.0)), dim=1)
    plans = selector.prepare_tp(context, 3, 0.5, rank_scores, {0: 100, 2: 200})
    assert set(plans) == {0, 2}
    if mode == "on":
        assert context["aissd_candidate_count"].tolist() == [3, 2, 3]
        assert context["aissd_candidate_token_start"].tolist() == [
            [0, 12, 20],
            [0, 4, 0],
            [0, 12, 16],
        ]
        extents = context["aissd_candidate_extent_lba"]
        assert torch.equal(extents[0], descriptors[0, [0, 3, 5]])
        assert torch.equal(extents[1, :2], descriptors[1, :2])
        assert torch.equal(extents[2], descriptors[2, [0, 3, 4]])
        selected_ids = [[1, 2], [40, 41], [0, 1]]
    else:
        assert context["aissd_candidate_count"] is counts
        assert context["aissd_candidate_extent_lba"] is descriptors
        selected_ids = [[23, 24], [40, 41], [60, 63]]
    assert counts.tolist() == [6, 2, 5]
    assert starts[0].tolist() == [0, 4, 8, 12, 16, 20]

    context["aissd_rpc_selected_chunk_lens"] = torch.tensor([2, 2, 2])
    context["aissd_rpc_selected_chunk_ids"] = torch.tensor(selected_ids)
    for row, plan in plans.items():
        selector.finish(context, plan, row=row)
    a, b = [json.loads(line) for line in trace.read_text().splitlines()]
    assert a["req_id"] == "warm-a" and b["req_id"] == "warm-b"
    assert a["coarse_logical_chunks"] == [0, 3, 5]
    assert b["coarse_logical_chunks"] == [0, 3, 4]
    assert b["ssd_selected_logical_chunks"] == [0, 3]
    assert b["step"] == 7 and b["submitted_bucket"] == 8
    if mode == "shadow":
        assert a["submitted_count"] == 6
        assert a["recall_by_budget"]["3"]["recall"] == 0.5
        assert b["recall_by_budget"]["3"]["recall"] == 1.0
    else:
        assert a["submitted_count"] == 3 and b["submitted_count"] == 3
        assert a["ssd_selected_logical_chunks"] == [3, 5]
