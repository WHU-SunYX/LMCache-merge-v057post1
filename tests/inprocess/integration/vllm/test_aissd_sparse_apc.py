# SPDX-License-Identifier: Apache-2.0
"""Check SSD sparse attention positions, GPU prefixes and decode page tables."""

# Standard
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

pytest.importorskip("vllm")

# First Party
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorMetadata,
    LMCacheConnectorV1Impl,
    LoadSpec,
    ReqMeta,
    RequestTracker,
    SparseKVSpec,
)


def _cached_step(position: int, new_pages: list[int]) -> SimpleNamespace:
    """Schedule the query at position, with any newly allocated KV pages."""
    return SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["warm"],
            num_computed_tokens=[position],
            new_block_ids=[(new_pages,) if new_pages else None],
            resumed_req_ids=set(),
        ),
        num_scheduled_tokens={"warm": 1},
        scheduled_spec_decode_tokens={},
        finished_req_ids=set(),
    )


class _CPUConnector(LMCacheConnectorV1Impl):
    """Prepare connector metadata using CPU tensors and a recording store."""

    def __init__(
        self, metadata: LMCacheConnectorMetadata, engine: MagicMock, spec: SparseKVSpec
    ) -> None:
        self._parent = MagicMock(**{"_get_connector_metadata.return_value": metadata})
        self._manager = MagicMock(lmcache_engine=engine)
        self._stats_monitor = MagicMock()
        self.kv_caches = {"layer0": torch.zeros(1)}
        self.device = "cpu"
        self.use_layerwise = False
        self.enable_blending = False
        self.async_loading = False
        self.sparse_kv_spec = spec
        self._resident_budget = 0
        self._block_size = 2
        self._lmcache_chunk_size = 4
        self._sparse_max_slots = 16
        self._sparse_max_selected_blocks = 10
        self._sparse_step_generation = 0


@pytest.mark.parametrize(("gpu_hit", "excluded"), [(0, 0), (4, 4), (6, 4)])
def test_ssd_sparse_decode_preserves_gpu_prefix(
    monkeypatch: pytest.MonkeyPatch, gpu_hit: int, excluded: int
) -> None:
    """An SSD candidate mask must leave every excluded GPU page in attention."""
    monkeypatch.setenv("AISSD_SPARSE_KV_PREFILL_POLICY", "full_load")
    monkeypatch.setenv("AISSD_SPARSE_KV_LAYER_REUSE", "0")

    engine = MagicMock()
    engine.retrieve.side_effect = lambda tokens, mask, **kwargs: mask.clone()
    engine.build_sparse_kv_candidate_manifest.return_value = {"chunks": []}
    spec = SparseKVSpec(
        enabled=True,
        enable_sparse_attention=True,
        sparse_kv_backend="ssd-npu",
        top_n_chunks=1,
    )
    block_ids = [17, 9, 25, 38, 41, 4, 12, 27]
    request = ReqMeta(
        req_id="warm",
        token_ids=list(range(12)),
        slot_mapping=torch.tensor(
            [block_id * 2 + offset for block_id in block_ids[:6] for offset in range(2)]
        ),
        load_spec=LoadSpec(
            vllm_cached_tokens=gpu_hit, lmcache_cached_tokens=12, can_load=True
        ),
        sparse_kv_spec=spec,
        sparse_block_ids=block_ids[:7],
        sparse_lmcache_cached_tokens=12,
        sparse_context_token_count=13,
        sparse_is_decode_phase=True,
    )
    metadata = LMCacheConnectorMetadata(requests=[request])
    connector = _CPUConnector(metadata, engine, spec)
    forward_context = MagicMock(attn_metadata=None)

    connector.start_load_kv(forward_context)
    expected_mask = [False] * excluded + [True] * (12 - excluded)
    assert engine.retrieve.call_args.args[1].tolist() == expected_mask
    assert (
        engine.build_sparse_kv_candidate_manifest.call_args.kwargs["mask"].tolist()
        == expected_mask
    )

    cached_blocks = block_ids[: excluded // 2]
    context = connector.get_sparse_kv_step_context()
    assert context is not None
    n_local = context["local_block_lens"][0].item()
    assert context["local_block_table"][0, :n_local].tolist() == cached_blocks + [12]
    assert context["local_token_lens"][0].item() == excluded + 2
    assert context["fa_max_seq_len"] == excluded + 6
    assert context["host_sparse_decode_ready"]

    metadata.requests[:] = [
        replace(
            request,
            load_spec=None,
            sparse_block_ids=block_ids,
            sparse_context_token_count=14,
        )
    ]
    connector.start_load_kv(forward_context)
    assert connector.get_sparse_kv_step_context() is context
    n_local = context["local_block_lens"][0].item()
    local_blocks = context["local_block_table"][0, :n_local].tolist()
    assert local_blocks == cached_blocks + [12, 27]
    assert context["local_token_lens"][0].item() == excluded + 3
    assert context["fa_max_seq_len"] == excluded + 7
    assert engine.retrieve.call_count == 1

    metadata.requests[:] = [
        replace(
            request,
            req_id="next",
            load_spec=LoadSpec(
                vllm_cached_tokens=0, lmcache_cached_tokens=12, can_load=True
            ),
        )
    ]
    connector.start_load_kv(forward_context)
    assert context["req_ids"] == ["next"]
    assert context["local_block_lens"][0].item() == 1
    assert context["local_block_table"][0, 0].item() == 12
    assert context["local_token_lens"][0].item() == 2


class _StepConnector(_CPUConnector):
    """Drive the scheduler and worker APIs with the same CPU fixture."""

    def __init__(
        self,
        metadata: LMCacheConnectorMetadata,
        engine: MagicMock,
        spec: SparseKVSpec,
        tracker: RequestTracker,
        request: SimpleNamespace,
    ) -> None:
        super().__init__(metadata, engine, spec)
        self.kv_role = "kv_both"
        self.config = SimpleNamespace(save_decode_cache=False)
        self.force_skip_save = False
        self.load_specs = {}
        self._vllm_config = SimpleNamespace(speculative_config=None)
        self._discard_partial_chunks = True
        self._request_trackers = {}
        self._unfinished_requests = {}
        self.add_row(tracker, request)

    def add_row(self, tracker: RequestTracker, request: SimpleNamespace) -> None:
        """Register the scheduler's request and its associated LMCache tracker."""
        self._request_trackers[tracker.req_id] = tracker
        self._unfinished_requests[tracker.req_id] = request


@pytest.mark.parametrize("lag", [0, 1], ids=["sync", "async"])
@pytest.mark.parametrize("gpu_hit", [0, 6])
def test_ssd_sparse_scheduled_decode_across_page(
    monkeypatch: pytest.MonkeyPatch, lag: int, gpu_hit: int
) -> None:
    """Include the query exactly once with or without the sampled ID on CPU.

    Args:
        monkeypatch: Isolate the SSD full-load policy from the shell.
        lag: Number of sampled tokens still pending on the CPU.
        gpu_hit: Tokens served from the GPU prefix cache.
    """
    monkeypatch.setenv("AISSD_SPARSE_KV_PREFILL_POLICY", "full_load")
    monkeypatch.setenv("AISSD_SPARSE_KV_LAYER_REUSE", "0")
    engine = MagicMock()
    engine.retrieve.side_effect = lambda tokens, mask, **kwargs: mask.clone()
    engine.build_sparse_kv_candidate_manifest.return_value = {"chunks": []}
    spec = SparseKVSpec(
        enabled=True,
        enable_sparse_attention=True,
        sparse_kv_backend="ssd-npu",
        top_n_chunks=1,
    )
    pages = [17, 9, 25, 38, 41, 4, 12]
    tracker = RequestTracker(
        req_id="warm",
        prompt_len=14,
        token_ids=list(range(14)),
        allocated_block_ids=pages.copy(),
        num_saved_tokens=12,
        num_lmcache_cached_tokens=12,
    )
    initial = ReqMeta.from_request_tracker(
        tracker, 2, 4, load_spec=LoadSpec(gpu_hit, 12, can_load=True)
    )
    assert initial is not None
    initial.sparse_kv_spec = spec
    metadata = LMCacheConnectorMetadata(requests=[initial])
    request = SimpleNamespace(num_computed_tokens=14, all_token_ids=[])
    connector = _StepConnector(metadata, engine, spec, tracker, request)
    forward = MagicMock(attn_metadata=None)
    connector.start_load_kv(forward)

    # Page 27 starts at position 14 and page 35 starts at 16.
    prefix = pages[:2] if gpu_hit else []
    for pos, new_pages, tail in (
        (14, [27], [12, 27]),
        (15, [], [12, 27]),
        (16, [35], [12, 27, 35]),
    ):
        request.num_computed_tokens = pos
        request.all_token_ids = list(range(pos + 1 - lag))
        step = connector.build_connector_meta(_cached_step(pos, new_pages))
        assert isinstance(step, LMCacheConnectorMetadata)
        (row,) = step.requests
        assert row.sparse_is_decode_phase
        assert row.sparse_context_token_count == pos
        assert row.sparse_decode_step == pos - tracker.prompt_len
        assert tracker.token_ids == request.all_token_ids
        assert row.save_spec is not None and not row.save_spec.can_save
        metadata.requests[:] = [row]
        connector.start_load_kv(forward)
        ctx = connector.get_sparse_kv_step_context()
        assert ctx is not None and ctx["host_sparse_decode_ready"]
        local = 2 * len(prefix) + pos + 1 - 12
        assert ctx["local_token_lens"][0].item() == local
        assert ctx["fa_max_seq_len"] == 4 + local
        size = ctx["local_block_lens"][0].item()
        assert ctx["local_block_table"][0, :size].tolist() == prefix + tail
    assert engine.retrieve.call_count == 1


def test_ssd_sparse_single_token_suffix_is_prefill() -> None:
    """The final prompt position is distinct from the first decode position."""
    tracker = RequestTracker(
        req_id="warm",
        prompt_len=14,
        token_ids=list(range(13)),
        allocated_block_ids=list(range(7)),
        num_saved_tokens=12,
        num_lmcache_cached_tokens=12,
    )
    request = SimpleNamespace(num_computed_tokens=13, all_token_ids=list(range(14)))
    spec = SparseKVSpec(
        enabled=True,
        enable_sparse_attention=True,
        sparse_kv_backend="ssd-npu",
        top_n_chunks=1,
    )
    connector = _StepConnector(
        LMCacheConnectorMetadata(), MagicMock(), spec, tracker, request
    )
    step = connector.build_connector_meta(_cached_step(13, []))
    assert isinstance(step, LMCacheConnectorMetadata)
    (row,) = step.requests
    assert not row.sparse_is_decode_phase
    assert row.sparse_context_token_count == 14
    assert row.sparse_decode_step == -1


def test_ssd_sparse_cached_rows_keep_request_positions() -> None:
    """Reordering requests must preserve their different decode positions."""
    spec = SparseKVSpec(
        enabled=True,
        enable_sparse_attention=True,
        sparse_kv_backend="ssd-cpu",
        top_n_chunks=1,
    )
    first = RequestTracker(
        req_id="warm",
        prompt_len=8,
        token_ids=list(range(8)),
        allocated_block_ids=[1, 2, 3, 4],
        num_saved_tokens=8,
        num_lmcache_cached_tokens=8,
    )
    second = RequestTracker(
        req_id="other",
        prompt_len=12,
        token_ids=list(range(13)),
        allocated_block_ids=list(range(10, 17)),
        num_saved_tokens=12,
        num_lmcache_cached_tokens=12,
    )
    connector = _StepConnector(
        LMCacheConnectorMetadata(),
        MagicMock(),
        spec,
        first,
        SimpleNamespace(all_token_ids=list(range(8))),
    )
    connector.add_row(second, SimpleNamespace(all_token_ids=list(range(14))))
    batch = _cached_step(8, [5])
    batch.scheduled_cached_reqs.req_ids.insert(0, "other")
    batch.scheduled_cached_reqs.num_computed_tokens.insert(0, 14)
    batch.scheduled_cached_reqs.new_block_ids.insert(0, ([17],))
    batch.num_scheduled_tokens["other"] = 1
    step = connector.build_connector_meta(batch)
    assert isinstance(step, LMCacheConnectorMetadata)
    assert [
        (row.req_id, row.sparse_context_token_count, row.sparse_decode_step)
        for row in step.requests
    ] == [("other", 14, 2), ("warm", 8, 0)]
    assert all(row.sparse_is_decode_phase for row in step.requests)
