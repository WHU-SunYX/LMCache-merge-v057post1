# SPDX-License-Identifier: Apache-2.0
"""Check per-request synchronous pin cleanup through the public vLLM load API."""

# Standard
from typing import Literal
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

pytest.importorskip("vllm")

# First Party
from lmcache.inprocess.integration.vllm import vllm_v1_adapter
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorMetadata,
    LMCacheConnectorV1Impl,
    LoadSpec,
    ReqMeta,
    SparseKVSpec,
)
from lmcache.inprocess.observability import LMCStatsMonitor
from lmcache.inprocess.v1.cache_engine import LMCacheEngine
from lmcache.integration.vllm.aissd_resident import ResidentWorkerMetadata
from lmcache.integration.vllm.indexcache_policy import IndexCachePolicy

# Local
from .test_retrieve_pin_ownership import (  # noqa: F401 -- register shared fixtures
    _CacheCase,
    cache_case,
)

pytestmark = pytest.mark.no_shared_allocator


class _CPUConnector(LMCacheConnectorV1Impl):
    """Initialize only load-path state without starting services or a GPU worker."""

    def __init__(
        self,
        requests: list[ReqMeta],
        engine: LMCacheEngine | MagicMock,
        loading: Literal["sync", "async", "layerwise"],
    ) -> None:
        """Inject recording dependencies while inheriting the real public load API.

        Args:
            requests: Scheduled requests in their load order.
            engine: Real CPU engine or recording mock returning CPU token masks.
            loading: Sync/non-layerwise, async/non-layerwise, or sync/layerwise mode.
        """
        metadata = LMCacheConnectorMetadata(requests=requests)
        self._parent = MagicMock(**{"_get_connector_metadata.return_value": metadata})
        self._manager = MagicMock(lmcache_engine=engine)
        self._stats_monitor = MagicMock(spec=LMCStatsMonitor)
        self._lmcache_chunk_size = 4
        self.device = "cpu"
        self.kv_caches = {"layer0": torch.zeros(1)}
        self.async_loading = loading == "async"
        self.use_layerwise = loading == "layerwise"
        self.enable_blending = False
        self._resident_budget = 0


class _TPBatchConnector(_CPUConnector):
    """Exercise step preparation with CPU tensors and recorded storage calls."""

    def __init__(
        self,
        requests: list[ReqMeta],
        engine: MagicMock,
        spec: SparseKVSpec,
        layer_policy: IndexCachePolicy | None,
        rank: int,
    ) -> None:
        super().__init__(requests, engine, "sync")
        self.sparse_kv_spec = spec
        self._aissd_tp_size = 2
        self._aissd_tp_rank = rank
        self._aissd_tp_layer_policy = layer_policy
        self._block_size = 2
        self._sparse_max_reqs = 4
        self._sparse_max_slots = 16
        self._sparse_max_selected_blocks = 10
        self._sparse_step_generation = 0
        self._sparse_current_step_context = None


@pytest.mark.parametrize("reuse_layers", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_tp_batch_rebuilds_rows_after_requests_leave(
    monkeypatch: pytest.MonkeyPatch, reuse_layers: bool, rank: int
) -> None:
    """Prepare the candidate layers for each live sparse row in a mixed batch."""
    monkeypatch.setenv("AISSD_SPARSE_KV_LAYER_REUSE", str(int(reuse_layers)))
    full_layers = (0, 2) if reuse_layers else (0,)
    layer_policy = (
        IndexCachePolicy.from_full_layers(num_layers=4, full_layers=full_layers)
        if reuse_layers
        else None
    )
    selected_layer_count = len(full_layers) if rank == 0 else 0
    group = MagicMock(world_size=2)
    monkeypatch.setattr(vllm_v1_adapter, "get_tp_group", lambda: group)

    def gather_status(peers: list, local: tuple, **kwargs) -> None:
        peers[:] = [local, local]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_status)
    engine = MagicMock(spec=LMCacheEngine)
    engine.is_healthy.return_value = True
    engine.build_sparse_kv_candidate_manifest.return_value = {"chunks": []}
    spec = SparseKVSpec(
        enabled=True,
        enable_sparse_attention=True,
        sparse_kv_backend="ssd-npu",
        top_n_chunks=2,
    )
    requests = [
        ReqMeta(
            req_id=req_id,
            token_ids=list(range(prefix)),
            slot_mapping=torch.arange(offset, offset + prefix),
            sparse_kv_spec=spec,
            sparse_block_ids=list(range(offset // 2, (offset + prefix) // 2 + 1)),
            sparse_lmcache_cached_tokens=prefix,
            sparse_context_token_count=prefix + step,
            sparse_is_decode_phase=True,
            sparse_decode_step=step,
        )
        for req_id, prefix, offset, step in (("A", 4, 8, 0), ("B", 8, 24, 1))
    ]
    connector = _TPBatchConnector(requests, engine, spec, layer_policy, rank)

    def step(ids: list[str], starts: list[int], prefill: list[bool]) -> dict:
        connector.start_load_kv(
            MagicMock(attn_metadata=None),
            request_ids=ids,
            request_query_start_loc=starts,
            request_is_prefilling=prefill,
            num_tokens=starts[-1],
        )
        return connector.get_sparse_kv_step_context()

    mixed = step(["B", "cold", "A"], [0, 1, 4, 5], [False, True, False])
    assert mixed["req_ids"] == ["B", "A"]
    assert mixed["aissd_tp_batch_rows"] == (0, 2)
    assert mixed["aissd_tp_query_rows"] == (0, 4)
    assert mixed["aissd_tp_decode_steps"] == (1, 0)
    assert mixed["local_token_lens"][:2].tolist() == [2, 1]
    assert mixed["aissd_selector_layer_reuse"] == reuse_layers
    if reuse_layers:
        assert mixed["aissd_indexcache_source_layers"] == (0, 0, 2, 2)
        if rank == 0:
            assert mixed["aissd_candidate_layer_ids"].tolist() == [0, 2]
    assert engine.build_sparse_kv_candidate_manifest.call_count == (
        2 * selected_layer_count
    )

    anchors = {("B", 0): object(), ("A", 0): object()}
    mixed["aissd_tp_token_anchors"] = dict(anchors)
    both = step(["B", "A"], [0, 1, 2], [False, False])
    assert both["aissd_tp_token_anchors"] == anchors
    assert engine.build_sparse_kv_candidate_manifest.call_count == (
        2 * selected_layer_count
    )

    remaining = step(["A"], [0, 1], [False])
    assert remaining["req_ids"] == ["A"]
    assert remaining["aissd_tp_token_anchors"] == {("A", 0): anchors["A", 0]}
    assert remaining["aissd_tp_prefix_tokens"] == (4,)
    assert remaining["slot_mapping_table"][0, :4].tolist() == [8, 9, 10, 11]
    assert remaining["local_token_lens"].tolist() == [1, 0, 0, 0]
    assert engine.build_sparse_kv_candidate_manifest.call_count == (
        3 * selected_layer_count
    )
    drained = step(["cold"], [0, 3], [True])
    assert drained["host_active_reqs"] == 0
    assert not drained["aissd_tp_token_anchors"]
    assert drained["aissd_tp_query_rows"] == ()


def test_tp_resident_ack_requires_all_distinct_ranks() -> None:
    ready = {"complete": 8, "mismatch": 8, "missing": 8}
    first = ResidentWorkerMetadata(ready, frozenset({0}), 4)
    second = ResidentWorkerMetadata(ready, frozenset({1}), 4)
    third = ResidentWorkerMetadata(
        {"complete": 8, "mismatch": 4, "missing": 8}, frozenset({2}), 4
    )
    last = ResidentWorkerMetadata({"complete": 8, "mismatch": 8}, frozenset({3}), 4)
    partial = first.aggregate(second).aggregate(third)
    assert partial.aissd_resident_ready_prefixes == {}
    assert partial.aggregate(first).aissd_resident_ready_prefixes == {}
    assert partial.aggregate(last).aissd_resident_ready_prefixes == {"complete": 8}
    assert ResidentWorkerMetadata(ready).aissd_resident_ready_prefixes == ready


@torch.inference_mode()
@pytest.mark.parametrize("staged", [False, True])
def test_tp_resident_refill_follows_sparse_rows(
    monkeypatch: pytest.MonkeyPatch, staged: bool,
) -> None:
    from vllm.v1.attention.backends.aissd_tp import build_tp_attention_metadata
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    from lmcache.integration.vllm import aissd_resident
    from lmcache.integration.vllm.aissd_prefill_stage import PrefillLayerStager

    class _MemoryPrefillStager(PrefillLayerStager):
        def stage(self, backend, archive, layer, cache, local_block_ids, **kwargs):
            assert archive[0].path == "warm-kv"
            assert local_block_ids == [11, 12]
            assert kwargs == {"local_tokens": 3, "restore_tokens": 0}
            self._buffer = torch.full(
                (2, self.capacity, 1, 2), 31, dtype=torch.bfloat16
            )
            return self._buffer.unbind(0)

    class _MemoryResidentConnector(_TPBatchConnector):
        def _resident_read_layer(
            self, backend, manifest, layer, kv_cache, block_ids, **kwargs
        ) -> int:
            if staged:
                assert kwargs["page_indices"].tolist() == block_ids
            kv_cache[block_ids] = manifest["value"] + layer
            return len(block_ids) * kv_cache.element_size()

    group = MagicMock(world_size=4)
    monkeypatch.setattr(vllm_v1_adapter, "get_tp_group", lambda: group)
    monkeypatch.setattr(aissd_resident, "get_tp_group", lambda: group)

    def gather_status(peers: list, local: tuple, **kwargs) -> None:
        peers[:] = [local] * 4

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_status)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    spec = SparseKVSpec(
        enabled=True,
        enable_sparse_attention=True,
        sparse_kv_backend="ssd-npu",
        top_n_chunks=1,
    )
    requests = [
        ReqMeta(
            req_id=req_id,
            token_ids=list(range(8)),
            slot_mapping=torch.zeros(8, dtype=torch.long),
            sparse_kv_spec=spec,
            sparse_block_ids=[0, 0, 0, 0, tail],
            sparse_lmcache_cached_tokens=8,
            sparse_context_token_count=8,
            sparse_is_decode_phase=True,
            sparse_decode_step=0,
        )
        for req_id, tail in (("A", 9), ("B", 10))
    ]
    engine = MagicMock(spec=LMCacheEngine)
    engine.is_healthy.return_value = True
    connector = _MemoryResidentConnector(requests, engine, spec, None, rank=3)
    connector._aissd_tp_size = 4
    connector._resident_budget = 8
    connector._resident_prefill_prefetch = False
    connector._resident_worker = {}
    connector.num_layers = 2
    connector._resident_archives = {
        req: {
            "prefix_tokens": 8,
            "backend": None,
            "raw": {0: {"value": value}, 1: {"value": value + 1}},
        }
        for req, value in (("A", 10), ("B", 20))
    }
    metadata = connector._parent._get_connector_metadata()
    metadata.aissd_resident_states = {
        req: {
            "epoch": 1,
            "prefix_tokens": 8,
            "hot_block_ids": pages,
            "bootstrap": False,
        }
        for req, pages in (("A", [5, 6]), ("B", [7, 8]))
    }
    if staged:
        connector._resident_staged_prefill = True
        connector._resident_page_access = "batched"
        connector._sparse_num_kv_heads = 1
        connector._sparse_head_size = 2
        connector._resident_prefill_stager = _MemoryPrefillStager(
            max_tokens=16, num_layers=2, chunk_size=4, block_size=2,
            heads=1, head_dim=2,
        )
        metadata.requests.append(
            ReqMeta(
                req_id="prefill",
                token_ids=list(range(7)),
                slot_mapping=torch.zeros(7, dtype=torch.long),
                load_spec=LoadSpec(
                    vllm_cached_tokens=0, lmcache_cached_tokens=4, can_load=True
                ),
            )
        )
        metadata.aissd_resident_states["prefill"] = {
            "prefill": True, "prefix_tokens": 4, "external_tail_tokens": 0,
            "computed_before": 4, "total_tokens": 7, "owned_blocks": 2,
            "logical_block_ids": [0, 0, 11, 12],
        }
        layout = {
            "path": "warm-kv", "token_start": 0, "token_end": 4, "num_tokens": 4,
            "shape": [2, 2, 4, 2], "dtype": "torch.bfloat16", "fmt": "KV_2LTD",
            "file_offset": 4096, "nbytes": 64,
        }
        backend = MagicMock()
        backend.get_sparse_kv_candidate_manifest.return_value = [layout]
        engine.storage_manager = MagicMock(storage_backends={"gds": backend})
        engine.token_database = MagicMock(
            **{"process_tokens.return_value": [(0, 4, "key")]}
        )

    def load(ids: list[str], starts: list[int], prefill: list[bool]) -> dict:
        connector.start_load_kv(
            MagicMock(attn_metadata=None),
            request_ids=ids,
            request_query_start_loc=starts,
            request_is_prefilling=prefill,
            num_tokens=starts[-1],
        )
        return connector.get_sparse_kv_step_context()

    context = load(["B", "prefill", "A"], [0, 1, 4, 5], [False, True, False])
    assert context["req_ids"] == ["B", "A"]
    assert context["aissd_tp_batch_rows"] == (0, 2)
    assert not context["dense_fallback_safe"]
    cache = torch.zeros((16, 1, 2, 4) if staged else (16,), dtype=torch.bfloat16)
    context["aissd_resident_loader"](context, 0, cache, [[4], [0]])
    assert context["fa_block_table"][:2, :3].tolist() == [[7, 8, 10], [5, 6, 9]]
    assert cache[[5, 6, 7, 8]].reshape(4, -1)[:, 0].tolist() == [10, 10, 21, 21]
    assert context["sparse_selected_loaded_chunks"] == 2

    if staged:
        engine.retrieve.assert_not_called()
        original = FlashAttentionMetadata(
            num_actual_tokens=5, max_query_len=3, max_seq_len=9,
            query_start_loc=torch.tensor([0, 1, 4, 5], dtype=torch.int32),
            seq_lens=torch.tensor([9, 7, 9], dtype=torch.int32),
            block_table=torch.tensor(
                [[0, 0, 0, 0], [0, 0, 11, 12], [0, 0, 0, 0]], dtype=torch.int32
            ),
            slot_mapping=torch.arange(5),
        )
        composed = build_tp_attention_metadata(original, context)
        q = torch.zeros(5, 1, 2, dtype=torch.bfloat16)
        out = torch.empty_like(q)
        row_lengths = []

        def attention(layer, query, key, value, row_cache, meta, *, output):
            row_lengths.extend(meta.seq_lens.tolist())
            assert meta.query_start_loc.tolist() == [0, len(query)]
            first_page = int(meta.block_table[0, 0])
            source = row_cache[0] if isinstance(row_cache, tuple) else row_cache
            return output.fill_(source[first_page, 0, 0, 0].item())

        result = connector._resident_prefill_forward(
            attention, "model.layers.0.self_attn.attn", None, q, q, q, cache,
            composed, out,
        )
        assert row_lengths == [5, 7, 5]
        assert result[:, 0, 0].tolist() == [21, 31, 31, 31, 10]
        assert original.block_table[1].tolist() == [0, 0, 11, 12]
        metadata.aissd_resident_states.pop("prefill")
        metadata.requests.pop()

    metadata.aissd_resident_states.pop("B")
    metadata.aissd_resident_reset_ids = {"B"}
    context = load(["A"], [0, 1], [False])
    context["aissd_resident_loader"](context, 0, cache, [[0]])
    assert context["fa_block_table"][0, :3].tolist() == [5, 6, 9]
    assert context["selected_ready_flags"].tolist() == [1, 0, 0, 0]
    assert context["sparse_selected_loaded_chunks"] == 0


@pytest.mark.parametrize("loading", ["sync", "async", "layerwise"])
def test_start_load_releases_sync_lookup_before_next_request(
    loading: Literal["sync", "async", "layerwise"],
) -> None:
    """A's sync pins must be released before B can need CPU staging allocation.

    Holding A's CPU hit until wait_for_save can prevent eviction while B's disk
    load allocates in the same start_load_kv call. Assert ordering, not merely
    eventual cleanup. Async and layerwise ownership must remain unchanged.

    Args:
        loading: Loading mode selecting the existing adapter dispatch branch.
    """
    requests = [
        ReqMeta(
            req_id=req_id,
            token_ids=list(range(4)),
            slot_mapping=torch.arange(4, dtype=torch.long),
            load_spec=LoadSpec(
                vllm_cached_tokens=0, lmcache_cached_tokens=4, can_load=True
            ),
        )
        for req_id in ("A", "B")
    ]
    engine = MagicMock(spec=LMCacheEngine)
    engine.retrieve.return_value = torch.ones(4, dtype=torch.bool)
    engine.retrieve_layer.side_effect = [iter([None, None]), iter([None, None])]
    connector = _CPUConnector(requests, engine, loading)
    context = MagicMock(attn_metadata=object())

    connector.start_load_kv(context)

    if loading == "layerwise":
        assert engine.retrieve_layer.call_count == 2
        engine.retrieve.assert_not_called()
        engine.lookup_unpin.assert_not_called()
    else:
        # Extract only method/req_id so Tensor argument equality does not obscure
        # the cross-request ordering that permits staging-space reclamation.
        events = [
            (name, args[0] if name == "lookup_unpin" else kwargs["req_id"])
            for name, args, kwargs in engine.method_calls
        ]
        if loading == "sync":
            assert events == [
                ("retrieve", "A"),
                ("lookup_unpin", "A"),
                ("retrieve", "B"),
                ("lookup_unpin", "B"),
            ]
        else:
            assert events == [("retrieve", "A"), ("retrieve", "B")]
        engine.retrieve_layer.assert_not_called()


@pytest.mark.parametrize("other_lookup_pins", [0, 1])
def test_next_load_observes_real_cache_eviction_eligibility(
    cache_case: _CacheCase,  # noqa: F811 -- pytest injects the imported fixture
    monkeypatch: pytest.MonkeyPatch,
    other_lookup_pins: int,
) -> None:
    """Before B loads, A is evictable unless another request still owns its pin.

    This checks the real MemoryObj.can_evict gate used by cache eviction without
    starting a disk worker or an allocator wait loop. The separate engine test
    verifies that retrieve itself cannot consume either request's lookup pin.

    Args:
        cache_case: Real engine, backend, token database and tiny CPU objects.
        monkeypatch: Observes B's entry before delegating to real engine retrieval.
        other_lookup_pins: Whether another in-flight request C shares A's chunk.
    """
    engine = cache_case.engine
    tokens = cache_case.tokens[:4]
    first_obj = cache_case.memory_objs[0]
    assert engine.lookup(tokens, lookup_id="A", pin=True) == 4
    if other_lookup_pins:
        assert engine.lookup(tokens, lookup_id="C", pin=True) == 4
    assert first_obj.metadata.pin_count == 1 + other_lookup_pins
    assert first_obj.get_ref_count() == 1
    assert not first_obj.can_evict
    requests = [
        ReqMeta(
            req_id="A",
            token_ids=tokens,
            slot_mapping=torch.arange(4, dtype=torch.long),
            load_spec=LoadSpec(0, 4, True),
        ),
        ReqMeta(
            req_id="B",
            token_ids=cache_case.tokens[:8],
            slot_mapping=torch.arange(8, dtype=torch.long),
            load_spec=LoadSpec(4, 8, True),
        ),
    ]
    connector = _CPUConnector(requests, engine, "sync")
    retrieve = engine.retrieve

    def retrieve_with_eviction_check(
        tokens: list[int], mask: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        """Observe ownership at B's entry, then execute the real retrieval.

        Args:
            tokens: Requested prefix tokens from the adapter.
            mask: Token mask supplied by the adapter.
            **kwargs: Connector options, including the request's req_id.

        Returns:
            The real engine's retrieved-token mask.
        """
        if kwargs["req_id"] == "B":
            assert first_obj.metadata.pin_count == other_lookup_pins
            assert first_obj.get_ref_count() == 1
            assert first_obj.can_evict == (other_lookup_pins == 0)
            assert "A" not in engine.lookup_pins
        return retrieve(tokens, mask, **kwargs)

    retrieve_spy = MagicMock(side_effect=retrieve_with_eviction_check)
    monkeypatch.setattr(engine, "retrieve", retrieve_spy)

    connector.start_load_kv(MagicMock(attn_metadata=object()))

    assert retrieve_spy.call_count == 2
    assert first_obj.metadata.pin_count == other_lookup_pins
    assert first_obj.get_ref_count() == 1
    if other_lookup_pins:
        assert engine.lookup_pins == {"C": {"LocalCPUBackend": cache_case.keys[:1]}}
        engine.lookup_unpin("C")
    assert not engine.lookup_pins
    assert first_obj.metadata.pin_count == 0
    assert first_obj.can_evict
