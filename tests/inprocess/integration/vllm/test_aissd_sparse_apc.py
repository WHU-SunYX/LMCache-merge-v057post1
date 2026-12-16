# SPDX-License-Identifier: Apache-2.0
"""Exercise GPU prefix-cache hits through the SSD sparse decode load API."""

# Standard
from dataclasses import replace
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
    SparseKVSpec,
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
