# SPDX-License-Identifier: Apache-2.0
"""Exercise two rank-local history plans with an in-memory GDS reader."""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
import ctypes

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm.aissd_prefill_prefetch import (
    PrefetchingPrefillLayerStager,
)


class _CudaLikeTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


class _Event:
    def record(self, stream) -> None:
        pass

    def synchronize(self) -> None:
        pass


class _MemoryGDS:
    def __init__(self) -> None:
        self.reads = []

    def _load_gds(self, path, offset, address, size, device_offset) -> int:
        self.reads.append((path, (offset - 4096) // size))
        value = (1 if path == "a" else 11) + (offset - 4096) // size
        data = torch.full((size // 2,), value, dtype=torch.bfloat16)
        ctypes.memmove(address, data.data_ptr(), size)
        return size


def test_tp_staged_prefill_prefetch_preserves_batch_order_and_recomputed_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = SimpleNamespace(device=torch.device("cpu"), synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    stager = PrefetchingPrefillLayerStager(
        max_tokens=8, num_layers=2, chunk_size=4, block_size=2,
        heads=1, head_dim=2,
    )
    backend = _MemoryGDS()
    common = {
        "token_start": 0, "token_end": 4, "num_tokens": 4,
        "shape": [2, 2, 4, 2], "dtype": "torch.bfloat16", "fmt": "KV_2LTD",
        "file_offset": 4096, "nbytes": 64,
    }
    a = stager.plan_archive([{**common, "path": "a"}], prefix_tokens=4)
    b = stager.plan_archive([{**common, "path": "b"}], prefix_tokens=4)
    try:
        stager.begin_prefetch_step(
            backend, a, "cpu", req_id="a", computed=6, additional_archives=(b,)
        )
        for layer in range(2):
            cache = torch.zeros(8, 1, 2, 4, dtype=torch.bfloat16)
            cache[1].fill_(50)
            cache[4, 0, 1].fill_(70)
            cache = cache.as_subclass(_CudaLikeTensor)
            k, v = stager.stage(backend, a, layer, cache, [1], local_tokens=2)
            assert k[:, 0, 0].tolist() == [1 + layer] * 4 + [50, 50]
            assert v[:, 0, 0].tolist() == [3 + layer] * 4 + [50, 50]
            stager.finish_layer(layer)

            k, v = stager.stage(
                backend, b, layer, cache, [3, 4], local_tokens=4,
                restore_tokens=3,
            )
            assert k[:, 0, 0].tolist() == [11 + layer] * 3 + [70]
            assert v[:, 0, 0].tolist() == [13 + layer] * 3 + [70]
            assert cache[4, 0, 1].tolist() == [70] * 4
            stager.finish_layer(layer)

        stats = stager.finish_prefetch_step()
        assert stats["submitted_layers"] == stats["staged_layers"] == 4
        assert stats["buffers"] == 2
        assert stats["workspace_bytes"] == 2 * stager.workspace_bytes
        assert backend.reads == [
            ("a", 0), ("a", 2), ("b", 0), ("b", 2),
            ("a", 1), ("a", 3), ("b", 1), ("b", 3),
        ]
    finally:
        stager.close()
