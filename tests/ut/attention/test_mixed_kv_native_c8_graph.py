# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.model_runner import BatchReqState

from vllm_ascend.ascend_config import MixedKVCacheConfig
from vllm_ascend.attention.mixed_kv import (
    NativeC8GraphParamProvider,
    _native_c8_graph_write,
)
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def _runner(*, native_int8_graph: bool = True, ready: bool = True):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.ascend_config = SimpleNamespace(
        mixed_kv_cache_config=MixedKVCacheConfig(
            enabled=True,
            graph_decode=True,
            native_int8_decode=True,
            native_int8_graph=native_int8_graph,
        )
    )
    runner.vllm_config = SimpleNamespace(attention_config=None)
    runner.pcp_manager = None
    runner._target_uses_flashmla = False
    runner._mixed_kv_pending_graph_reason = None
    runner._native_c8_graph_ready = ready
    runner._mixed_kv_layouts = SimpleNamespace(layout=lambda _rid: "native")
    runner._mixed_kv_native_c8_graph_supports = lambda _count: True
    runner._native_c8_graph_all_ranks_ok = lambda ok: ok
    return runner


def _batch_state(req_ids, formats, *, has_prefill=False):
    scheduled = np.ones(len(req_ids), dtype=np.int32)
    return BatchReqState(
        req_ids=list(req_ids),
        num_scheduled_tokens=scheduled,
        num_tokens=len(req_ids),
        num_draft_tokens_np=None,
        idx_mapping_np=np.arange(len(req_ids), dtype=np.intp),
        prefill_len_np=np.ones(len(req_ids), dtype=np.int32),
        num_computed_prefill_tokens_np=np.ones(len(req_ids), dtype=np.int32),
        is_prefilling_np=np.full(len(req_ids), has_prefill, dtype=bool),
        max_seq_len_np=None,
        has_prefill=has_prefill,
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=True,
    ), SimpleNamespace(kv_cache_request_formats=formats, kv_cache_packed_metadata=None)


def test_native_int8_graph_config_requires_graph_and_native_decode():
    with pytest.raises(ValueError, match="native_int8_graph requires"):
        MixedKVCacheConfig(native_int8_graph=True)
    with pytest.raises(ValueError, match="native_int8_graph requires"):
        MixedKVCacheConfig(graph_decode=True, native_int8_graph=True)
    with pytest.raises(ValueError, match="native_int8_graph requires"):
        MixedKVCacheConfig(native_int8_decode=True, native_int8_graph=True)
    cfg = MixedKVCacheConfig(
        enabled=True, graph_decode=True, native_int8_decode=True, native_int8_graph=True
    )
    assert cfg.native_int8_graph is True


def test_native_c8_graph_param_provider_normalizes_lengths_and_table():
    metadata = {
        "layer": SimpleNamespace(
            seq_lens_list=[11, 12],
            block_tables=torch.arange(8, dtype=torch.int32).reshape(4, 2),
        )
    }
    provider = NativeC8GraphParamProvider("layer", 4)
    params = provider.resolve(metadata)
    assert params["actual_seq_lengths_kv"] == [11, 12, 1, 1]
    assert params["block_table"].shape == (4, 2)
    assert params["block_table"][0].tolist() == [0, 1]

    metadata["layer"].seq_lens_list = [21, 22, 23]
    metadata["layer"].block_tables = torch.arange(6, dtype=torch.int32).reshape(3, 2)
    provider2 = NativeC8GraphParamProvider("layer", 2)
    params2 = provider2.resolve(metadata)
    assert params2["actual_seq_lengths_kv"] == [21, 22]
    assert params2["block_table"].shape == (2, 2)


def test_native_c8_graph_write_matches_reference_and_maps_padding_to_null_page():
    torch.manual_seed(7)
    tokens, heads, head_size, block = 4, 2, 8, 128
    width = heads * head_size
    pages = tuple(torch.zeros((3, block, width), dtype=torch.int8) for _ in range(2))
    key = torch.randn((tokens, heads, head_size), dtype=torch.bfloat16)
    value = torch.randn_like(key)
    slots = torch.tensor([130, -1, 5, 260], dtype=torch.int32)
    inv = torch.full((heads, head_size), 4.0, dtype=torch.bfloat16)
    offset = torch.zeros((heads, head_size), dtype=torch.bfloat16)
    scales = SimpleNamespace(k_inv=inv, k_offset=offset, v_inv=inv, v_offset=offset)

    _native_c8_graph_write(slots, key, value, pages, scales)

    def quantize(data):
        return torch.clamp(torch.round(data.float() * inv.float() + offset.float()), -128.0, 127.0).to(torch.int8)

    expected_k = torch.zeros((3 * block, width), dtype=torch.int8)
    expected_v = torch.zeros((3 * block, width), dtype=torch.int8)
    qk = quantize(key).reshape(tokens, width)
    qv = quantize(value).reshape(tokens, width)
    for row, slot in enumerate(slots.tolist()):
        dest = 0 if slot < 0 else slot
        expected_k[dest] = qk[row]
        expected_v[dest] = qv[row]
    assert torch.equal(pages[0].reshape(-1, width), expected_k)
    assert torch.equal(pages[1].reshape(-1, width), expected_v)
    assert torch.equal(pages[0].reshape(-1, width)[0], qk[1])


def test_fallback_reason_native_int8_graph_guards(monkeypatch):
    req_ids = ["a", "b"]
    formats = {rid: ("int8", False) for rid in req_ids}
    state, output = _batch_state(req_ids, formats)
    runner = _runner()
    assert runner._mixed_kv_graph_fallback_reason(output, state) is None

    runner_off = _runner(native_int8_graph=False)
    assert runner_off._mixed_kv_graph_fallback_reason(output, state) == "native_int8_graph_disabled"

    runner_not_ready = _runner(ready=False)
    assert runner_not_ready._mixed_kv_graph_fallback_reason(output, state) == "native_c8_graph_unavailable"

    runner_legacy = _runner()
    runner_legacy._mixed_kv_layouts = SimpleNamespace(layout=lambda rid: "legacy" if rid == "b" else "native")
    assert runner_legacy._mixed_kv_graph_fallback_reason(output, state) == "native_c8_graph_layout_mismatch"

    runner_mixed = _runner()
    mixed_formats = {"a": ("int8", False), "b": ("bf16", False)}
    mixed_state, mixed_output = _batch_state(req_ids, mixed_formats)
    assert runner_mixed._mixed_kv_graph_fallback_reason(mixed_output, mixed_state) == "mixed_formats"

    runner_peer = _runner()
    runner_peer._native_c8_graph_all_ranks_ok = lambda ok: False
    assert runner_peer._mixed_kv_graph_fallback_reason(output, state) == "native_c8_graph_peer_unavailable"


def test_native_c8_precheck_validates_exact_target_descriptor_not_larger_shape():
    from vllm.v1.worker.gpu.cudagraph_utils import CUDAGraphMode

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Desc:
        cg_mode: object
        uniform_token_count: int
        num_reqs: int
        num_tokens: int

    runner = _runner()
    del runner._mixed_kv_native_c8_graph_supports
    target = _Desc(CUDAGraphMode.FULL, 1, 4, 4)
    larger = _Desc(CUDAGraphMode.FULL, 1, 8, 8)
    manager = SimpleNamespace(
        resolve_target_descriptor=lambda _count: target,
        native_c8_graphs={larger: object()},
        _native_c8_graph_descriptor_valid=lambda desc: desc == larger,
    )
    runner.cudagraph_manager = manager
    # The larger shape is valid, but dispatch would execute the exact target
    # shape (4 requests), which is missing: precheck must fail locally.
    assert runner._mixed_kv_native_c8_graph_supports(2) is False
    req_ids = ["a", "b"]
    formats = {rid: ("int8", False) for rid in req_ids}
    state, output = _batch_state(req_ids, formats)
    assert runner._mixed_kv_graph_fallback_reason(output, state) == "native_c8_graph_unavailable"


def test_native_c8_resolve_target_descriptor_uses_uniform_decode_args():
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

    seen = {}

    class FakeManager:
        def _select_descriptor(self, *args, **kwargs):
            seen["args"] = args
            seen["kwargs"] = kwargs
            return "target"

    assert ModelAclGraphManager.resolve_target_descriptor(FakeManager(), 3) == "target"
    assert seen["args"] == (3, 3, 1, 0)
    assert seen["kwargs"] == {"max_query_len": 1, "num_ubatches": 1}


def test_native_c8_peer_coordination_failure_fails_stop(monkeypatch):
    import vllm.distributed.parallel_state as parallel_state

    class BrokenGroup:
        world_size = 2

        def all_reduce(self, _flag):
            raise RuntimeError("communication failure")

    runner = _runner()
    del runner._native_c8_graph_all_ranks_ok
    runner.device = torch.device("cpu")
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: BrokenGroup())
    with pytest.raises(RuntimeError, match="terminating rank for rebuild"):
        runner._native_c8_graph_all_ranks_ok(True)
    assert "communication failure" in runner._native_c8_sync_last["error"]


def test_native_c8_explicit_missing_graph_consensus_falls_back(monkeypatch):
    import vllm.distributed.parallel_state as parallel_state

    class FlagGroup:
        world_size = 2

        def all_reduce(self, flag):
            return flag.clone()

    runner = _runner()
    del runner._native_c8_graph_all_ranks_ok
    runner.device = torch.device("cpu")
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: FlagGroup())
    assert runner._native_c8_graph_all_ranks_ok(False) is False
    assert runner._native_c8_sync_last["value"] == 0.0
    assert "error" not in runner._native_c8_sync_last
    # One rank capable and one missing is still a known consensus fallback.
    assert runner._native_c8_graph_all_ranks_ok(True) is False
    assert runner._native_c8_sync_last["value"] == 1.0


def test_native_c8_tp_group_lookup_failure_does_not_return_local_ok(monkeypatch):
    import vllm.distributed.parallel_state as parallel_state

    runner = _runner()
    del runner._native_c8_graph_all_ranks_ok
    runner.device = torch.device("cpu")
    runner.vllm_config = SimpleNamespace(
        attention_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
    )
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: (_ for _ in ()).throw(RuntimeError("group unavailable")),
    )
    with pytest.raises(RuntimeError, match="TP group unavailable"):
        runner._native_c8_graph_all_ranks_ok(True)

    runner.vllm_config.parallel_config.tensor_parallel_size = 1
    assert runner._native_c8_graph_all_ranks_ok(True) is True


def test_native_c8_sync_timeout_triggers_fail_stop(monkeypatch):
    import threading
    import time

    import vllm.distributed.parallel_state as parallel_state

    class SlowGroup:
        world_size = 2

        def all_reduce(self, flag):
            time.sleep(0.25)
            return flag * 2.0

    runner = _runner()
    del runner._native_c8_graph_all_ranks_ok
    runner.device = torch.device("cpu")
    called = threading.Event()
    reasons = []

    def fail_stop(reason):
        reasons.append(reason)
        called.set()

    runner._native_c8_sync_fail_stop = fail_stop
    monkeypatch.setenv("VLLM_ASCEND_NATIVE_C8_SYNC_TIMEOUT_S", "0.05")
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SlowGroup())
    assert runner._native_c8_graph_all_ranks_ok(True) is True
    assert called.wait(1.0)
    assert reasons and "exceeded" in reasons[0]


def test_m7_native_c8_budget_decision_boundaries():
    from vllm_ascend.attention.mixed_kv import _native_c8_budget_decision

    assert _native_c8_budget_decision(100, 100, 0) is True
    assert _native_c8_budget_decision(101, 100, 0) is False
    assert _native_c8_budget_decision(100, 150, 50) is True
    assert _native_c8_budget_decision(100, 150, 51) is False
    assert _native_c8_budget_decision(0, 0, 0) is True


def test_m7_rank_signature_covers_order_format_descriptor_and_pages():
    runner = _runner()
    formats = {"r0": ("bf16", False), "r1": ("int8", False), "r2": ("bf16", False)}
    base = runner._mixed_kv_rank_signature(["r0", "r1", "r2"], formats)
    same = runner._mixed_kv_rank_signature(["r0", "r1", "r2"], dict(formats))
    assert base == same
    # Reordered requests or changed formats must change the fingerprint.
    reordered = runner._mixed_kv_rank_signature(["r2", "r1", "r0"], formats)
    assert reordered != base
    changed_format = runner._mixed_kv_rank_signature(
        ["r0", "r1", "r2"], {**formats, "r1": ("bf16", False)}
    )
    assert changed_format != base
    meta = {
        "layer": SimpleNamespace(
            slot_mapping=torch.tensor([11, 12, 13], dtype=torch.int32),
            block_tables=torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32),
            seq_lens_list=[101, 102, 103],
        )
    }
    with_pages = runner._mixed_kv_rank_signature(["r0", "r1", "r2"], formats, attn_metadata=meta)
    assert with_pages != base
    meta2 = {
        "layer": SimpleNamespace(
            slot_mapping=torch.tensor([11, 12, 14], dtype=torch.int32),
            block_tables=meta["layer"].block_tables,
            seq_lens_list=meta["layer"].seq_lens_list,
        )
    }
    moved = runner._mixed_kv_rank_signature(["r0", "r1", "r2"], formats, attn_metadata=meta2)
    assert moved != with_pages


def test_m7_rank_signature_all_gather_agreement_and_mismatch(monkeypatch):
    import vllm.distributed.parallel_state as parallel_state

    class GatherGroup:
        world_size = 2

        def __init__(self, mutate_peer=None):
            self.mutate_peer = mutate_peer

        def all_gather(self, vec, dim=0):
            peer = vec.clone()
            if self.mutate_peer is not None:
                self.mutate_peer(peer)
            return torch.cat([vec, peer], dim=0)

    runner = _runner()
    runner.device = torch.device("cpu")
    runner.vllm_config = SimpleNamespace(
        attention_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
    )
    del runner._native_c8_graph_all_ranks_ok
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: GatherGroup())
    assert runner._native_c8_graph_all_ranks_ok(True, signature=[2, 8, 4, 4, 0, 123]) is True
    assert runner._native_c8_sync_last["mode"] == "all_gather_signature"
    assert runner._native_c8_sync_last["agree"] is True

    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: GatherGroup(lambda peer: peer.__setitem__(1, 999.0)),
    )
    assert runner._native_c8_graph_all_ranks_ok(True, signature=[2, 8, 4, 4, 0, 123]) is False
    assert runner._native_c8_sync_last["agree"] is False

    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: GatherGroup())
    assert runner._native_c8_graph_all_ranks_ok(False, signature=[2, 8, 4, 4, 0, 123]) is False
