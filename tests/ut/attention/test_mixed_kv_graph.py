# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner

from vllm_ascend.ascend_config import MixedKVCacheConfig
from vllm_ascend.core.mixed_kv_scheduler import configure_mixed_kv
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def _batch_state(
    req_ids: list[str],
    tokens: list[int] | None = None,
    *,
    has_prefill: bool = False,
    decode_graph_eligible: bool = True,
) -> BatchReqState:
    if tokens is None:
        tokens = [1] * len(req_ids)
    scheduled = np.asarray(tokens, dtype=np.int32)
    return BatchReqState(
        req_ids=req_ids,
        num_scheduled_tokens=scheduled,
        num_tokens=int(scheduled.sum()),
        num_draft_tokens_np=None,
        idx_mapping_np=np.arange(len(req_ids), dtype=np.intp),
        prefill_len_np=np.ones(len(req_ids), dtype=np.int32),
        num_computed_prefill_tokens_np=np.ones(len(req_ids), dtype=np.int32),
        is_prefilling_np=np.full(len(req_ids), has_prefill, dtype=bool),
        max_seq_len_np=None,
        has_prefill=has_prefill,
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=decode_graph_eligible,
    )


def _scheduler_output(formats=None, *, packed_metadata=None):
    return SimpleNamespace(
        kv_cache_request_formats=formats,
        kv_cache_packed_metadata=packed_metadata,
    )


def _runner(*, graph_decode: bool = True, packed_pages: bool = False) -> NPUModelRunner:
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.ascend_config = SimpleNamespace(
        mixed_kv_cache_config=MixedKVCacheConfig(
            enabled=True,
            graph_decode=graph_decode,
            packed_pages=packed_pages,
        )
    )
    runner.vllm_config = SimpleNamespace(attention_config=None)
    runner.pcp_manager = None
    runner._target_uses_flashmla = False
    runner._mixed_kv_pending_graph_reason = None
    return runner


def test_graph_decode_default_is_disabled_and_parsed_from_dict():
    assert MixedKVCacheConfig().graph_decode is False
    cfg = MixedKVCacheConfig(enabled=True, graph_decode=True)
    assert cfg.graph_decode is True


def test_configure_mixed_kv_relaxes_only_enforce_eager_for_graph_decode():
    def config(*, enforce_eager: bool, async_scheduling: bool = False):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            scheduler_config=SimpleNamespace(
                async_scheduling=async_scheduling,
                scheduler_cls=None,
            ),
            cache_config=SimpleNamespace(
                cache_dtype="auto",
                enable_prefix_caching=False,
                enable_extensible_kv_cache=False,
            ),
            model_config=SimpleNamespace(
                dtype=torch.bfloat16,
                enforce_eager=enforce_eager,
                is_encoder_decoder=False,
                runner_type="generate",
                use_mla=False,
                original_max_model_len=4096,
            ),
            quant_config=None,
            speculative_config=None,
            kv_transfer_config=None,
            lora_config=None,
            attention_config=SimpleNamespace(hisparse_config=None),
            additional_config={"mixed_kv_cache_config": {"enabled": True}},
        )

    def ascend_config(*, graph_decode: bool):
        return SimpleNamespace(
            mixed_kv_cache_config=MixedKVCacheConfig(enabled=True, graph_decode=graph_decode),
            enable_kv_nz=False,
            scheduler_config=SimpleNamespace(enable_balance_scheduling=False),
            sparse_kv_offload_config=SimpleNamespace(enabled=False),
        )

    with patch(
        "vllm_ascend.device.device_config.get_ascend_device_type",
        return_value=AscendDeviceType.A2,
    ):
        eager = config(enforce_eager=True)
        configure_mixed_kv(eager, ascend_config(graph_decode=False))
        assert eager.additional_config["mixed_kv_cache_config"]["graph_decode"] is False
        assert "MixedKVScheduler" in eager.scheduler_config.scheduler_cls

        with pytest.raises(ValueError, match="--enforce-eager"):
            configure_mixed_kv(config(enforce_eager=False), ascend_config(graph_decode=False))

        graph = config(enforce_eager=False)
        configure_mixed_kv(graph, ascend_config(graph_decode=True))
        assert graph.additional_config["mixed_kv_cache_config"]["graph_decode"] is True
        assert graph.scheduler_config.scheduler_cls.endswith("MixedKVScheduler")
        assert not graph.scheduler_config.scheduler_cls.endswith("AsyncMixedKVScheduler")

        async_graph = config(enforce_eager=False, async_scheduling=True)
        configure_mixed_kv(async_graph, ascend_config(graph_decode=True))
        assert async_graph.scheduler_config.scheduler_cls.endswith("AsyncMixedKVScheduler")

        packed_async = config(enforce_eager=False, async_scheduling=True)
        with pytest.raises(ValueError, match="--no-async-scheduling"):
            configure_mixed_kv(
                packed_async,
                SimpleNamespace(
                    mixed_kv_cache_config=MixedKVCacheConfig(
                        enabled=True, graph_decode=True, packed_pages=True
                    ),
                    enable_kv_nz=False,
                    scheduler_config=SimpleNamespace(enable_balance_scheduling=False),
                    sparse_kv_offload_config=SimpleNamespace(enabled=False),
                ),
            )


@pytest.mark.parametrize(
    ("tp", "pp", "graph_decode", "ok"),
    [
        (1, 1, False, True),
        (2, 1, False, False),
        (2, 1, True, True),
        (4, 1, True, False),
        (2, 2, True, False),
    ],
)
def test_configure_mixed_kv_allows_only_tp2_with_graph_decode(tp, pp, graph_decode, ok):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(async_scheduling=False, scheduler_cls=None),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False, enable_extensible_kv_cache=False),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enforce_eager=not graph_decode,
            is_encoder_decoder=False,
            runner_type="generate",
            use_mla=False,
            original_max_model_len=4096,
        ),
        quant_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
        additional_config={"mixed_kv_cache_config": {"enabled": True}},
    )
    ascend_config = SimpleNamespace(
        mixed_kv_cache_config=MixedKVCacheConfig(enabled=True, graph_decode=graph_decode),
        enable_kv_nz=False,
        scheduler_config=SimpleNamespace(enable_balance_scheduling=False),
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
    )
    with patch(
        "vllm_ascend.device.device_config.get_ascend_device_type",
        return_value=AscendDeviceType.A2,
    ):
        if ok:
            configure_mixed_kv(config, ascend_config)
            assert config.additional_config["mixed_kv_cache_config"]["graph_decode"] is graph_decode
        else:
            with pytest.raises(ValueError, match="TP=PP=DP=PCP=DCP=1"):
                configure_mixed_kv(config, ascend_config)


def test_configure_mixed_kv_rejects_packed_pages_on_tp2():
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(async_scheduling=False, scheduler_cls=None),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False, enable_extensible_kv_cache=False),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enforce_eager=False,
            is_encoder_decoder=False,
            runner_type="generate",
            use_mla=False,
            original_max_model_len=4096,
        ),
        quant_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
        additional_config={"mixed_kv_cache_config": {"enabled": True}},
    )
    ascend_config = SimpleNamespace(
        mixed_kv_cache_config=MixedKVCacheConfig(enabled=True, graph_decode=True, packed_pages=True),
        enable_kv_nz=False,
        scheduler_config=SimpleNamespace(enable_balance_scheduling=False),
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
    )
    with (
        patch(
            "vllm_ascend.device.device_config.get_ascend_device_type",
            return_value=AscendDeviceType.A2,
        ),
        pytest.raises(ValueError, match="Packed KV is only supported on TP=1"),
    ):
        configure_mixed_kv(config, ascend_config)


def test_graph_fallback_reasons_for_shape_and_format_guards():
    ids = [f"req-{i}" for i in range(16)]
    bf16 = {req_id: ("bf16", False) for req_id in ids}

    cases = [
        (_runner(), _scheduler_output(bf16), _batch_state(ids), None),
        (
            _runner(),
            _scheduler_output({**bf16, ids[0]: ("int8", False)}),
            _batch_state(ids),
            "mixed_formats",
        ),
        (
            _runner(),
            _scheduler_output({**bf16, ids[0]: ("int8", True)}),
            _batch_state(ids),
            "resident_conversion",
        ),
        (_runner(), _scheduler_output(bf16), _batch_state(ids, has_prefill=True), "prefill"),
        (
            _runner(),
            _scheduler_output(bf16),
            _batch_state(ids[:2], [2, 2]),
            "non_single_token_decode",
        ),
        (
            _runner(),
            _scheduler_output({f"req-{i}": ("bf16", False) for i in range(17)}),
            _batch_state([f"req-{i}" for i in range(17)]),
            "request_count_exceeds_c16",
        ),
        (_runner(packed_pages=True), _scheduler_output(bf16), _batch_state(ids), "packed_pages"),
        (
            _runner(),
            _scheduler_output(bf16, packed_metadata=object()),
            _batch_state(ids),
            "packed_pages",
        ),
        (_runner(), _scheduler_output(None), _batch_state(ids), "missing_formats"),
        (
            _runner(),
            _scheduler_output({req_id: bf16[req_id] for req_id in ids[:-1]}),
            _batch_state(ids),
            "missing_format",
        ),
        (_runner(graph_decode=False), _scheduler_output(bf16), _batch_state(ids), "graph_decode_disabled"),
        (_runner(), _scheduler_output({}), _batch_state([]), "empty_batch"),
    ]
    for runner, scheduler_output, batch_state, expected in cases:
        assert runner._mixed_kv_graph_fallback_reason(scheduler_output, batch_state) == expected


def test_gather_batch_req_state_disables_graph_eligibility_before_selection():
    runner = _runner()
    ids = ["a", "b"]
    batch_state = _batch_state(ids)
    output = _scheduler_output({"a": ("bf16", False), "b": ("int8", False)})
    with patch.object(
        GPUModelRunner,
        "gather_batch_req_state",
        return_value=(batch_state, 1),
    ):
        result, uniform_token_count = runner.gather_batch_req_state(output, dummy_run=False)
    assert result.decode_graph_eligible is False
    assert uniform_token_count is None
    assert runner._mixed_kv_pending_graph_reason == "mixed_formats"


def test_gather_batch_req_state_keeps_pure_bf16_decode_graph_eligible():
    runner = _runner()
    ids = ["a", "b"]
    batch_state = _batch_state(ids)
    output = _scheduler_output({"a": ("bf16", False), "b": ("bf16", False)})
    with patch.object(
        GPUModelRunner,
        "gather_batch_req_state",
        return_value=(batch_state, 1),
    ):
        result, uniform_token_count = runner.gather_batch_req_state(output, dummy_run=False)
    assert result.decode_graph_eligible is True
    assert uniform_token_count == 1
    assert runner._mixed_kv_pending_graph_reason is None


def test_async_mixed_kv_scheduler_rejects_auto_precision():
    from vllm.exceptions import VLLMValidationError
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    from vllm_ascend.core.mixed_kv_scheduler import AsyncMixedKVScheduler, MixedKVScheduler

    assert issubclass(AsyncMixedKVScheduler, (MixedKVScheduler, AsyncScheduler))
    scheduler = object.__new__(MixedKVScheduler)
    scheduler.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True)
    )
    request = SimpleNamespace(
        sampling_params=SimpleNamespace(extra_args={"kv_cache_precision": "auto"})
    )
    with (
        patch("vllm.v1.core.sched.scheduler.Scheduler.add_request") as base_add,
        pytest.raises(VLLMValidationError, match="--no-async-scheduling"),
    ):
        MixedKVScheduler.add_request(scheduler, request)
    base_add.assert_not_called()

    scheduler.vllm_config.scheduler_config.async_scheduling = False
    with patch("vllm.v1.core.sched.scheduler.Scheduler.add_request") as base_add:
        MixedKVScheduler.add_request(scheduler, request)
    base_add.assert_called_once_with(request)
