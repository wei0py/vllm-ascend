# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/aclgraph_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
import os
from collections.abc import Callable, Hashable, Mapping
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.logger import logger
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, ModelCudaGraphManager
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.ubatch_utils import UBatchRunner
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.mixed_kv import (
    reset_mixed_kv_capture_format,
    set_mixed_kv_capture_format,
)
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.compilation.static_kernel import prepare_static_kernels
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.distributed.expert_transfer import expert_offload_utils as expert_offload
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.utils import communicator_switch


def _get_graph_update_backend(
    attn_groups: list[list[AttentionGroup]],
) -> type[AttentionBackend]:
    for groups in attn_groups:
        for group in groups:
            backend = group.backend
            try:
                impl_cls = backend.get_impl_cls()
            except NotImplementedError:
                # Metadata-only backends such as GDN have no attention impl.
                continue
            if impl_cls is not None:
                return backend
    raise RuntimeError("No executable attention backend is available for full-graph parameter updates.")


class AscendGraphManagerMixin:
    vllm_config: VllmConfig
    breakable_cg_runner: BreakableACLGraphWrapper | None

    def _warmup_for_capture(self, forward_fn: Callable[[CUDAGraphMode], None]) -> None:
        config = get_ascend_config().ascend_compilation_config
        if not config.enable_static_kernel or config.enable_npugraph_ex:
            forward_fn(CUDAGraphMode.NONE)
            return

        prepare_static_kernels(forward_fn, config)

    def init_breakable_cg_runner(self, model: nn.Module, key_fn: Callable[..., Hashable] | None = None) -> None:
        if self.breakable_cg_runner is None:
            self.breakable_cg_runner = BreakableACLGraphWrapper(model, self.vllm_config, key_fn=key_fn)


class ModelAclGraphManager(AscendGraphManagerMixin, ModelCudaGraphManager):
    """ACL Model Cuda Graph Manager for Ascend NPUs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_lens: Mapping[int, int],
        model_runner: Any,
        lora_capture_cases: list[int] | None = None,
        varlen_decode: bool = False,
        ubatch_runner: UBatchRunner | None = None,
    ):
        # vLLM main (#51700) passes the microbatch runner into the graph
        # manager.
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            ubatch_runner=ubatch_runner,
        )
        self.breakable_cg_runner: BreakableACLGraphWrapper | None = None
        self.model_runner = model_runner
        self.update_stream = self.model_runner.update_stream
        # Fixed-page pure native INT8 decode graphs are captured separately
        # from BF16 graphs and keyed by the same descriptors. Never reuse a
        # BF16 graph for INT8 replay.
        self.native_c8_graphs: dict[BatchExecutionDescriptor, Any] = {}
        self.native_c8_graph_info: dict[BatchExecutionDescriptor, dict[str, Any]] = {}
        expert_offload.prepare_graph_capture(self, super().needs_capture)
        self.recovery_replayed_graphs: set[BatchExecutionDescriptor] | None = None

    def _native_c8_graph_enabled(self) -> bool:
        ascend_config = getattr(self.model_runner, "ascend_config", None)
        mixed = getattr(ascend_config, "mixed_kv_cache_config", None)
        if mixed is None:
            return False
        return bool(
            mixed.enabled
            and mixed.graph_decode
            and mixed.native_int8_decode
            and mixed.native_int8_graph
            and getattr(self.model_runner, "_native_c8_graph_ready", False)
        )

    def _active_graph_format(self) -> str:
        return str(getattr(self.model_runner, "_mixed_kv_graph_format", "bf16") or "bf16")

    def _native_c8_graph_descriptor_valid(self, desc: BatchExecutionDescriptor) -> bool:
        if os.getenv("VLLM_ASCEND_TEST_NATIVE_C8_GRAPH_MISMATCH"):
            return False
        mismatch_rank = os.getenv("VLLM_ASCEND_TEST_NATIVE_C8_GRAPH_MISMATCH_TP_RANK")
        if mismatch_rank is not None:
            tp_rank, _ = self.model_runner._mixed_kv_trace_parallel_rank()
            if tp_rank == int(mismatch_rank):
                return False
        missing_rank = os.getenv("VLLM_ASCEND_TEST_NATIVE_C8_GRAPH_MISSING_TARGET_TP_RANK")
        if missing_rank is not None:
            tp_rank, _ = self.model_runner._mixed_kv_trace_parallel_rank()
            missing_reqs = os.getenv("VLLM_ASCEND_TEST_NATIVE_C8_GRAPH_MISSING_TARGET_REQS")
            if tp_rank == int(missing_rank) and (
                missing_reqs is None or desc.num_reqs == int(missing_reqs)
            ):
                return False
        graph = self.native_c8_graphs.get(desc)
        info = self.native_c8_graph_info.get(desc)
        if graph is None or info is None or not isinstance(graph, UpdatableGraph):
            return False
        expected = int(getattr(self.model_runner, "_mixed_kv_expected_attention_layers_count", 0))
        return bool(
            expected > 0
            and info.get("format") == "int8"
            and info.get("attention_layers") == expected
            and info.get("fia_tasks") == expected
            and info.get("write_calls") == expected
            and len(graph.tasks) == expected
        )

    def _select_descriptor(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        """Pure parent descriptor selection shared by dispatch and precheck."""
        return super().dispatch(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=max_query_len,
            num_ubatches=num_ubatches,
        )

    def resolve_target_descriptor(self, req_count: int) -> BatchExecutionDescriptor:
        """Descriptor that a uniform single-token decode of req_count will dispatch.

        Native INT8 eligibility must be decided against this exact descriptor
        on every rank, not merely against any larger captured shape.
        """
        return self._select_descriptor(
            req_count,
            req_count,
            1,
            0,
            max_query_len=1,
            num_ubatches=1,
        )

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        desc = self._select_descriptor(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=max_query_len,
            num_ubatches=num_ubatches,
        )
        if self._active_graph_format() == "int8" and desc.cg_mode == CUDAGraphMode.FULL:
            if not self._native_c8_graph_descriptor_valid(desc):
                # Missing or invalid INT8 graph: fall back to A1 eager before
                # any model/attention execution for this batch.
                self.model_runner._mixed_kv_pending_graph_reason = "native_c8_graph_unavailable"
                return BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE,
                    num_tokens=num_tokens,
                    num_reqs=num_reqs,
                    num_active_loras=num_active_loras,
                    num_ubatches=num_ubatches,
                )
        return desc

    def release_graphs(self) -> None:
        super().release_graphs()
        self.native_c8_graphs.clear()
        self.native_c8_graph_info.clear()

    def run_pw_graph(self, model: nn.Module, model_inputs: dict[str, Any]) -> Any:
        try:
            return super().run_pw_graph(model, model_inputs)
        finally:
            if self.use_breakable_cg:
                metadata = getattr(self.model_runner.model_state, "device_metadata", None)
                if metadata is not None:
                    metadata.finish()

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Replay the graph for the batch format, isolating INT8 from BF16."""
        if self._active_graph_format() == "int8":
            graph = self.native_c8_graphs.get(desc)
            if graph is None or not self._native_c8_graph_descriptor_valid(desc):
                raise RuntimeError("Native INT8 graph replay requested without a valid captured graph.")
            saved_graph = self.graphs.get(desc)
            self.graphs[desc] = graph
            try:
                return self._run_fullgraph_current(desc)
            finally:
                if saved_graph is not None:
                    self.graphs[desc] = saved_graph
                else:
                    self.graphs.pop(desc, None)
        return self._run_fullgraph_current(desc)

    def _run_fullgraph_current(
        self, desc: BatchExecutionDescriptor
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        num_tokens = desc.num_tokens
        assert self.update_stream is not None
        attn_metadata = self.model_runner.model_state.attn_metadata
        metadata = getattr(self.model_runner.model_state, "device_metadata", None)
        try:
            prepare_engram = getattr(self.model_runner.model_state, "prepare_engram", None)
            has_pending_engram = getattr(self.model_runner.model_state, "has_pending_engram", True)
            if prepare_engram is not None and has_pending_engram:
                # Match FULL replay's DP padding before lookup consumes it.
                with (
                    set_current_vllm_config(self.vllm_config),
                    set_forward_context(
                        attn_metadata,
                        self.vllm_config,
                        num_tokens=num_tokens,
                        cudagraph_runtime_mode=desc.cg_mode,
                        num_tokens_across_dp=torch.full([self.model_runner.dp_size], num_tokens),
                        batch_descriptor=None,
                        slot_mapping=None,
                    ),
                ):
                    prepare_engram()
            if self.graphs[desc].tasks:
                result = self._updatable_graph_replay(desc, attn_metadata)
            else:
                result = super().run_fullgraph(desc)
            if self.recovery_replayed_graphs is not None:
                self.recovery_replayed_graphs.add(desc)
            logger.info_once("ACL graph replay is active for the V2 target model (logged once).")
            return result
        finally:
            if metadata is not None:
                metadata.finish_replay()

    def _updatable_graph_replay(self, desc, attn_metadata):
        graph = self.graphs[desc]
        assert isinstance(graph, UpdatableGraph)
        resolved_tasks = graph.resolve_tasks(ContextSource(attn_metadata))
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        graph.update(self.update_stream, resolved_tasks)
        return ret

    def capture(
        self,
        model: nn.Module,
        model_state: ModelState,
        input_buffers: InputBuffers,
        intermediate_tensors: IntermediateTensors | None,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        use_aux_hidden_state_outputs: bool = False,
        lora_capture_hook: Callable[[int, int, int], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs",
        # vLLM #53869 supplies PCP slot mappings during graph capture.
        pcp_manager: Any = None,
        pp_handler: PPHandler | None = None,
    ) -> None:
        """Capture CUDA graphs for model forward pass."""
        metadata = getattr(model_state, "device_metadata", None)
        model = ModelWithContext(model, device_metadata=metadata)
        # vLLM main supplies a handler for layout-aware PP capture.
        capture_kwargs: dict[str, Any] = {} if vllm_version_is("0.35.0") else {"pp_handler": pp_handler}
        try:
            with communicator_switch():
                result = super().capture(
                    model,
                    model_state,
                    input_buffers,
                    intermediate_tensors,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    pcp_manager=pcp_manager,
                    use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                    lora_capture_hook=lora_capture_hook,
                    progress_bar_desc=progress_bar_desc,
                    **capture_kwargs,
                )
            if self._native_c8_graph_enabled():
                self._capture_native_c8_graphs(
                    model,
                    model_state,
                    input_buffers,
                    intermediate_tensors,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                    lora_capture_hook=lora_capture_hook,
                    capture_kwargs=capture_kwargs,
                    pcp_manager=pcp_manager,
                )
            return result
        finally:
            # Input preparation can fail before ModelWithContext.forward runs.
            if metadata is not None:
                metadata.finish()

    def _capture_native_c8_graphs(
        self,
        model: nn.Module,
        model_state: ModelState,
        input_buffers: InputBuffers,
        intermediate_tensors: IntermediateTensors | None,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        *,
        use_aux_hidden_state_outputs: bool,
        lora_capture_hook: Callable[[int, int, int], None] | None,
        capture_kwargs: dict[str, Any],
        pcp_manager: Any,
    ) -> None:
        """Capture pure INT8 fixed-page single-token decode graphs."""
        saved_graphs = self.graphs
        saved_descs = self._capture_descs
        decode_descs = {
            CUDAGraphMode.FULL: [
                desc
                for desc in saved_descs.get(CUDAGraphMode.FULL, [])
                if desc.uniform_token_count == 1
                and desc.num_reqs is not None
                and desc.num_reqs <= 16
            ]
        }
        decode_descs = {mode: descs for mode, descs in decode_descs.items() if descs}
        if not decode_descs:
            return
        self.graphs = self.native_c8_graphs
        self._capture_descs = decode_descs
        token = set_mixed_kv_capture_format("int8")
        try:
            with communicator_switch():
                super().capture(
                    model,
                    model_state,
                    input_buffers,
                    intermediate_tensors,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    pcp_manager=pcp_manager,
                    use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                    lora_capture_hook=lora_capture_hook,
                    progress_bar_desc="Capturing native INT8 decode graphs",
                    **capture_kwargs,
                )
        finally:
            reset_mixed_kv_capture_format(token)
            self.graphs = saved_graphs
            self._capture_descs = saved_descs
        expected = int(getattr(self.model_runner, "_mixed_kv_expected_attention_layers_count", 0))
        for desc in list(self.native_c8_graphs):
            graph = self.native_c8_graphs[desc]
            info = getattr(graph, "native_c8_capture_info", None)
            valid = False
            if info is not None:
                layers = set(info.get("layers", ()))
                valid = bool(
                    expected > 0
                    and info.get("format") == "int8"
                    and len(layers) == expected
                    and info.get("write_calls") == expected
                    and info.get("fia_tasks") == expected
                    and isinstance(graph, UpdatableGraph)
                    and len(graph.tasks) == expected
                )
                self.native_c8_graph_info[desc] = {
                    "format": "int8",
                    "attention_layers": len(layers),
                    "write_calls": int(info.get("write_calls", 0)),
                    "fia_tasks": int(info.get("fia_tasks", 0)),
                    "task_count": len(graph.tasks) if isinstance(graph, UpdatableGraph) else 0,
                }
            if not valid:
                logger.warning(
                    "Dropping incomplete native INT8 graph batch=%s: expected layers=%d info=%s",
                    desc.num_reqs,
                    expected,
                    self.native_c8_graph_info.get(desc),
                )
                self.native_c8_graphs.pop(desc, None)
                self.native_c8_graph_info.pop(desc, None)
        logger.info(
            "Captured native INT8 decode graphs for request sizes %s",
            sorted(desc.num_reqs for desc in self.native_c8_graphs if desc.num_reqs is not None),
        )


class ModelWithContext(nn.Module):
    """Define a wrapper model to inject forward context.
    so we can inherit vllm's CudaGraphManager._capture_full_graph.
    """

    def __init__(self, original_model, is_draft_model=False, is_draft_model_prefill=False, device_metadata=None):
        super().__init__()
        self.original_model = original_model
        self.is_draft_model = is_draft_model
        self.is_draft_model_prefill = is_draft_model_prefill
        self.device_metadata = device_metadata

    def forward(self, *args, **kwargs):
        forward_context = get_forward_context()
        # In warmup phase, capturing=False by default.
        # when capturing, we need to set capturing=True in forward context.
        _EXTRA_CTX.capturing = (
            torch.npu.is_current_stream_capturing()
            and forward_context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        )
        if self.is_draft_model:
            _EXTRA_CTX.is_draft_model = True
        if self.is_draft_model_prefill:
            _EXTRA_CTX.is_draft_model_prefill = True

        try:
            if self.device_metadata is not None:
                self.device_metadata.begin_forward()
            return self.original_model(*args, **kwargs)
        finally:
            # Breakable PIECEWISE records metadata events before capture.
            # run_pw_graph retires unused producers after the last segment closes.
            if self.device_metadata is not None and (
                forward_context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
                or not BreakableCUDAGraphCapture.is_active()
            ):
                self.device_metadata.finish()

    def get_original_model(self):
        return self.original_model

    def __getattr__(self, name: str):
        # vLLM #57632 moved the draft context-K/V precompute into the
        # capture path, which reaches model methods through this wrapper.
        try:
            return super().__getattr__(name)
        except AttributeError:
            original_model = self._modules.get("original_model")
            if original_model is None:
                raise
            return getattr(original_model, name)


@contextmanager
def model_capture_wrapper(speculator, is_draft_model_prefill):
    """Context manager to override speculator's model for speculator capturing."""
    try:
        speculator.model = ModelWithContext(speculator.model, True, is_draft_model_prefill)
        yield
    finally:
        speculator.model = speculator.model.get_original_model()
