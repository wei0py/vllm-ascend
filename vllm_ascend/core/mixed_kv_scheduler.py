# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.core.sched.scheduler import Scheduler

REQUEST_KEY = "kv_cache_precision"
PRECISIONS = ("bf16", "int8", "auto")


def request_precision(params) -> str:
    extra_args = getattr(params, "extra_args", None) or {}
    precision = extra_args.get(REQUEST_KEY, "bf16")
    if precision not in PRECISIONS:
        raise ValueError(f"{REQUEST_KEY} must be one of {', '.join(PRECISIONS)}.")
    return precision


class MixedKVScheduler(Scheduler):
    """Select the format before dispatching each synchronous model step."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from vllm_ascend.ascend_config import MixedKVCacheConfig

        self.mixed_kv = MixedKVCacheConfig(**self.vllm_config.additional_config["mixed_kv_cache_config"])
        self.downshifted_requests: set[str] = set()

    def schedule(self, throttle_prefills: bool = False):
        output = super().schedule(throttle_prefills)
        self.downshifted_requests.difference_update(output.finished_req_ids)
        if not output.num_scheduled_tokens:
            return output

        computed = {entry.req_id: entry.num_computed_tokens for entry in output.scheduled_new_reqs}
        cached = output.scheduled_cached_reqs
        computed.update(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
        under_pressure = self.kv_cache_manager.usage >= self.mixed_kv.downshift_watermark
        formats = {}
        for request_id in output.num_scheduled_tokens:
            requested = request_precision(self.requests[request_id].sampling_params)
            convert = False
            effective = requested
            if requested == "auto":
                if request_id in self.downshifted_requests:
                    effective = "int8"
                elif under_pressure and computed[request_id] >= self.mixed_kv.min_downshift_tokens:
                    effective = "int8"
                    convert = computed[request_id] > 0
                    self.downshifted_requests.add(request_id)
                else:
                    effective = "bf16"
            formats[request_id] = (effective, convert)
        output.kv_cache_request_formats = formats
        return output


def configure_mixed_kv(config, ascend_config) -> None:
    import torch

    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    parallel = config.parallel_config
    scheduler = config.scheduler_config
    cache = config.cache_config
    model = config.model_config
    requirements = {
        "Ascend 910B/910C": get_ascend_device_type() in (AscendDeviceType.A2, AscendDeviceType.A3),
        "--dtype bfloat16 --kv-cache-dtype auto": model.dtype == torch.bfloat16 and cache.cache_dtype == "auto",
        "--enforce-eager": model.enforce_eager,
        "--no-async-scheduling": scheduler.async_scheduling is False,
        "--no-enable-prefix-caching": not cache.enable_prefix_caching,
        "standard scheduler": scheduler.scheduler_cls
        in (
            None,
            "vllm_ascend.core.mixed_kv_scheduler.MixedKVScheduler",
        )
        and not ascend_config.scheduler_config.enable_balance_scheduling,
        "TP=PP=DP=PCP=DCP=1": (
            parallel.tensor_parallel_size
            == parallel.pipeline_parallel_size
            == parallel.data_parallel_size
            == parallel.prefill_context_parallel_size
            == parallel.decode_context_parallel_size
            == 1
        ),
        "unquantized causal decoder": config.quant_config is None
        and not model.is_encoder_decoder
        and model.runner_type == "generate"
        and not model.use_mla,
        "no speculative decoding, KV transfer/offload, or LoRA": (
            config.speculative_config is None
            and config.kv_transfer_config is None
            and config.lora_config is None
            and not ascend_config.sparse_kv_offload_config.enabled
        ),
        "ND attention cache": not ascend_config.enable_kv_nz,
    }
    if missing := [name for name, passed in requirements.items() if not passed]:
        raise ValueError("Mixed KV configuration requires " + ", ".join(missing) + ".")

    scheduler.scheduler_cls = "vllm_ascend.core.mixed_kv_scheduler.MixedKVScheduler"
