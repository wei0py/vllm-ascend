#!/usr/bin/env python3
"""Inject a middle-layer A1 migration failure and verify whole-batch recovery.

Runs the engine in-process so a single injected NativeC8LayoutError exercises the
worker failed_recving output and the scheduler whole-batch preempt/recompute path.
Also verifies same-precision native/legacy INT8 A1 migration with split disabled.
"""

import argparse
import json
import os
import types
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from vllm import LLM, SamplingParams  # noqa: E402

SEED = "Read the records and return the final status. "


def _scheduler(engine):
    core = engine.engine_core
    if hasattr(core, "engine_core"):
        core = core.engine_core
    return core.scheduler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--calibration-file", required=True)
    parser.add_argument("--memory-utilization", type=float, default=0.5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    import vllm_ascend.attention.mixed_kv as mixed_kv
    from vllm_ascend.attention.mixed_kv import NativeC8LayoutError

    config = {
        "enabled": True,
        "packed_pages": False,
        "optimize_decode": True,
        "fuse_decode_kv": True,
        "fuse_decode_kv_write": False,
        "verify_fused_decode_kv": True,
        "trace": True,
        "native_int8_decode": True,
        "split_mixed_layout": False,
        "native_int8_calibration_file": args.calibration_file,
        "downshift_watermark": 0.0,
        "min_downshift_tokens": 1,
    }
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        tensor_parallel_size=1,
        max_model_len=17408,
        block_size=128,
        max_num_seqs=4,
        max_num_batched_tokens=8192,
        enable_chunked_prefill=True,
        gpu_memory_utilization=args.memory_utilization,
        additional_config={"mixed_kv_cache_config": config},
    )
    tokenizer = llm.get_tokenizer()
    seed = tokenizer.encode(SEED, add_special_tokens=False)

    def token_ids(length: int) -> list[int]:
        return (seed * ((length // len(seed)) + 1))[:length]

    engine = llm.llm_engine
    scheduler = _scheduler(engine)

    original_convert = mixed_kv._native_c8_convert_history_layer
    injection = {"armed": False, "failed": False, "calls": [], "failure_layer": None}

    def wrapped_convert(impl, step, caches, metadata, block_size, migrating):
        layer = getattr(impl, "layer_name", None) or getattr(impl, "_layer_name", None) or str(id(impl))
        injection["calls"].append({"layer": str(layer), "migrating": list(migrating)})
        if injection["armed"] and not injection["failed"] and ".layers.19." in str(layer):
            injection["failed"] = True
            injection["failure_layer"] = str(layer)
            raise NativeC8LayoutError("injected mid-layer migration failure")
        return original_convert(impl, step, caches, metadata, block_size, migrating)

    mixed_kv._native_c8_convert_history_layer = wrapped_convert

    events = {"failed_recving": [], "affected": [], "preempted": []}
    original_handle = scheduler._handle_failed_recving
    original_preempt = scheduler._preempt_request

    def handle(self, ids):
        affected = original_handle(ids)
        events["failed_recving"].append(sorted(ids))
        events["affected"].append(sorted(affected))
        return affected

    def preempt(self, request, timestamp, drop_stale_output=False):
        record = {
            "request_id": request.request_id,
            "num_preemptions_before": request.num_preemptions,
        }
        result = original_preempt(request, timestamp, drop_stale_output)
        record.update(
            num_preemptions_after=request.num_preemptions,
            status_after=request.status.name,
            num_computed_tokens_after=request.num_computed_tokens,
        )
        events["preempted"].append(record)
        return result

    scheduler._handle_failed_recving = types.MethodType(handle, scheduler)
    scheduler._preempt_request = types.MethodType(preempt, scheduler)

    force_convert = {"prefix": None}
    original_schedule = scheduler.schedule

    def schedule(throttle_prefills=False):
        output = original_schedule(throttle_prefills)
        if force_convert["prefix"] and output.kv_cache_request_formats:
            matched = False
            for request_id in list(output.kv_cache_request_formats):
                if request_id.startswith(force_convert["prefix"]):
                    output.kv_cache_request_formats[request_id] = ("int8", True)
                    matched = True
            if matched:
                force_convert["prefix"] = None
        return output

    scheduler.schedule = schedule

    def sampling_params(precision: str, max_tokens: int):
        return SamplingParams(
            temperature=0,
            max_tokens=max_tokens,
            min_tokens=max_tokens,
            ignore_eos=True,
            extra_args={"kv_cache_precision": precision},
        )

    def add(request_id: str, length: int, precision: str, max_tokens: int) -> None:
        engine.add_request(
            request_id,
            {"prompt_token_ids": token_ids(length)},
            sampling_params(precision, max_tokens),
        )

    def run(max_steps: int = 2000):
        finished = {}
        steps = 0
        while engine.has_unfinished_requests():
            steps += 1
            if steps > max_steps:
                raise RuntimeError(f"step limit exceeded: {steps}")
            for output in engine.step():
                if output.finished:
                    finished[output.request_id] = list(output.outputs[0].token_ids)
        return finished, steps

    results = {}
    # Control: both requests start together, so split=false selects legacy for both.
    add("ctrl-int8", 500, "int8", 32)
    add("ctrl-bf16", 300, "bf16", 8)
    control, control_steps = run()

    # Inject a failure after four layers converted during native -> BF16 migration.
    injection["armed"] = True
    add("inj-int8", 500, "int8", 32)
    for _ in range(4):
        engine.step()
    add("inj-bf16", 300, "bf16", 8)
    injected, injected_steps = run()
    inj_i = next(key for key in injected if key.startswith("inj-int8"))
    inj_b = next(key for key in injected if key.startswith("inj-bf16"))
    ctrl_i = next(key for key in control if key.startswith("ctrl-int8"))
    ctrl_b = next(key for key in control if key.startswith("ctrl-bf16"))
    assert injection["failed"]
    assert len(events["failed_recving"]) == 1 and len(events["affected"][0]) == 2
    assert len(events["preempted"]) == 2
    assert all(
        item["num_preemptions_before"] == 0
        and item["num_preemptions_after"] == 1
        and item["status_after"] == "PREEMPTED"
        and item["num_computed_tokens_after"] == 0
        for item in events["preempted"]
    )
    assert injected[inj_i] == control[ctrl_i]
    assert injected[inj_b] == control[ctrl_b]
    results["injection"] = {
        "failed_recving": events["failed_recving"],
        "affected": events["affected"],
        "preempted": events["preempted"],
        "calls_before_failure": injection["calls"],
        "failure_layer": injection["failure_layer"],
        "control_steps": control_steps,
        "injected_steps": injected_steps,
        "tokens_int8": injected[inj_i],
        "tokens_bf16": injected[inj_b],
    }

    # Same-precision native + legacy INT8 A1 migration (split stays disabled).
    injection["armed"] = False
    injection["calls"].clear()
    events["failed_recving"].clear()
    events["affected"].clear()
    events["preempted"].clear()
    force_convert["prefix"] = "sp-legacy-base"
    add("sp-legacy-base", 300, "int8", 16)
    baseline, _ = run()
    legacy_baseline = baseline[next(key for key in baseline if key.startswith("sp-legacy-base"))]
    add("sp-native", 400, "int8", 24)
    for _ in range(2):
        engine.step()
    force_convert["prefix"] = "sp-legacy"
    add("sp-legacy", 300, "int8", 16)
    same, same_steps = run()
    sp_n = next(key for key in same if key.startswith("sp-native"))
    sp_l = next(key for key in same if key.startswith("sp-legacy"))
    assert len(same[sp_n]) == 24 and len(same[sp_l]) == 16
    assert same[sp_l] == legacy_baseline
    assert not events["failed_recving"] and not events["preempted"]
    assert any(call["migrating"] for call in injection["calls"])
    results["same_precision"] = {
        "tokens_native": same[sp_n],
        "tokens_legacy": same[sp_l],
        "legacy_baseline": legacy_baseline,
        "convert_calls": injection["calls"],
        "steps": same_steps,
    }
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    print("A1 recovery and same-precision migration verification passed.")


if __name__ == "__main__":
    main()
