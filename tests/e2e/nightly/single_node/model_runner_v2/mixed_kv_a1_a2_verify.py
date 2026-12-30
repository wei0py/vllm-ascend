#!/usr/bin/env python3
"""Verify A1 layout lifecycle and A2 split mixed-layout decode on Ascend."""

import argparse
import json
from pathlib import Path

from vllm import LLM, SamplingParams

SEED = "Read the records and return the final status. "
BOUNDARIES = (127, 128, 129, 639, 640, 641)


def make_llm(args, split_mixed_layout: bool):
    config = {
        "enabled": True,
        "packed_pages": False,
        "optimize_decode": True,
        "fuse_decode_kv": True,
        "trace": args.trace,
        "native_int8_decode": True,
        "split_mixed_layout": split_mixed_layout,
        "fuse_decode_kv_write": False,
        "verify_fused_decode_kv": args.verify_fused_decode_kv,
        "downshift_watermark": 0.0,
        "min_downshift_tokens": 1,
    }
    if args.calibration_file:
        config["native_int8_calibration_file"] = args.calibration_file
    return LLM(
        model=args.model,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        block_size=128,
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        enable_chunked_prefill=True,
        gpu_memory_utilization=args.memory_utilization,
        additional_config={"mixed_kv_cache_config": config},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--calibration-file")
    parser.add_argument("--max-model-len", type=int, default=17408)
    parser.add_argument("--memory-utilization", type=float, default=0.5)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--verify-fused-decode-kv", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.calibration_file and not Path(args.calibration_file).is_file():
        parser.error("--calibration-file does not exist")

    llm = make_llm(args, split_mixed_layout=True)
    tokenizer = llm.get_tokenizer()
    seed = tokenizer.encode(SEED, add_special_tokens=False)
    engine = llm.llm_engine

    def token_ids(length: int) -> list[int]:
        return (seed * ((length // len(seed)) + 1))[:length]

    def add(request_id: str, length: int, precision: str, max_tokens: int) -> None:
        params = SamplingParams(
            temperature=0,
            max_tokens=max_tokens,
            min_tokens=max_tokens,
            ignore_eos=True,
            extra_args={"kv_cache_precision": precision},
        )
        engine.add_request(request_id, {"prompt_token_ids": token_ids(length)}, params)

    def run() -> dict[str, list[int]]:
        finished: dict[str, list[int]] = {}
        while engine.has_unfinished_requests():
            for output in engine.step():
                if output.finished:
                    finished[output.request_id] = list(output.outputs[0].token_ids)
        return finished

    def baseline(length: int, precision: str, max_tokens: int) -> list[int]:
        add(f"base-{precision}-{length}-{max_tokens}", length, precision, max_tokens)
        return run()[f"base-{precision}-{length}-{max_tokens}"]

    results: dict[str, object] = {}

    # Exact page boundaries: mixed prefill and mixed decode with BF16 rows.
    boundary = {}
    for length in BOUNDARIES:
        base = baseline(length, "int8", 8)
        add(f"bound-int8-{length}", length, "int8", 8)
        add(f"bound-bf16-{length}", 200, "bf16", 8)
        got = run()[f"bound-int8-{length}"]
        assert got == base, (length, got, base)
        boundary[str(length)] = got
    results["boundaries"] = boundary

    # Resident native INT8 -> mixed BF16 -> pure INT8 again (no migration under A2).
    base = baseline(500, "int8", 32)
    add("seq-int8", 500, "int8", 32)
    for _ in range(8):
        engine.step()
    add("seq-bf16", 300, "bf16", 8)
    got = run()["seq-int8"]
    assert got == base, (got, base)
    results["pure_mixed_pure"] = got

    # Abort and reuse the same request ID and cache pages.
    add("reuse-me", 400, "int8", 80)
    for _ in range(5):
        engine.step()
    engine.abort_request(["reuse-me"])
    while engine.has_unfinished_requests():
        engine.step()
    add("reuse-me", 450, "int8", 8)
    got = run()["reuse-me"]
    assert len(got) == 8
    results["cancel_reuse"] = got

    # Auto request downshifted to legacy INT8 joins a new native INT8 request.
    base = baseline(420, "int8", 8)
    add("auto-legacy", 260, "auto", 32)
    for _ in range(4):
        engine.step()
    add("join-native-int8", 420, "int8", 8)
    finished = run()
    got = finished["join-native-int8"]
    assert got == base, (got, base)
    assert len(finished["auto-legacy"]) == 32
    results["same_precision_mixed_layout"] = got

    # Long history remains native across the BF16 mixture.
    base = baseline(4096, "int8", 8)
    add("long-int8", 4096, "int8", 8)
    add("long-bf16", 700, "bf16", 8)
    got = run()["long-int8"]
    assert got == base, (got, base)
    results["long_history"] = got

    # BF16 rows in the mixed batch match isolated BF16 generation.
    base_bf16 = baseline(300, "bf16", 8)
    add("mixed2-int8", 350, "int8", 8)
    add("mixed2-bf16", 300, "bf16", 8)
    got = run()["mixed2-bf16"]
    assert got == base_bf16, (got, base_bf16)
    results["mixed_bf16_equality"] = got

    # Non-contiguous native/legacy rows and mixed precision ordering.
    base_i350 = baseline(350, "int8", 8)
    base_b420 = baseline(420, "bf16", 8)
    base_i500 = baseline(500, "int8", 8)
    base_b300 = base_bf16
    add("nc-int8-a", 350, "int8", 8)
    add("nc-bf16-a", 420, "bf16", 8)
    add("nc-int8-b", 500, "int8", 8)
    add("nc-bf16-b", 300, "bf16", 8)
    finished = run()
    assert finished["nc-int8-a"] == base_i350
    assert finished["nc-int8-b"] == base_i500
    assert finished["nc-bf16-a"] == base_b420
    assert finished["nc-bf16-b"] == base_b300
    results["noncontiguous_reordered"] = {
        "nc-int8-a": finished["nc-int8-a"],
        "nc-bf16-a": finished["nc-bf16-a"],
        "nc-int8-b": finished["nc-int8-b"],
        "nc-bf16-b": finished["nc-bf16-b"],
    }

    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    print("A1/A2 mixed KV verification passed.")


if __name__ == "__main__":
    main()
