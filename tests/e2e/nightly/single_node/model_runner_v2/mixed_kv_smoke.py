#!/usr/bin/env python3
"""Verify a single Ascend worker executes BF16 and INT8 KV in one decode forward."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

TRACE_PREFIX = "mixed_kv_forward "


def probe(args):
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        tensor_parallel_size=1,
        max_model_len=2048,
        block_size=128,
        num_gpu_blocks_override=33 if args.check_capacity else None,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        enable_chunked_prefill=True,
        gpu_memory_utilization=args.memory_utilization,
        additional_config={
            "mixed_kv_cache_config": {
                "enabled": True,
                "trace": True,
                "packed_pages": args.packed,
                "downshift_watermark": 0.0,
                "min_downshift_tokens": 1,
            }
        },
    )
    tokenizer = llm.get_tokenizer()
    seed_tokens = tokenizer.encode("Read the records and return the final status. ", add_special_tokens=False)
    # Admit auto first so it has a BF16 prefix to downshift before the other request arrives at admission.
    requests = ((args.mode, 1190), ("bf16", 1100)) if args.packed else (("bf16", 288), (args.mode, 416))
    prompts = [{"prompt_token_ids": (seed_tokens * count)[:count]} for _, count in requests]
    params = [
        SamplingParams(
            temperature=0,
            max_tokens=16,
            min_tokens=16,
            ignore_eos=True,
            extra_args={"kv_cache_precision": precision},
        )
        for precision, _ in requests
    ]
    result = llm.generate(prompts, params, use_tqdm=False)
    assert len(result) == 2
    assert all(len(request.outputs[0].token_ids) == 16 for request in result)
    print("Both requests generated 16 tokens.")


def verify(log_path, mode, packed=False, check_capacity=False):
    mixed_steps = []
    conversions = []
    capacity_steps = []
    with Path(log_path).open(errors="replace") as stream:
        for line in stream:
            _, marker, payload = line.partition(TRACE_PREFIX)
            if not marker:
                continue
            record, _ = json.JSONDecoder().raw_decode(payload)
            formats = record["formats"]
            scheduled = {formats[request_id][0] for request_id in record["requests"]}
            if record["attention_layers"] == 0 and not packed and scheduled == {"bf16"}:
                continue
            if packed and record.get("packed_total_units") is None:
                raise SystemExit(f"The worker did not report a packed KV arena in {log_path}")
            forward_id = str(record["id"])
            expected = record.get("expected_attention_layers", 0)
            executed = record.get("executed_formats")
            if not expected or record["attention_layers"] != expected or executed != dict.fromkeys(scheduled, expected):
                raise SystemExit(f"Incomplete KV format execution in forward {forward_id} of {log_path}")
            planned_conversion = bool(record.get("packed_downshift_tokens")) or any(
                convert for _, convert in formats.values()
            )
            if record.get("converted_layers") != (expected if planned_conversion else 0):
                raise SystemExit(f"Incomplete resident KV conversion in forward {forward_id} of {log_path}")
            if planned_conversion:
                conversions.append(forward_id)
            decode_formats = {formats[request_id][0] for request_id in record["decode"]}
            if decode_formats == {"bf16", "int8"}:
                mixed_steps.append(forward_id)
                if packed:
                    used = record["packed_used_units"]
                    total = record["packed_total_units"]
                    if used <= total < 2 * record["packed_used_pages"]:
                        capacity_steps.append(forward_id)
    if not mixed_steps:
        raise SystemExit(f"No same-forward BF16/INT8 decode verified in {log_path}")
    if mode == "auto" and not conversions:
        raise SystemExit(f"No resident BF16-to-INT8 conversion verified in {log_path}")
    if check_capacity and not capacity_steps:
        raise SystemExit(f"No mixed decode exceeded all-BF16 capacity within the packed budget in {log_path}")
    print(f"Verified mixed decode forwards: {', '.join(mixed_steps)}")
    if capacity_steps:
        print(f"Verified decode beyond all-BF16 capacity: {', '.join(capacity_steps)}")
    if conversions:
        print(f"Verified resident conversions: {', '.join(conversions)}")
    print(f"Worker trace: {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("int8", "auto"), default="int8")
    parser.add_argument("--memory-utilization", type=float, default=0.5)
    parser.add_argument("--packed", action="store_true", help="Use the packed attention cache")
    parser.add_argument(
        "--check-capacity", action="store_true", help="Require mixed decode beyond the 32-unit arena's BF16 capacity"
    )
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_capacity and not args.packed:
        parser.error("--check-capacity requires --packed")
    if args.worker:
        probe(args)
        return
    with args.log.open("w") as log:
        result = subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], "--worker"],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        raise SystemExit(f"Ascend worker failed with status {result.returncode}. See {args.log}")
    verify(args.log, args.mode, args.packed, args.check_capacity)


if __name__ == "__main__":
    main()
