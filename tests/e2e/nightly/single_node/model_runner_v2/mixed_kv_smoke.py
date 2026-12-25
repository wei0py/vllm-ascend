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
        max_num_seqs=4,
        max_num_batched_tokens=512,
        gpu_memory_utilization=args.memory_utilization,
        additional_config={
            "mixed_kv_cache_config": {
                "enabled": True,
                "trace": True,
                "downshift_watermark": 0.0,
                "min_downshift_tokens": 1,
            }
        },
    )
    tokenizer = llm.get_tokenizer()
    seed_tokens = tokenizer.encode("Read the records and return the final status. ", add_special_tokens=False)
    prompts = [{"prompt_token_ids": (seed_tokens * count)[:count]} for count in (288, 416)]
    params = [
        SamplingParams(
            temperature=0,
            max_tokens=16,
            min_tokens=16,
            ignore_eos=True,
            extra_args={"kv_cache_precision": precision},
        )
        for precision in ("bf16", args.mode)
    ]
    result = llm.generate(prompts, params, use_tqdm=False)
    assert len(result) == 2
    assert all(len(request.outputs[0].token_ids) == 16 for request in result)
    print("Both requests generated 16 tokens.")


def verify(log_path, mode):
    mixed_steps = []
    conversions = []
    with Path(log_path).open(errors="replace") as stream:
        for line in stream:
            _, marker, payload = line.partition(TRACE_PREFIX)
            if not marker:
                continue
            record, _ = json.JSONDecoder().raw_decode(payload)
            if record["attention_layers"] == 0:
                continue
            forward_id = str(record["id"])
            formats = record["formats"]
            decode_formats = {formats[request_id][0] for request_id in record["decode"]}
            if decode_formats == {"bf16", "int8"}:
                mixed_steps.append(forward_id)
            if any(convert for _, convert in formats.values()):
                conversions.append(forward_id)
    if not mixed_steps:
        raise SystemExit(f"No same-forward BF16/INT8 decode verified in {log_path}")
    if mode == "auto" and not conversions:
        raise SystemExit(f"No resident BF16-to-INT8 conversion verified in {log_path}")
    print(f"Verified mixed decode forwards: {', '.join(mixed_steps)}")
    if conversions:
        print(f"Verified resident conversions: {', '.join(conversions)}")
    print(f"Worker trace: {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("int8", "auto"), default="int8")
    parser.add_argument("--memory-utilization", type=float, default=0.5)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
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
    verify(args.log, args.mode)


if __name__ == "__main__":
    main()
