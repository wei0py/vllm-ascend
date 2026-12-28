#!/usr/bin/env python3
"""Verify a single Ascend worker executes BF16 and INT8 KV in one decode forward."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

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
                "optimize_decode": args.optimize_decode,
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


def probe_server(base_url, model, mode):
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"
    prompt = "Read the records and return the final status. " * 112

    def generate(precision):
        payload = {
            "model": model,
            "request_id": f"mixkv-probe-{uuid4().hex}",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_completion_tokens": 16,
            "min_tokens": 16,
            "ignore_eos": True,
            "return_token_ids": True,
            "vllm_xargs": {"kv_cache_precision": precision},
        }
        request = Request(endpoint, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            return json.load(response)

    try:
        generate("invalid-mixkv-probe-precision")
    except HTTPError as error:
        detail = error.read().decode(errors="replace")
        if error.code != 400 or "kv_cache_precision" not in detail:
            raise SystemExit(f"Expected HTTP 400 for an invalid KV precision, got {error.code}: {detail}") from error
    else:
        raise SystemExit("The server accepted an invalid KV precision")

    precisions = ("bf16", mode)
    response_formats = {}
    with ThreadPoolExecutor(max_workers=len(precisions)) as pool:
        for precision, response in zip(precisions, pool.map(generate, precisions), strict=True):
            response_id = response["id"]
            token_ids = response["choices"][0].get("token_ids")
            if response["usage"]["completion_tokens"] != 16 or token_ids is None or len(token_ids) != 16:
                raise SystemExit(f"{response_id} did not return 16 generated tokens")
            response_formats[response_id] = precision
            print(f"{response_id}: {precision} request generated 16 tokens")
    if len(response_formats) != len(precisions):
        raise SystemExit("The server reused a response ID across the two requests")
    return response_formats


def response_id_for_trace(request_id, response_formats):
    if request_id in response_formats:
        return request_id
    # EngineCore adds an eight-character suffix to an external request ID.
    prefix, _, suffix = request_id.rpartition("-")
    if prefix in response_formats and len(suffix) == 8 and all(c in "0123456789abcdef" for c in suffix):
        return prefix
    return None


def verify(log_path, mode, packed=False, check_capacity=False, response_formats=None, *, optimize_decode=False):
    mixed_steps = []
    conversions = []
    capacity_steps = []
    previous_bf16 = set()
    optimized_steps = []
    with Path(log_path).open(errors="replace") as stream:
        for line in stream:
            _, marker, payload = line.partition(TRACE_PREFIX)
            if not marker:
                continue
            record, _ = json.JSONDecoder().raw_decode(payload)
            formats = record["formats"]
            relevant_ids = record["requests"]
            decode_ids = record["decode"]
            if response_formats is not None:
                matched = {}
                for request_id in record["requests"]:
                    response_id = response_id_for_trace(request_id, response_formats)
                    if response_id is None:
                        continue
                    requested = response_formats[response_id]
                    if requested != "auto" and formats[request_id][0] != requested:
                        raise SystemExit(f"Incorrect effective KV precision for {response_id}")
                    matched[request_id] = response_id
                if not matched:
                    continue
                relevant_ids = matched
                decode_ids = [request_id for request_id in decode_ids if request_id in matched]
                if {matched[request_id] for request_id in decode_ids} != response_formats.keys():
                    decode_ids = []
            scheduled = {formats[request_id][0] for request_id in record["requests"]}
            if mode == "auto":
                previous_bf16.update(request_id for request_id in relevant_ids if formats[request_id][0] == "bf16")
            if record["attention_layers"] == 0 and not packed and scheduled == {"bf16"}:
                continue
            if packed and record.get("packed_total_units") is None:
                raise SystemExit(f"The worker did not report a packed KV arena in {log_path}")
            if check_capacity and record.get("packed_total_units") != 32:
                raise SystemExit(f"The capacity probe requires a 32-unit packed KV arena in {log_path}")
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
            decode_formats = {formats[request_id][0] for request_id in decode_ids}
            if decode_formats == {"bf16", "int8"} and (
                mode != "auto"
                or any(request_id in previous_bf16 and formats[request_id][0] == "int8" for request_id in decode_ids)
            ):
                mixed_steps.append(forward_id)
                if optimize_decode and len(record["decode"]) == len(record["requests"]):
                    if record.get("fia_calls") != expected:
                        raise SystemExit(f"Expected one FIA call per attention layer in forward {forward_id}")
                    optimized_steps.append(forward_id)
                if packed:
                    used = record["packed_used_units"]
                    total = record["packed_total_units"]
                    if used <= total < 2 * record["packed_used_pages"]:
                        capacity_steps.append(forward_id)
    if not mixed_steps:
        raise SystemExit(f"No same-forward BF16/INT8 decode verified in {log_path}")
    if optimize_decode and not optimized_steps:
        raise SystemExit(f"No pure mixed decode with one FIA call per layer in {log_path}")
    if mode == "auto" and not conversions:
        raise SystemExit(f"No resident BF16-to-INT8 conversion verified in {log_path}")
    if check_capacity and not capacity_steps:
        raise SystemExit(f"No mixed decode exceeded all-BF16 capacity within the packed budget in {log_path}")
    print(f"Verified mixed decode forwards: {', '.join(mixed_steps)}")
    if capacity_steps:
        print(f"Verified decode beyond all-BF16 capacity: {', '.join(capacity_steps)}")
    if conversions:
        print(f"Verified resident conversions: {', '.join(conversions)}")
    if optimized_steps:
        print(f"Verified one FIA call per layer: {', '.join(optimized_steps)}")
    print(f"Worker trace: {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", help="Probe a running OpenAI server and read its worker --log")
    parser.add_argument("--mode", choices=("int8", "auto"), default="int8")
    parser.add_argument("--memory-utilization", type=float, default=0.5)
    parser.add_argument("--packed", action="store_true", help="Use the packed attention cache")
    parser.add_argument(
        "--optimize-decode", action="store_true", help="Verify a single FIA call per mixed decode layer"
    )
    parser.add_argument(
        "--check-capacity", action="store_true", help="Require mixed decode beyond the 32-unit arena's BF16 capacity"
    )
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_capacity and not args.packed:
        parser.error("--check-capacity requires --packed")
    if args.optimize_decode and args.packed:
        parser.error("--optimize-decode requires fixed pages")
    if args.base_url:
        if not args.log.is_file():
            parser.error("--base-url requires an existing server log at --log")
        try:
            response_formats = probe_server(args.base_url, args.model, args.mode)
        except HTTPError as error:
            detail = error.read().decode(errors="replace")
            raise SystemExit(f"Chat completions returned HTTP {error.code}: {detail}") from error
        except URLError as error:
            raise SystemExit(f"Could not reach the OpenAI server: {error.reason}") from error
        verify(
            args.log,
            args.mode,
            args.packed,
            args.check_capacity,
            response_formats,
            optimize_decode=args.optimize_decode,
        )
        return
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
    verify(args.log, args.mode, args.packed, args.check_capacity, optimize_decode=args.optimize_decode)


if __name__ == "__main__":
    main()
