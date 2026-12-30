#!/usr/bin/env python3
"""Verify mixed BF16, INT8 and optional INT4 KV in one Ascend decode forward."""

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
CAPACITY_BF16_PAGES = 16
WIDE_INT8_SMOKE_BATCH = 16


def prompt_sizes(mode, packed, check_capacity, block_size):
    if check_capacity:
        if mode == "int4":
            return (("bf16", 7 * block_size + 16), ("int8", 5 * block_size + 16), ("int4", 4 * block_size + 16))
        return ((mode, 8 * block_size + 36), ("bf16", 8 * block_size + 16))
    if mode == "int4":
        return (("bf16", 288), ("int8", 352), ("int4", 416))
    return ((mode, 1190), ("bf16", 1100)) if packed else (("bf16", 288), (mode, 416))


def probe(args):
    from vllm import LLM, SamplingParams

    bf16_units = 4 if args.packed_int4 else 2
    capacity_units = CAPACITY_BF16_PAGES * bf16_units
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        tensor_parallel_size=1,
        max_model_len=CAPACITY_BF16_PAGES * args.capacity_block_size if args.check_capacity else 2048,
        block_size=128,
        num_gpu_blocks_override=capacity_units + 1 if args.check_capacity else None,
        max_num_seqs=WIDE_INT8_SMOKE_BATCH if args.pure_int8_c16 else 4,
        max_num_batched_tokens=8192 if args.pure_int8_c16 else (2048 if args.check_capacity else 512),
        enable_chunked_prefill=True,
        gpu_memory_utilization=args.memory_utilization,
        additional_config={
            "mixed_kv_cache_config": {
                "enabled": True,
                "trace": True,
                "packed_pages": args.packed,
                "packed_int4": args.packed_int4,
                "optimize_decode": args.optimize_decode or args.split_mixed_layout,
                "fuse_decode_kv": args.fuse_decode_kv or args.split_mixed_layout,
                "split_mixed_layout": args.split_mixed_layout,
                "native_int8_decode": args.native_int8_decode or args.split_mixed_layout,
                "native_int8_calibration_file": args.native_int8_calibration_file,
                "fuse_decode_kv_write": args.fuse_decode_kv_write,
                "fuse_decode_int8_wide": args.fuse_decode_int8_wide,
                "verify_fused_decode_kv": args.fuse_decode_kv or args.split_mixed_layout,
                "paged_qdq": args.paged_qdq,
                "downshift_watermark": 0.0,
                "min_downshift_tokens": 1,
            }
        },
    )
    tokenizer = llm.get_tokenizer()
    seed_tokens = tokenizer.encode("Read the records and return the final status. ", add_special_tokens=False)
    requests = prompt_sizes(args.mode, args.packed, args.check_capacity, args.capacity_block_size)
    if args.pure_int8_c16:
        requests = tuple(("int8", 256 + row * 8) for row in range(WIDE_INT8_SMOKE_BATCH))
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
    assert len(result) == len(requests)
    assert all(len(request.outputs[0].token_ids) == 16 for request in result)
    print(f"All {len(requests)} requests generated 16 tokens.")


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

    precisions = ("bf16", "int8", "int4") if mode == "int4" else ("bf16", mode)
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
        raise SystemExit("The server reused a response ID across requests")
    return response_formats


def response_id_for_trace(request_id, response_formats):
    if request_id in response_formats:
        return request_id
    # EngineCore adds an eight-character suffix to an external request ID.
    prefix, _, suffix = request_id.rpartition("-")
    if prefix in response_formats and len(suffix) == 8 and all(c in "0123456789abcdef" for c in suffix):
        return prefix
    return None


def verify(
    log_path,
    mode,
    packed=False,
    check_capacity=False,
    response_formats=None,
    *,
    packed_int4=False,
    block_size=128,
    optimize_decode=False,
    fuse_decode_kv=False,
    fuse_decode_kv_write=False,
    fuse_decode_int8_wide=False,
    pure_int8_c16=False,
    paged_qdq=False,
    split_mixed_layout=False,
):
    """Check observed formats, conversion and bounded storage for each decode step."""
    mixed_steps = []
    conversions = []
    capacity_steps = []
    previous_bf16 = set()
    optimized_steps = []
    fused_steps = []
    paged_qdq_steps = []
    required_decode_formats = {"bf16", "int8", "int4"} if mode == "int4" else {"bf16", "int8"}
    if pure_int8_c16:
        required_decode_formats = {"int8"}
    bf16_units = 4 if packed_int4 else 2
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
            if packed and record.get("packed_bf16_units", 2) != bf16_units:
                raise SystemExit(f"Unexpected packed BF16 page width in {log_path}")
            if check_capacity and (
                record.get("packed_total_units") != CAPACITY_BF16_PAGES * bf16_units
                or record.get("packed_block_size") != block_size
            ):
                raise SystemExit(f"Capacity test expects {CAPACITY_BF16_PAGES} BF16 pages of {block_size} tokens")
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
            if paged_qdq and record.get("paged_qdq_layers") != expected:
                raise SystemExit(f"Expected paged QDQ in every layer of forward {forward_id}")
            if planned_conversion:
                conversions.append(forward_id)
            decode_formats = {formats[request_id][0] for request_id in decode_ids}
            if pure_int8_c16 and len(decode_ids) != WIDE_INT8_SMOKE_BATCH:
                continue
            if decode_formats == required_decode_formats and (
                mode != "auto"
                or any(request_id in previous_bf16 and formats[request_id][0] == "int8" for request_id in decode_ids)
            ):
                mixed_steps.append(forward_id)
                if paged_qdq and len(record["decode"]) == len(record["requests"]):
                    if record.get("fused_qdq_layers") != expected:
                        raise SystemExit(f"Expected fused QDQ before native attention in forward {forward_id}")
                    paged_qdq_steps.append(forward_id)
                if optimize_decode and len(record["decode"]) == len(record["requests"]):
                    expected_fia = expected * (2 if split_mixed_layout else 1)
                    if record.get("fia_calls") != expected_fia:
                        raise SystemExit(
                            f"Expected {expected_fia} FIA calls in forward {forward_id}, got {record.get('fia_calls')}"
                        )
                    if split_mixed_layout:
                        if record.get("native_c8_layers") != expected:
                            raise SystemExit(f"Expected native INT8 in every layer of forward {forward_id}")
                        if record.get("native_c8_decode_layers") != expected:
                            raise SystemExit(f"Expected native INT8 decode in every layer of forward {forward_id}")
                        if record.get("native_c8_history_gathers") != 0:
                            raise SystemExit(f"Expected no native INT8 history gather in forward {forward_id}")
                        if record.get("native_c8_migration_bytes") != 0:
                            raise SystemExit(f"Expected no native INT8 migration in forward {forward_id}")
                        if record.get("native_c8_direct_coverage") != 0.5:
                            raise SystemExit(f"Expected 50% direct request coverage in forward {forward_id}")
                    optimized_steps.append(forward_id)
                    if fuse_decode_kv and not planned_conversion:
                        if record.get("fused_kv_layers") != expected:
                            raise SystemExit(f"Expected fused KV preparation in every layer of forward {forward_id}")
                        if fuse_decode_kv_write and record.get("fused_kv_write_layers") != expected:
                            raise SystemExit(f"Expected fused cache writes in every layer of forward {forward_id}")
                        if pure_int8_c16:
                            expected_wide_layers = expected if fuse_decode_int8_wide else 0
                            if record.get("fused_kv_int8_wide_layers") != expected_wide_layers:
                                raise SystemExit(
                                    f"Expected {expected_wide_layers} wide INT8 layers in forward {forward_id}"
                                )
                        if record.get("verified_fused_kv_layers") != expected:
                            raise SystemExit(
                                f"Missing bitwise K/V validation in forward {forward_id}. "
                                "Enable verify_fused_decode_kv on the server."
                            )
                        fused_steps.append(forward_id)
                if packed:
                    used = record["packed_used_units"]
                    total = record["packed_total_units"]
                    if used <= total < bf16_units * record["packed_used_pages"]:
                        capacity_steps.append(forward_id)
    if not mixed_steps:
        raise SystemExit(f"No same-forward {'/'.join(sorted(required_decode_formats))} decode verified in {log_path}")
    if optimize_decode and not optimized_steps:
        raise SystemExit(f"No pure mixed decode with one FIA call per layer in {log_path}")
    if fuse_decode_kv and not fused_steps:
        raise SystemExit(f"No pure mixed decode with fused KV preparation in {log_path}")
    if paged_qdq and not paged_qdq_steps:
        raise SystemExit(f"No pure mixed decode passed the paged QDQ check in {log_path}")
    if mode == "auto" and not conversions:
        raise SystemExit(f"No resident BF16-to-INT8 conversion verified in {log_path}")
    if check_capacity and not capacity_steps:
        raise SystemExit(f"No mixed decode exceeded all-BF16 capacity within the packed budget in {log_path}")
    batch = "pure INT8 c16" if pure_int8_c16 else "mixed"
    print(f"Verified {batch} decode forwards: {', '.join(mixed_steps)}")
    if capacity_steps:
        print(f"Verified decode beyond all-BF16 capacity: {', '.join(capacity_steps)}")
    if conversions:
        print(f"Verified resident conversions: {', '.join(conversions)}")
    if optimized_steps:
        if split_mixed_layout:
            print(f"Verified split decode FIA and fused legacy layers: {', '.join(optimized_steps)}")
        else:
            print(f"Verified one FIA call per layer: {', '.join(optimized_steps)}")
    if fused_steps:
        print(f"Verified fused K/V against the reference before FIA in every layer: {', '.join(fused_steps)}")
    if paged_qdq_steps:
        print(f"Verified fused QDQ and native paging in every layer: {', '.join(paged_qdq_steps)}")
    print(f"Worker trace: {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", help="Probe a running OpenAI server and read its worker --log")
    parser.add_argument("--mode", choices=("int8", "int4", "auto"), default="int8")
    parser.add_argument("--memory-utilization", type=float, default=0.5)
    parser.add_argument("--packed", action="store_true", help="Use the packed attention cache")
    parser.add_argument("--packed-int4", action="store_true", help="Use four physical units per BF16 page")
    parser.add_argument(
        "--optimize-decode", action="store_true", help="Verify a single FIA call per mixed decode layer"
    )
    parser.add_argument(
        "--split-mixed-layout",
        action="store_true",
        help="Verify A2 split decode: native INT8 plus legacy rows in the same batch",
    )
    parser.add_argument(
        "--native-int8-decode",
        action="store_true",
        help="Enable native INT8 ND decode in the offline probe",
    )
    parser.add_argument(
        "--native-int8-calibration-file",
        help="Frozen calibration JSON passed to the offline native INT8 probe",
    )
    parser.add_argument(
        "--fuse-decode-kv", action="store_true", help="Verify fused KV preparation for fixed-page mixed decode"
    )
    parser.add_argument("--fuse-decode-kv-write", action="store_true", help="Verify fused current KV cache writes")
    parser.add_argument("--pure-int8-c16", action="store_true", help="Run the offline batch of 16 INT8 requests")
    parser.add_argument("--fuse-decode-int8-wide", action="store_true", help="Verify wide tiles with 16 INT8 requests")
    parser.add_argument("--paged-qdq", action="store_true", help="Verify mixed QDQ writes with native BF16 paging")
    parser.add_argument(
        "--check-capacity", action="store_true", help="Require mixed decode beyond a 16-page BF16 budget"
    )
    parser.add_argument("--capacity-block-size", type=int, default=128, help="Effective attention page size in tokens")
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_capacity and not args.packed:
        parser.error("--check-capacity requires --packed")
    if args.packed_int4 and not args.packed:
        parser.error("--packed-int4 requires --packed")
    if args.fuse_decode_kv and (not args.optimize_decode or args.packed):
        parser.error("--fuse-decode-kv requires --optimize-decode and fixed pages")
    if args.fuse_decode_kv_write and not args.fuse_decode_kv:
        parser.error("--fuse-decode-kv-write requires --fuse-decode-kv")
    args.pure_int8_c16 = args.pure_int8_c16 or args.fuse_decode_int8_wide
    if args.pure_int8_c16 and (not args.fuse_decode_kv or args.base_url or args.mode != "int8"):
        parser.error("the INT8 c16 probe requires offline --mode int8 and --fuse-decode-kv")
    if args.split_mixed_layout:
        if args.paged_qdq:
            parser.error("--split-mixed-layout requires fixed pages without paged-qdq")
        args.native_int8_decode = True
        args.optimize_decode = True
        args.fuse_decode_kv = True
    if args.native_int8_calibration_file and not args.native_int8_decode:
        parser.error("--native-int8-calibration-file requires --native-int8-decode")
    if args.paged_qdq and (args.packed or args.optimize_decode or args.fuse_decode_kv):
        parser.error("--paged-qdq requires fixed pages and the other decode options off")
    if args.capacity_block_size < 128 or args.capacity_block_size % 128:
        parser.error("--capacity-block-size must be a positive multiple of 128")
    if args.base_url:
        if args.check_capacity:
            parser.error("Run the capacity probe offline with a controlled token length and cache budget")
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
            response_formats=response_formats,
            packed_int4=args.packed_int4,
            optimize_decode=args.optimize_decode,
            fuse_decode_kv=args.fuse_decode_kv,
            fuse_decode_kv_write=args.fuse_decode_kv_write,
            paged_qdq=args.paged_qdq,
            split_mixed_layout=args.split_mixed_layout,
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
    verify(
        args.log,
        args.mode,
        args.packed,
        args.check_capacity,
        packed_int4=args.packed_int4,
        block_size=args.capacity_block_size,
        optimize_decode=args.optimize_decode,
        fuse_decode_kv=args.fuse_decode_kv,
        fuse_decode_kv_write=args.fuse_decode_kv_write,
        fuse_decode_int8_wide=args.fuse_decode_int8_wide,
        pure_int8_c16=args.pure_int8_c16,
        paged_qdq=args.paged_qdq,
        split_mixed_layout=args.split_mixed_layout,
    )


if __name__ == "__main__":
    main()
