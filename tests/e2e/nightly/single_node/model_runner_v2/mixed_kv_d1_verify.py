#!/usr/bin/env python3
"""Verify D1 shared-page-pool allocation, release and reuse on Ascend.

Worker scenarios:
  correctness  all-INT8 eager boundaries, cancel, release/reuse (D1 or fixed)
  reservation  small pool forces legacy fallback before first write
  preemption   small pool triggers preempt/recompute with D1 reuse
  capacity     equal-memory fixed-dual vs D1 resident-token/timing comparison
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from vllm import LLM, SamplingParams  # noqa: E402

SEED = "Read the records and return the final status. "
BOUNDARIES = (127, 128, 129, 639, 640, 641)


def _scheduler(engine):
    core = engine.engine_core
    if hasattr(core, "engine_core"):
        core = core.engine_core
    return core.scheduler


def _make_llm(
    args,
    *,
    shared: bool,
    num_blocks: int | None = None,
    max_model_len: int = 2048,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
):
    config = {
        "enabled": True,
        "packed_pages": False,
        "optimize_decode": False,
        "fuse_decode_kv": False,
        "fuse_decode_kv_write": False,
        "verify_fused_decode_kv": False,
        "paged_qdq": False,
        "trace": args.trace,
        "native_int8_decode": True,
        "split_mixed_layout": False,
        "shared_page_pool": shared,
    }
    return LLM(
        model=args.model,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        block_size=128,
        num_gpu_blocks_override=num_blocks,
        max_num_seqs=max_num_seqs or args.max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens or args.max_num_batched_tokens,
        enable_chunked_prefill=True,
        gpu_memory_utilization=args.memory_utilization,
        additional_config={"mixed_kv_cache_config": config},
    )


class Recorder:
    def __init__(self, llm):
        self.llm = llm
        self.tokenizer = llm.get_tokenizer()
        self.seed_tokens = self.tokenizer.encode(SEED, add_special_tokens=False)
        self.engine = llm.llm_engine
        scheduler = _scheduler(self.engine)
        self.scheduler = scheduler
        self.manager = getattr(scheduler, "kv_cache_manager", None)
        self.events: list[dict] = []
        self.preemptions: list[dict] = []
        self.current: dict[str, list[int]] = {}
        self.add_time: dict[str, float] = {}
        self.done_time: dict[str, float] = {}
        self.peak_running_tokens = 0
        self.peak_running_prompt_tokens = 0
        self.max_running_requests = 0
        if self.manager is not None and hasattr(self.manager, "pool"):
            original_drain = self.manager.drain_events

            def drain():
                self.events.extend(copy.deepcopy(self.manager.pool.release_events))
                original_drain()

            self.manager.drain_events = drain
        original_preempt = scheduler._preempt_request

        def preempt(request, timestamp, drop_stale_output=False):
            before = request.num_preemptions
            result = original_preempt(request, timestamp, drop_stale_output)
            self.preemptions.append(
                {
                    "request_id": request.request_id,
                    "before": before,
                    "after": request.num_preemptions,
                    "status": request.status.name,
                    "num_computed_tokens": request.num_computed_tokens,
                }
            )
            return result

        scheduler._preempt_request = preempt

    def tokens(self, length: int) -> list[int]:
        return (self.seed_tokens * ((length // len(self.seed_tokens)) + 1))[:length]

    def add(self, request_id: str, length: int, precision: str, max_tokens: int) -> None:
        params = SamplingParams(
            temperature=0,
            max_tokens=max_tokens,
            min_tokens=max_tokens,
            ignore_eos=True,
            extra_args={"kv_cache_precision": precision},
        )
        self.add_time[request_id] = time.perf_counter()
        self.engine.add_request(request_id, {"prompt_token_ids": self.tokens(length)}, params)

    def step(self) -> int:
        outputs = self.engine.step()
        now = time.perf_counter()
        for output in outputs:
            request_id = output.request_id
            if output.finished:
                self.current[request_id] = list(output.outputs[0].token_ids)
                self.done_time[request_id] = now
        running = getattr(self.scheduler, "running", [])
        active_tokens = sum(getattr(req, "num_tokens", 0) for req in running)
        active_prompt_tokens = sum(getattr(req, "num_prompt_tokens", 0) for req in running)
        self.peak_running_tokens = max(self.peak_running_tokens, active_tokens)
        self.peak_running_prompt_tokens = max(self.peak_running_prompt_tokens, active_prompt_tokens)
        self.max_running_requests = max(self.max_running_requests, len(running))
        return len(outputs)

    def run(self, max_steps: int = 4000) -> dict[str, list[int]]:
        steps = 0
        while self.engine.has_unfinished_requests():
            steps += 1
            if steps > max_steps:
                raise RuntimeError("step limit exceeded")
            self.step()
        return self.current

    def collect_events(self) -> list[dict]:
        if self.manager is not None and hasattr(self.manager, "pool"):
            self.events.extend(copy.deepcopy(self.manager.pool.release_events))
            self.manager.pool.release_events = []
            self.events.extend(copy.deepcopy(getattr(self.manager, "fallback_events", [])))
            self.manager.fallback_events = []
        return self.events

    def block_rows(self, request_id: str) -> list[dict]:
        rows = []
        if self.manager is None or not hasattr(self.manager, "pool"):
            return rows
        for block_id, block in sorted(self.manager.pool._blocks.items()):
            if block.owner == request_id or block.owner.startswith(request_id + "-"):
                rows.append(
                    {
                        "block_id": block_id,
                        "format": block.format,
                        "int8_units": list(block.int8_units),
                        "bf16_pages": list(block.bf16_pages),
                        "temp_bf16_pages": list(block.temp_bf16_pages),
                        "update": list(self.manager.pool.block_update(block_id)),
                    }
                )
        return rows


def _find(finished: dict[str, list[int]], prefix: str) -> list[int]:
    for request_id, tokens in finished.items():
        if request_id == prefix or request_id.startswith(prefix):
            return tokens
    raise KeyError(prefix)


def scenario_correctness(args, shared: bool) -> dict:
    llm = _make_llm(args, shared=shared)
    rec = Recorder(llm)
    results: dict = {"shared": shared, "outputs": {}, "events": [], "reuse": {}, "cancel": {}}

    rec.add("warmup-int8", 500, "int8", 8)
    rec.run()

    boundary = {}
    for length in BOUNDARIES:
        name = f"bound-{length}"
        rec.add(name, length, "int8", 8)
        finished = rec.run()
        boundary[str(length)] = _find(finished, name)
    results["outputs"]["boundaries"] = boundary

    for name, length, precision in (("bf16-isolated", 300, "bf16"), ("int8-isolated", 350, "int8")):
        rec.add(name, length, precision, 8)
        results["outputs"][name] = _find(rec.run(), name)

    # Release temporary BF16 prefill pages after A's last prefill chunk; B
    # arrives later and must receive those physical pairs while A still decodes.
    rec.collect_events()
    rec.events.clear()
    rec.add("reuse-A", 1190, "int8", 32)
    rec.step()  # final prefill chunk
    a_blocks_prefill = rec.block_rows("reuse-A")
    rec.step()  # decode step releases the BF16 prefill pairs
    a_blocks_after_release = rec.block_rows("reuse-A")
    rec.add("reuse-B", 500, "int8", 8)
    rec.run()
    events = rec.collect_events()
    b_blocks = rec.block_rows("reuse-B")  # already freed, empty; use allocate events below
    a_released = sorted(
        {
            pair
            for event in events
            if event.get("event") == "release_prefill_temp"
            and (event.get("owner") == "reuse-A" or event.get("owner", "").startswith("reuse-A-"))
            for pair in event.get("physical_pairs", [])
        }
    )
    b_allocate = [
        event
        for event in events
        if event.get("event") == "allocate"
        and (event.get("request_id") == "reuse-B" or event.get("request_id", "").startswith("reuse-B-"))
    ]
    b_reused = sorted(
        {
            pair
            for event in b_allocate
            for pair in (
                [unit // 2 for unit in event["mapping"][:5] if unit >= 0]
                + [page for page in event["mapping"][5:10] if page >= 0]
            )
        }
    )
    overlap = sorted(set(a_released).intersection(b_reused))
    results["reuse"] = {
        "a_blocks_prefill": a_blocks_prefill,
        "a_blocks_after_release": a_blocks_after_release,
        "a_released_pairs": a_released,
        "b_allocate_events": b_allocate,
        "b_reused_pairs": b_reused,
        "overlap_pairs": overlap,
        "reuse_A_tokens": _find(rec.current, "reuse-A"),
        "reuse_B_tokens": _find(rec.current, "reuse-B"),
    }
    if shared:
        assert a_released, "no temporary BF16 pairs were released"
        assert overlap, "new request did not reuse released physical pairs"
        assert all(block["int8_units"] and not block["temp_bf16_pages"] for block in a_blocks_after_release)

    # Cancel a running request and reuse its physical pairs for a new request.
    rec.collect_events()
    rec.events.clear()
    rec.add("cancel-A", 400, "int8", 80)
    for _ in range(4):
        rec.step()
    cancel_blocks_before = rec.block_rows("cancel-A")
    rec.engine.abort_request(["cancel-A"])
    while rec.engine.has_unfinished_requests():
        rec.step()
    rec.add("cancel-B", 350, "int8", 8)
    rec.run()
    events = rec.collect_events()
    cancel_released = sorted(
        {
            pair
            for event in events
            if event.get("event") == "free_block"
            and (event.get("owner") == "cancel-A" or event.get("owner", "").startswith("cancel-A-"))
            for pair in event.get("physical_pairs", [])
        }
    )
    cancel_b_allocate = [
        event
        for event in events
        if event.get("event") == "allocate"
        and (event.get("request_id") == "cancel-B" or event.get("request_id", "").startswith("cancel-B-"))
    ]
    cancel_b_pairs = sorted(
        {
            pair
            for event in cancel_b_allocate
            for pair in (
                [unit // 2 for unit in event["mapping"][:5] if unit >= 0]
                + [page for page in event["mapping"][5:10] if page >= 0]
            )
        }
    )
    results["cancel"] = {
        "blocks_before_abort": cancel_blocks_before,
        "released_pairs": cancel_released,
        "b_allocate_events": cancel_b_allocate,
        "b_pairs": cancel_b_pairs,
        "overlap_pairs": sorted(set(cancel_released).intersection(cancel_b_pairs)),
        "cancel_B_tokens": _find(rec.current, "cancel-B"),
    }
    if shared:
        assert cancel_released, "cancelled request blocks were not freed"
        assert results["cancel"]["overlap_pairs"], "cancelled request pairs were not reused"
    results["events"] = events
    return results


def scenario_reservation(args) -> dict:
    # max_model_len=17408 requires 28 attention blocks and 3*9 GDN blocks,
    # i.e. at least 55 shared block ids. With override=56 the D1 pool has
    # 5*(56-1)=275 pairs. A 17300-token native INT8 request (28 blocks) needs
    # 28*5*2=280 pairs for prefill temp + INT8 (exceeds the pool), while a
    # legacy BF16 request needs only 28*5=140 pairs, so the manager must
    # choose legacy before the first write.
    num_blocks = args.num_blocks or 56
    max_model_len = 17408
    llm = _make_llm(
        args,
        shared=True,
        num_blocks=num_blocks,
        max_model_len=max_model_len,
        max_num_batched_tokens=max(args.max_num_batched_tokens, 8192),
    )
    rec = Recorder(llm)
    results: dict = {"shared": True}
    pool = rec.manager.pool
    prompt_len = args.prompt_tokens if args.prompt_tokens != 640 else 17300
    rec.add("long-int8", prompt_len, "int8", 8)
    layout = None
    long_blocks: list[dict] = []
    long_tokens: list[int] = []
    steps = 0
    while rec.engine.has_unfinished_requests():
        steps += 1
        if steps > 4000:
            raise RuntimeError("step limit exceeded")
        rec.step()
        for key, tokens in rec.current.items():
            if key.startswith("long-int8"):
                long_tokens = tokens
        if layout is None:
            layout = next(
                (value for key, value in rec.manager.request_layouts.items() if key.startswith("long-int8")),
                None,
            )
        if layout is not None and not long_blocks:
            public_blocks = [
                {
                    "block_id": block_id,
                    "format": block.format,
                    "int8_units": list(block.int8_units),
                    "bf16_pages": list(block.bf16_pages),
                }
                for block_id, block in sorted(rec.manager.pool._blocks.items())
                if block.owner.startswith("long-int8")
            ]
            if public_blocks:
                long_blocks = public_blocks
    events = rec.collect_events()
    allocate_events = [
        event
        for event in events
        if event.get("event") == "allocate" and event.get("request_id", "").startswith("long-int8")
    ]
    results.update(
        {
            "layout": layout,
            "prompt_len": prompt_len,
            "capacity_pairs": pool.capacity_pairs,
            "fallback_events": [event for event in events if event.get("event") == "legacy_fallback"],
            "allocate_events": allocate_events,
            "blocks": long_blocks,
            "tokens": long_tokens,
            "free_pairs_after": rec.manager.pool.free_pairs,
        }
    )
    assert layout == "legacy_int8", f"expected legacy fallback, got {layout}"
    assert results["fallback_events"], "missing insufficient-reservation fallback event"
    assert allocate_events and all(event["format"] == "bf16" for event in allocate_events)
    assert len(long_tokens) == 8
    return results


def scenario_preemption(args) -> dict:
    # Small logical block budget with more waiting requests than fit; decode
    # crossing into a new manager block forces scheduler preemption/recompute.
    llm = _make_llm(
        args,
        shared=True,
        num_blocks=args.num_blocks or 9,
        max_model_len=1280,
        max_num_seqs=max(args.max_num_seqs, 8),
    )
    rec = Recorder(llm)
    request_count = args.requests or 8
    for index in range(request_count):
        rec.add(f"preempt-{index}", 640, "int8", args.output_tokens)
    finished = rec.run(max_steps=args.max_steps)
    events = rec.collect_events()
    results = {
        "shared": True,
        "preemptions": rec.preemptions,
        "tokens": {
            f"preempt-{index}": _find(finished, f"preempt-{index}") for index in range(request_count)
        },
        "allocate_count": sum(1 for event in events if event.get("event") == "allocate"),
        "free_count": sum(1 for event in events if event.get("event") == "free_block"),
        "release_count": sum(1 for event in events if event.get("event") == "release_prefill_temp"),
    }
    assert rec.preemptions, "expected at least one scheduler preemption"
    assert results["free_count"] > 0 and results["allocate_count"] >= request_count
    assert all(len(tokens) == args.output_tokens for tokens in results["tokens"].values())
    return results


def scenario_capacity(args, shared: bool) -> dict:
    import torch

    if args.num_blocks is not None:
        num_blocks = args.num_blocks
    else:
        num_blocks = args.d1_num_blocks if shared else args.fixed_num_blocks
    torch.npu.reset_peak_memory_stats()
    llm = _make_llm(
        args,
        shared=shared,
        num_blocks=num_blocks,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=max(args.max_num_batched_tokens, 8192),
        max_num_seqs=max(args.max_num_seqs, args.requests),
    )
    rec = Recorder(llm)
    after_init_alloc = torch.npu.memory_allocated() / (1 << 30)
    after_init_reserved = torch.npu.memory_reserved() / (1 << 30)
    rec.add("warmup-int8", 500, "int8", 8)
    rec.run()
    rec.add_time.clear()
    rec.done_time.clear()
    rec.current.clear()
    requests = args.requests
    length = args.prompt_tokens
    for index in range(requests):
        rec.add(f"cap-{index}", length, "int8", args.output_tokens)
    start = time.perf_counter()
    rec.run(max_steps=args.max_steps)
    wall = time.perf_counter() - start
    tokens = {f"cap-{index}": _find(rec.current, f"cap-{index}") for index in range(requests)}
    assert all(len(value) == args.output_tokens for value in tokens.values())
    latencies = []
    for index in range(requests):
        prefix = f"cap-{index}"
        add_key = next(key for key in rec.add_time if key == prefix or key.startswith(prefix + "-"))
        done_key = next(key for key in rec.done_time if key == prefix or key.startswith(prefix + "-"))
        latencies.append(rec.done_time[done_key] - rec.add_time[add_key])
    latencies.sort()

    def percentile(values: list[float], q: float) -> float:
        if not values:
            return 0.0
        rank = max(1, min(len(values), int((q * len(values) + 0.999999))))
        return values[rank - 1]

    pool = getattr(rec.manager, "pool", None)
    return {
        "shared": shared,
        "num_blocks": num_blocks,
        "requests": requests,
        "completed": len(tokens),
        "prompt_tokens": length,
        "output_tokens": args.output_tokens,
        "resident_tokens": requests * length,
        "wall_seconds": wall,
        "throughput_req_per_s": requests / wall if wall else 0.0,
        "latency_p50_s": percentile(latencies, 0.50),
        "latency_p95_s": percentile(latencies, 0.95),
        "peak_running_tokens": rec.peak_running_tokens,
        "peak_running_prompt_tokens": rec.peak_running_prompt_tokens,
        "max_running_requests": rec.max_running_requests,
        "preemptions": rec.preemptions,
        "pool_capacity_pairs": pool.capacity_pairs if pool is not None else None,
        "pool_used_pairs_end": pool.used_pairs if pool is not None else None,
        "npu_allocated_after_init_gib": after_init_alloc,
        "npu_reserved_after_init_gib": after_init_reserved,
        "npu_max_allocated_gib": torch.npu.max_memory_allocated() / (1 << 30),
        "npu_max_reserved_gib": torch.npu.max_memory_reserved() / (1 << 30),
        "tokens": tokens,
    }


def worker(args) -> dict:
    if args.scenario == "correctness":
        return scenario_correctness(args, shared=args.shared_page_pool)
    if args.scenario == "reservation":
        return scenario_reservation(args)
    if args.scenario == "preemption":
        return scenario_preemption(args)
    if args.scenario == "capacity":
        return scenario_capacity(args, shared=args.shared_page_pool)
    raise ValueError(args.scenario)


def _run_worker(args, out: Path, scenario: str, *, shared: bool, extra: list[str] | None = None) -> dict:
    cmd = [
        sys.executable,
        __file__,
        "--worker",
        "--model",
        args.model,
        "--scenario",
        scenario,
        "--output",
        str(out),
        "--memory-utilization",
        str(args.memory_utilization),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        *(["--shared-page-pool"] if shared else ["--fixed"]),
        *(["--trace"] if args.trace else []),
        "--requests",
        str(args.requests),
        "--prompt-tokens",
        str(args.prompt_tokens),
        "--output-tokens",
        str(args.output_tokens),
        "--max-model-len",
        str(args.max_model_len),
        "--fixed-num-blocks",
        str(args.fixed_num_blocks),
        "--d1-num-blocks",
        str(args.d1_num_blocks),
        *(extra or []),
    ]
    env = os.environ.copy()
    repo_root = Path(__file__).resolve().parents[5]
    env["PYTHONPATH"] = str(repo_root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(cmd, check=False, env=env)
    if result.returncode:
        raise SystemExit(f"{scenario} {'d1' if shared else 'fixed'} worker failed: {result.returncode}")
    return json.loads(out.read_text())


def driver(args) -> None:
    base = Path(args.output)
    base.parent.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    scenarios = ["correctness", "reservation", "preemption", "capacity"] if args.scenario == "all" else [args.scenario]

    if "correctness" in scenarios:
        records = {}
        for label, shared in (("fixed", False), ("d1", True)):
            out = base.with_name(f"{base.stem}-correctness-{label}.json")
            records[label] = _run_worker(args, out, "correctness", shared=shared)
        fixed_outputs = records["fixed"]["outputs"]
        d1_outputs = records["d1"]["outputs"]
        assert fixed_outputs["boundaries"] == d1_outputs["boundaries"], "boundary output mismatch"
        for key in ("bf16-isolated", "int8-isolated"):
            assert fixed_outputs[key] == d1_outputs[key], f"{key} output mismatch"
        assert records["d1"]["reuse"]["reuse_A_tokens"] == records["fixed"]["reuse"]["reuse_A_tokens"]
        assert records["d1"]["reuse"]["reuse_B_tokens"] == records["fixed"]["reuse"]["reuse_B_tokens"]
        assert records["d1"]["cancel"]["cancel_B_tokens"] == records["fixed"]["cancel"]["cancel_B_tokens"]
        summary["correctness"] = {
            "boundaries_match": True,
            "bf16_match": True,
            "int8_match": True,
            "reuse_overlap_pairs": records["d1"]["reuse"]["overlap_pairs"],
            "cancel_overlap_pairs": records["d1"]["cancel"]["overlap_pairs"],
            "reuse_a_released_pairs": records["d1"]["reuse"]["a_released_pairs"],
            "detail_files": [str(base.with_name(f"{base.stem}-correctness-{l}.json")) for l in ("fixed", "d1")],
        }
    if "reservation" in scenarios:
        out = base.with_name(f"{base.stem}-reservation-d1.json")
        result = _run_worker(args, out, "reservation", shared=True)
        summary["reservation"] = {k: v for k, v in result.items() if k not in ("allocate_events", "blocks")}
        summary["reservation"]["allocate_formats"] = sorted({event["format"] for event in result["allocate_events"]})
        summary["reservation"]["block_formats"] = sorted({block["format"] for block in result["blocks"]})
        summary["reservation"]["detail_file"] = str(out)
    if "preemption" in scenarios:
        out = base.with_name(f"{base.stem}-preemption-d1.json")
        result = _run_worker(args, out, "preemption", shared=True)
        summary["preemption"] = {k: v for k, v in result.items() if k not in ("tokens",)}
        summary["preemption"]["token_lengths"] = sorted({len(v) for v in result["tokens"].values()})
        summary["preemption"]["completed"] = len(result["tokens"])
        summary["preemption"]["detail_file"] = str(out)
    if "capacity" in scenarios:
        records = {}
        for label, shared in (("fixed", False), ("d1", True)):
            out = base.with_name(f"{base.stem}-capacity-{label}.json")
            records[label] = _run_worker(args, out, "capacity", shared=shared)
        expected = records["fixed"]["tokens"]
        assert records["d1"]["tokens"] == expected, "capacity workload output mismatch"
        summary["capacity"] = {
            label: {
                key: value
                for key, value in record.items()
                if key not in ("tokens", "preemptions")
            }
            | {"preemption_count": len(record["preemptions"])}
            for label, record in records.items()
        }
        summary["capacity"]["output_match"] = True
        summary["capacity"]["detail_files"] = [
            str(base.with_name(f"{base.stem}-capacity-{l}.json")) for l in ("fixed", "d1")
        ]
    base.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--scenario",
        choices=("correctness", "reservation", "preemption", "capacity", "all"),
        default="all",
    )
    parser.add_argument("--shared-page-pool", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--memory-utilization", type=float, default=0.45)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--num-blocks", type=int)
    parser.add_argument("--fixed-num-blocks", type=int, default=80)
    parser.add_argument("--d1-num-blocks", type=int, default=100)
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=640)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=4000)
    args = parser.parse_args()
    if args.fixed:
        args.shared_page_pool = False
    if args.worker:
        result = worker(args)
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "events"}, indent=2))
    else:
        driver(args)


if __name__ == "__main__":
    main()
