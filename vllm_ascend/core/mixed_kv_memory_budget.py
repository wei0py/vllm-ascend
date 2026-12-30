# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Capacity model for Qwen3.5-27B MixKV deployment budgets.

The calculator uses the official model snapshot metadata and the Qwen3.5
attention sharding rule (TP ranks replicate a KV head only when TP exceeds the
number of KV heads).  Payload numbers intentionally exclude page alignment,
scales, GDN state, graph/workspace, communication buffers and temporary
conversion space; callers must leave headroom for those measured terms.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GIB = 1 << 30
QWEN35_27B_WEIGHT_PARAMS = 27_781_419_504
QWEN35_27B_WEIGHT_FILE_BYTES = 55_563_149_033
QWEN35_27B_FALLBACK_GEOMETRY = {
    "num_hidden_layers": 64,
    "full_attention_interval": 4,
    "num_attention_heads": 24,
    "num_key_value_heads": 4,
    "head_dim": 256,
}


@dataclass(frozen=True, slots=True)
class Qwen35KVGeometry:
    total_layers: int
    full_attention_layers: int
    linear_attention_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_size: int


@dataclass(frozen=True, slots=True)
class RankBudget:
    tp: int
    resident_tokens: int
    local_q_heads: int
    local_kv_heads: int
    kv_heads_replicated: bool
    weight_gib: float
    weight_file_gib: float
    kv_bf16_gib: float
    kv_int8_gib: float
    kv_fixed_dual_gib: float
    d1_prefill_peak_gib: float
    d1_fallback_reserve_gib: float
    d1_int8_with_fallback_gib: float
    total_bf16_gib: float
    total_int8_gib: float
    total_fixed_dual_gib: float
    total_d1_prefill_peak_gib: float
    total_d1_int8_with_fallback_gib: float
    headroom_bf16_gib: float
    headroom_int8_gib: float
    headroom_fixed_dual_gib: float
    headroom_d1_prefill_peak_gib: float
    headroom_d1_int8_with_fallback_gib: float
    max_tokens_bf16: int
    max_tokens_int8: int
    max_tokens_fixed_dual: int
    max_tokens_d1_int8_with_fallback: int


def geometry_from_config(config: dict[str, Any]) -> Qwen35KVGeometry:
    """Extract full/linear attention geometry from a Qwen3.5 config document."""
    text = config.get("text_config", config)
    total_layers = int(text["num_hidden_layers"])
    layer_types = text.get("layer_types")
    if layer_types:
        full_layers = sum(1 for layer in layer_types if layer == "full_attention")
    else:
        interval = int(text["full_attention_interval"])
        full_layers = total_layers // interval
    if full_layers <= 0 or full_layers > total_layers:
        raise ValueError("Qwen3.5 config needs at least one full-attention layer.")
    return Qwen35KVGeometry(
        total_layers=total_layers,
        full_attention_layers=full_layers,
        linear_attention_layers=total_layers - full_layers,
        num_attention_heads=int(text["num_attention_heads"]),
        num_key_value_heads=int(text["num_key_value_heads"]),
        head_size=int(text.get("head_dim", text.get("head_size"))),
    )


def load_geometry(config_path: str | Path) -> Qwen35KVGeometry:
    return geometry_from_config(json.loads(Path(config_path).read_text()))


def qwen35_27b_geometry() -> Qwen35KVGeometry:
    return geometry_from_config(QWEN35_27B_FALLBACK_GEOMETRY)


def local_heads(tp: int, total_q_heads: int, total_kv_heads: int) -> tuple[int, int, bool]:
    """Return per-rank Q/KV heads following Qwen3Next's tensor-parallel rule."""
    if tp <= 0 or total_q_heads % tp:
        raise ValueError(f"TP {tp} must divide the {total_q_heads} query heads.")
    local_q = total_q_heads // tp
    if total_kv_heads % tp == 0:
        return local_q, total_kv_heads // tp, False
    # When TP exceeds the KV head count, several ranks replicate one KV head.
    # vLLM requires the KV head count to divide TP so each head maps cleanly.
    if tp % total_kv_heads:
        raise ValueError(f"TP {tp} must be a multiple of the {total_kv_heads} KV heads when replicating.")
    return local_q, 1, True


def kv_bytes_per_token(full_layers: int, local_kv_heads: int, head_size: int, element_bytes: int) -> int:
    return full_layers * 2 * local_kv_heads * head_size * element_bytes


def estimate_qwen35_27b_budget(
    tp: int,
    *,
    max_tokens_per_request: int = 16_384,
    num_requests: int = 16,
    card_gib: float = 32.0,
    total_weight_params: int = QWEN35_27B_WEIGHT_PARAMS,
    total_weight_file_bytes: int = QWEN35_27B_WEIGHT_FILE_BYTES,
    geometry: Qwen35KVGeometry | None = None,
) -> RankBudget:
    geometry = geometry or qwen35_27b_geometry()
    local_q, local_kv, replicated = local_heads(tp, geometry.num_attention_heads, geometry.num_key_value_heads)
    resident_tokens = max_tokens_per_request * num_requests
    weight_bytes = total_weight_params * 2
    weight_gib = weight_bytes / tp / GIB
    weight_file_gib = total_weight_file_bytes / tp / GIB
    tokens_bytes = resident_tokens
    kv_factor = geometry.full_attention_layers * 2 * local_kv * geometry.head_size
    kv_bf16_bytes = tokens_bytes * kv_factor * 2
    kv_int8_bytes = tokens_bytes * kv_factor * 1
    kv_bf16_gib = kv_bf16_bytes / GIB
    kv_int8_gib = kv_int8_bytes / GIB
    kv_fixed_dual_gib = kv_bf16_gib + kv_int8_gib
    d1_prefill_peak_gib = kv_bf16_gib + kv_int8_gib
    d1_fallback_reserve_gib = kv_int8_gib
    d1_int8_with_fallback_gib = kv_int8_gib + d1_fallback_reserve_gib

    card_bytes = card_gib * GIB
    available_for_kv_bf16 = max(0.0, card_bytes - weight_bytes / tp)
    bf16_per_token = kv_bytes_per_token(
        geometry.full_attention_layers, local_kv, geometry.head_size, 2
    )
    int8_per_token = kv_bytes_per_token(
        geometry.full_attention_layers, local_kv, geometry.head_size, 1
    )
    max_tokens_bf16 = int(available_for_kv_bf16 // bf16_per_token)
    max_tokens_int8 = int(available_for_kv_bf16 // int8_per_token)
    max_tokens_fixed_dual = int(available_for_kv_bf16 // (bf16_per_token + int8_per_token))
    max_tokens_d1_fallback = int(available_for_kv_bf16 // (int8_per_token * 2))

    total_bf16 = weight_gib + kv_bf16_gib
    total_int8 = weight_gib + kv_int8_gib
    total_fixed_dual = weight_gib + kv_fixed_dual_gib
    total_d1_prefill = weight_gib + d1_prefill_peak_gib
    total_d1_fallback = weight_gib + d1_int8_with_fallback_gib
    return RankBudget(
        tp=tp,
        resident_tokens=resident_tokens,
        local_q_heads=local_q,
        local_kv_heads=local_kv,
        kv_heads_replicated=replicated,
        weight_gib=weight_gib,
        weight_file_gib=weight_file_gib,
        kv_bf16_gib=kv_bf16_gib,
        kv_int8_gib=kv_int8_gib,
        kv_fixed_dual_gib=kv_fixed_dual_gib,
        d1_prefill_peak_gib=d1_prefill_peak_gib,
        d1_fallback_reserve_gib=d1_fallback_reserve_gib,
        d1_int8_with_fallback_gib=d1_int8_with_fallback_gib,
        total_bf16_gib=total_bf16,
        total_int8_gib=total_int8,
        total_fixed_dual_gib=total_fixed_dual,
        total_d1_prefill_peak_gib=total_d1_prefill,
        total_d1_int8_with_fallback_gib=total_d1_fallback,
        headroom_bf16_gib=card_gib - total_bf16,
        headroom_int8_gib=card_gib - total_int8,
        headroom_fixed_dual_gib=card_gib - total_fixed_dual,
        headroom_d1_prefill_peak_gib=card_gib - total_d1_prefill,
        headroom_d1_int8_with_fallback_gib=card_gib - total_d1_fallback,
        max_tokens_bf16=max_tokens_bf16,
        max_tokens_int8=max_tokens_int8,
        max_tokens_fixed_dual=max_tokens_fixed_dual,
        max_tokens_d1_int8_with_fallback=max_tokens_d1_fallback,
    )


def budget_dict(budget: RankBudget) -> dict[str, Any]:
    return {name: getattr(budget, name) for name in budget.__dataclass_fields__}


def format_markdown(budgets: list[RankBudget], *, card_gib: float = 32.0) -> str:
    lines = [
        f"| TP | 每卡 Q/KV 头 | 权重(GiB) | BF16 KV | 仅 INT8 | 固定双份 | "
        f"BF16 合计 | INT8 合计 | 双份合计 | {card_gib:g}GiB 余量(BF16/INT8/双份) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in budgets:
        lines.append(
            f"| {item.tp} | {item.local_q_heads}/{item.local_kv_heads} | {item.weight_gib:.2f} | "
            f"{item.kv_bf16_gib:.0f} | {item.kv_int8_gib:.0f} | {item.kv_fixed_dual_gib:.0f} | "
            f"{item.total_bf16_gib:.2f} | {item.total_int8_gib:.2f} | {item.total_fixed_dual_gib:.2f} | "
            f"{item.headroom_bf16_gib:.2f}/{item.headroom_int8_gib:.2f}/{item.headroom_fixed_dual_gib:.2f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Estimate Qwen3.5-27B MixKV per-rank memory budgets.")
    parser.add_argument("--tp", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--max-tokens", type=int, default=16_384)
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--card-gib", type=float, default=32.0)
    parser.add_argument("--config", type=Path, help="Optional Qwen3.5 config.json path")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    geometry = load_geometry(args.config) if args.config else qwen35_27b_geometry()
    budgets = [
        estimate_qwen35_27b_budget(
            tp,
            max_tokens_per_request=args.max_tokens,
            num_requests=args.num_requests,
            card_gib=args.card_gib,
            geometry=geometry,
        )
        for tp in args.tp
    ]
    if args.json:
        print(json.dumps([budget_dict(item) for item in budgets], indent=2))
    else:
        print(format_markdown(budgets, card_gib=args.card_gib))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
