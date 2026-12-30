# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Offline, model-snapshot-bound calibration for native INT8 ND KV pages."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import torch

CALIBRATION_VERSION = 1
SCALE_MULTIPLIER = 1.25
INT8_LIMIT = 127.0


def model_snapshot_identity(model_path: Any) -> dict[str, str] | None:
    """Identify a model snapshot from its directory name and config.json bytes."""
    if not model_path:
        return None
    path = Path(str(model_path))
    config_file = path / "config.json" if path.is_dir() else path
    if not config_file.is_file():
        return None
    try:
        raw = config_file.read_bytes()
        json.loads(raw)
    except Exception:
        return None
    return {
        "model_name": path.name if path.is_dir() else path.parent.name,
        "config_sha256": hashlib.sha256(raw).hexdigest(),
    }


def scale_from_amax(amax: torch.Tensor) -> torch.Tensor:
    """Compute the frozen per-channel symmetric INT8 scale from an abs-max."""
    return (
        (amax.float() * (SCALE_MULTIPLIER / INT8_LIMIT))
        .clamp_min(torch.finfo(torch.float32).tiny)
        .to(torch.bfloat16)
        .contiguous()
    )


def load_calibration_document(path_value: str) -> tuple[dict | None, str | None]:
    path = Path(path_value)
    if not path.is_file():
        return None, "fixed_calibration_file_missing"
    try:
        data = json.loads(path.read_text())
    except Exception:
        return None, "fixed_calibration_invalid"
    if (
        not isinstance(data, dict)
        or data.get("version") != CALIBRATION_VERSION
        or data.get("frozen") is not True
    ):
        return None, "fixed_calibration_invalid"
    return data, None


def _validate_snapshot(data: dict, model_path: Any) -> str | None:
    expected = model_snapshot_identity(model_path)
    if expected is None:
        return "fixed_calibration_snapshot_unknown"
    snapshot = data.get("model_snapshot") or {}
    if (
        not isinstance(snapshot, dict)
        or snapshot.get("config_sha256") != expected["config_sha256"]
        or snapshot.get("model_name") != expected["model_name"]
    ):
        return "fixed_calibration_snapshot_mismatch"
    return None


def _validate_layer_entry(entry: Any, kv_heads: int, head_size: int) -> str | None:
    if not isinstance(entry, dict):
        return "fixed_calibration_layer_missing"
    if entry.get("kv_heads") != kv_heads or entry.get("head_size") != head_size:
        return "fixed_calibration_shape_mismatch"
    for key in ("k_scale", "v_scale"):
        values = entry.get(key)
        if not isinstance(values, list) or len(values) != kv_heads * head_size:
            return "fixed_calibration_invalid"
        try:
            parsed = [float(value) for value in values]
        except (TypeError, ValueError):
            return "fixed_calibration_invalid"
        if any((not math.isfinite(value)) or value <= 0.0 for value in parsed):
            return "fixed_calibration_invalid"
    return None


def load_calibration_entry(
    path_value: str,
    model_path: Any,
    layer_name: str | None,
    kv_heads: int,
    head_size: int,
) -> tuple[dict | None, str | None]:
    data, reason = load_calibration_document(path_value)
    if data is None:
        return None, reason
    reason = _validate_snapshot(data, model_path)
    if reason is not None:
        return None, reason
    if not layer_name:
        return None, "fixed_calibration_layer_missing"
    entry = (data.get("layers") or {}).get(layer_name)
    reason = _validate_layer_entry(entry, kv_heads, head_size)
    if reason is not None:
        return None, reason
    return entry, None


def head_shard_range(
    global_kv_heads: int,
    local_kv_heads: int,
    tp_rank: int,
    tp_size: int,
) -> tuple[int, int] | None:
    """Return this TP rank's contiguous global KV-head slice, or None if invalid.

    Matches vLLM QKVParallelLinear sharding: partition when global heads >= TP
    size and replicate whole heads across ``tp_size // global_heads`` ranks
    otherwise.
    """
    if global_kv_heads <= 0 or local_kv_heads <= 0 or tp_size <= 0 or not 0 <= tp_rank < tp_size:
        return None
    if tp_size == 1:
        return (0, local_kv_heads) if local_kv_heads == global_kv_heads else None
    if global_kv_heads >= tp_size:
        if global_kv_heads % tp_size:
            return None
        replicas = 1
        local_expected = global_kv_heads // tp_size
    else:
        if tp_size % global_kv_heads:
            return None
        replicas = tp_size // global_kv_heads
        local_expected = 1
    if local_kv_heads != local_expected:
        return None
    shard_rank = tp_rank // replicas
    start = shard_rank * local_expected
    end = start + local_expected
    if end > global_kv_heads:
        return None
    return start, end


def shard_layer_entry(
    entry: dict | None,
    global_kv_heads: int,
    local_kv_heads: int,
    head_size: int,
    tp_rank: int,
    tp_size: int,
) -> tuple[list[float], list[float]] | None:
    """Validate a global-head calibration entry and slice this rank's KV heads."""
    reason = _validate_layer_entry(entry, global_kv_heads, head_size)
    if reason is not None:
        return None
    span = head_shard_range(global_kv_heads, local_kv_heads, tp_rank, tp_size)
    if span is None:
        return None
    start, end = span

    def take(values: list) -> list[float]:
        return values[start * head_size : end * head_size]

    return take(entry["k_scale"]), take(entry["v_scale"])


def validate_calibration_document(
    data: dict,
    model_path: Any,
    layers: dict[str, tuple[int, int]],
) -> str | None:
    """Validate that every mixed-KV layer has a matching entry in a frozen file."""
    reason = _validate_snapshot(data, model_path)
    if reason is not None:
        return reason
    entries = data.get("layers") or {}
    if not isinstance(entries, dict) or not layers:
        return "fixed_calibration_invalid"
    for layer_name, (kv_heads, head_size) in layers.items():
        reason = _validate_layer_entry(entries.get(layer_name), kv_heads, head_size)
        if reason is not None:
            return reason
    return None


def validate_calibration_file(
    path_value: str,
    model_path: Any,
    layers: dict[str, tuple[int, int]],
) -> tuple[dict | None, str | None]:
    """Validate a frozen calibration file against the model snapshot and layers."""
    data, reason = load_calibration_document(path_value)
    if data is None:
        return None, reason
    reason = validate_calibration_document(data, model_path, layers)
    return (data if reason is None else None), reason


def evaluate_holdout_calibration(
    calibration: dict,
    holdout: dict,
    model_path: Any,
    layers: dict[str, tuple[int, int]],
) -> tuple[dict | None, str | None]:
    """Measure per-layer scale saturation of frozen calibration on a held-out capture.

    Both documents use the same ``amax * 1.25 / 127`` scale formula.  A held-out
    channel exceeds the representable range of the frozen scale when its
    held-out abs-max exceeds the calibration margin ``1.25 * calibration_abs_max``,
    equivalently when the held-out scale is larger than ``1.25`` times the
    frozen calibration scale.
    """
    reason = validate_calibration_document(calibration, model_path, layers)
    if reason is not None:
        return None, reason
    # The holdout document must bind to the same model snapshot, but it only
    # needs entries for the mixed-KV layers we evaluate.
    reason = _validate_snapshot(holdout, model_path)
    if reason is not None:
        return None, reason
    holdout_layers = holdout.get("layers") or {}
    if not isinstance(holdout_layers, dict):
        return None, "holdout_invalid"
    report: dict[str, Any] = {"layers": {}, "saturation": {}}
    peak_saturation = 0.0
    for layer_name, (kv_heads, head_size) in layers.items():
        calib_entry = (calibration.get("layers") or {}).get(layer_name)
        holdout_entry = holdout_layers.get(layer_name)
        reason = _validate_layer_entry(holdout_entry, kv_heads, head_size)
        if reason is not None:
            return None, reason.replace("fixed_calibration_", "holdout_")
        layer_report: dict[str, Any] = {}
        for key in ("k_scale", "v_scale"):
            calib_scale = torch.tensor(calib_entry[key], dtype=torch.float32)
            holdout_scale = torch.tensor(holdout_entry[key], dtype=torch.float32)
            ratio = holdout_scale / calib_scale
            saturated = int((ratio > SCALE_MULTIPLIER).sum().item())
            channels = int(ratio.numel())
            rate = saturated / channels if channels else 0.0
            peak_saturation = max(peak_saturation, rate)
            layer_report[key] = {
                "channels": channels,
                "saturated_channels": saturated,
                "saturation_rate": rate,
                "max_scale_ratio": float(ratio.max().item()) if channels else 0.0,
                "mean_scale_ratio": float(ratio.mean().item()) if channels else 0.0,
            }
        report["layers"][layer_name] = layer_report
    report["max_saturation_rate"] = peak_saturation
    return report, None


class NativeC8CalibrationCollector:
    """Accumulate per-layer K/V channel abs-max over native writes."""

    def __init__(self) -> None:
        self._amax: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def __bool__(self) -> bool:
        return bool(self._amax)

    def reset(self) -> None:
        self._amax.clear()

    def observe(
        self,
        layer_name: str | None,
        key_rows: torch.Tensor | None,
        value_rows: torch.Tensor | None,
    ) -> None:
        if not layer_name or key_rows is None or value_rows is None:
            return
        if key_rows.ndim != 3 or value_rows.shape != key_rows.shape:
            return
        with torch.no_grad():
            key_amax = key_rows.detach().float().abs().amax(dim=0).cpu()
            value_amax = value_rows.detach().float().abs().amax(dim=0).cpu()
        previous = self._amax.get(layer_name)
        if previous is not None:
            key_amax = torch.maximum(previous[0], key_amax)
            value_amax = torch.maximum(previous[1], value_amax)
        self._amax[layer_name] = (key_amax, value_amax)

    def build_document(self, model_path: Any) -> dict:
        snapshot = model_snapshot_identity(model_path)
        if snapshot is None:
            raise ValueError("Cannot identify the model snapshot for native INT8 calibration.")
        layers: dict[str, dict[str, Any]] = {}
        for layer_name in sorted(self._amax):
            key_amax, value_amax = self._amax[layer_name]
            kv_heads, head_size = key_amax.shape
            layers[layer_name] = {
                "kv_heads": int(kv_heads),
                "head_size": int(head_size),
                "k_scale": scale_from_amax(key_amax).float().reshape(-1).tolist(),
                "v_scale": scale_from_amax(value_amax).float().reshape(-1).tolist(),
            }
        return {
            "version": CALIBRATION_VERSION,
            "model_snapshot": snapshot,
            "scale_formula": "amax * 1.25 / 127",
            "frozen": True,
            "layers": layers,
        }

    def flush(self, path_value: str, model_path: Any) -> str:
        """Atomically write the frozen calibration document and return its SHA256."""
        document = self.build_document(model_path)
        payload = json.dumps(document, sort_keys=True, indent=2) + "\n"
        path = Path(path_value)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(payload)
        os.replace(tmp, path)
        return hashlib.sha256(payload.encode()).hexdigest()


_COLLECTOR = NativeC8CalibrationCollector()


def get_calibration_collector() -> NativeC8CalibrationCollector:
    return _COLLECTOR


def _parse_layer_specs(values: list[str]) -> dict[str, tuple[int, int]]:
    layers: dict[str, tuple[int, int]] = {}
    for value in values:
        parts = value.split(":")
        if len(parts) != 3:
            raise ValueError(f"Expected layer:kv_heads:head_size, got {value!r}")
        layers[parts[0]] = (int(parts[1]), int(parts[2]))
    return layers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a frozen native INT8 ND calibration document."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--file", required=True)
    validate.add_argument("--model", required=True)
    validate.add_argument(
        "--layer",
        action="append",
        required=True,
        help="Expected mixed-KV layer as name:kv_heads:head_size; repeat per layer.",
    )
    validate.add_argument(
        "--holdout-file",
        help="Second frozen capture from a held-out prompt set for saturation validation.",
    )
    validate.add_argument(
        "--max-saturation",
        type=float,
        default=0.05,
        help="Maximum allowed fraction of saturated channels per layer and K/V (default 0.05).",
    )
    args = parser.parse_args(argv)
    layers = _parse_layer_specs(args.layer)
    data, reason = validate_calibration_file(args.file, args.model, layers)
    result = {
        "ok": reason is None,
        "reason": reason,
        "layers": sorted(layers),
        "model_snapshot": model_snapshot_identity(args.model),
    }
    if data is not None:
        result["calibration_layers"] = sorted((data.get("layers") or {}).keys())
        result["sha256"] = hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    if data is not None and args.holdout_file:
        holdout, holdout_reason = load_calibration_document(args.holdout_file)
        if holdout is None:
            reason = holdout_reason
        else:
            report, reason = evaluate_holdout_calibration(data, holdout, args.model, layers)
            if report is not None:
                result["holdout"] = report
                if report["max_saturation_rate"] > args.max_saturation:
                    reason = "holdout_saturation_exceeded"
        result["ok"] = reason is None
        result["reason"] = reason
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
