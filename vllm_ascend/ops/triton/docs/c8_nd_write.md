# c8_nd_write

## Description

- **Function**: Quantize current BF16 K/V rows with layer-static C8 scales and scatter the INT8 codes into ND pages `[pages, block, kv_heads * head_size]`.
- **Formula**: `code = clamp(round_even(x * inv_scale + offset), -128, 127)`. The probe uses a zero offset.
- **Algorithm flow**:
  1. Launch one program per current token and KV head, striding across vector cores.
  2. Load the BF16 row, the static inverse scale and the offset.
  3. Quantize in FP32 and store the INT8 row at `slot`.
  4. Repeat the same scatter for V in the same launch.
- **Supported modes**: Atlas A2 and Atlas A3. Hardware verification is pending.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `key` / `value` | Input | Current BF16 rows | BF16 | `[tokens, kv_heads, head_size]` |
| `key_pages` / `value_pages` | Output | INT8 ND cache pages | INT8 | `[pages, block, kv_heads * head_size]` |
| `slots` | Input | Physical destinations | int32 or int64 | `[tokens]` |
| `key_inv_scale` / `value_inv_scale` | Input | Static inverse scales | BF16 or FP32 | `[kv_heads, head_size]` or a broadcast row |
| `key_offset` / `value_offset` | Input | Static offsets | BF16 or FP32 | same layout as the scales |

## Constraints

- Head size must be 64, 128 or 256. K and V pages must share one shape.
- Each current token needs one slot. The last cache dimension must be contiguous.
- CPU and Triton-less environments use `quantize_c8_rows` plus `write_c8_nd_pages`.
- Graph capture is not supported. First-use JIT compilation must be excluded from timing.

## Origin and Differences

- **Origin**: Replaces the INT8 ND probe path that quantized with PyTorch and scattered with `index_copy_`.
- **Differences**: One launch writes both K and V. The stored codes must match the reference quantizer. 910B timing is pending.

## Test Cases

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/attention/test_paged_c8.py
python benchmarks/paged_c8_decode.py --dry-run --int8-kv-layout ND
```
