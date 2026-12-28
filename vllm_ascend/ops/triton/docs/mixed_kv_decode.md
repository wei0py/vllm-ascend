# Fixed-page MixKV decode preparation

## Description

- **Function**. Gather fixed-page K/V directly into contiguous BF16 TND tensors for FIA after reference-layout cache writes.
- **Formula**. For each quantized token and head, use `scale = max(max(abs(x)) / qmax, tiny_fp32)` and `q = clamp(round_even(x / scale), -qmax, qmax)`. The signed limits are 127 for INT8 and 7 for INT4. Restore as `bf16(fp32(q) * scale)`.
- **Algorithm**. Write the new rows through PyTorch cache views, batching the quantization arithmetic for K and V. The gather kernel takes typed BF16, INT8 and FP32 pointers, walks one page-aligned tile at a time, and writes each segment directly in the reference FIA's batch order. The gather leaves the cache untouched.
- **Target devices**. Ascend A2 and A3. Hardware verification is pending.

## Parameters

| Parameter | Direction | Description | Type and layout |
| --- | --- | --- | --- |
| `caches` | Input | Existing fixed-page K and V | BF16 allocation, logical `[pages, block_size, heads, dim]` with ND or HND strides |
| `quantized_views` | Input | Byte and scale views over K and V | INT8 payloads, FP32 scales |
| `table` | Input | Block IDs | `int32` or `int64`, contiguous inner axis |
| `descriptors` | Input | Request index, tile position, length, destination, format | Contiguous `int32[N, 5]` |
| `kv_tokens` | Attribute | Visible token count | Python integer |
| Return value | Output | K and V for FIA | Contiguous BF16 TND |

## Constraints

Eager single-token decode, full causal attention, fixed pages, head dimension 64, 128 or 256, and page size divisible by 16. The resident format must be stable for the step. Page placement, INT4 nibble order and scale offsets match the fixed-page reference. Runtime heads and context lengths share the same kernels for a given layout. First-use JIT compilation must be excluded from timing.

## Origin and differences

The read-only operator preserves the existing fixed-page MixKV byte layout. It combines page addressing, typed payload and scale reads, unpacking and dequantization in one launch, and removes the dense history concatenation. Packed pages, prefill and resident conversion continue through their existing implementations.

## Paged QDQ control

`quantize_dequantize_kv(key, value, row_formats)` takes BF16 current K/V rows and a contiguous int32 precision code per token. It returns contiguous BF16 current K/V with the same symmetric INT8/INT4 quantization applied, leaving BF16 rows unchanged. It handles both prefill and decode rows with head sizes 64, 128 and 256. Native cache writes and attention then use regular BF16 pages. This path measures the cost of repeated KV restoration while keeping the quantized values. Its page footprint is the BF16 footprint.

## Test cases

```sh
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py
```

The operator test compares full cache bytes and gathered tensors against the reference across a 640-token page boundary, nonzero storage offsets, mixed formats, half-way rounding and a zero row in ND and HND layouts. The engine smoke checks both K and V bit for bit before FIA in every layer of the same three-format decode forward. A mismatch stops the check before attention consumes the tensors.

For the paged QDQ control, run the same file with `-k fused_qdq` to check strided inputs, format ordering, tie rounding and zero handling against the reference. The engine smoke's `--paged-qdq` option checks the fused write preparation and native paging path in the same three-format decode forward.
