# Fixed-page MixKV decode preparation

## Description

- **Function**. Gather fixed-page K/V directly into contiguous BF16 TND tensors for FIA, optionally writing the current K/V rows in the same launch. A write-only launch can quantize and scatter the current rows without reading history.
- **Formula**. For each quantized token and head, use `scale = max(max(abs(x)) / qmax, tiny_fp32)` and `q = clamp(round_even(x / scale), -qmax, qmax)`. The fused store uses the same division as the PyTorch reference, so the stored scale and codes stay bit-identical. The signed limits are 127 for INT8 and 7 for INT4. Restore as `bf16(fp32(q) * scale)`.
- **Algorithm**. The gather kernel takes typed BF16, INT8 and FP32 pointers and writes each page-aligned tile directly in FIA's reference batch order. With `fuse_decode_kv_write`, the last tile for each request/head excludes the new row from its history read. The same program quantizes and stores the new row at its assigned slot, then emits its BF16 reconstruction to TND directly. With the option off, the reference PyTorch stores run before the gather.
- **Target devices**. Ascend A2 and A3. Hardware verification is pending.

## Parameters

| Parameter | Direction | Description | Type and layout |
| --- | --- | --- | --- |
| `caches` | Input | Existing fixed-page K and V | BF16 allocation, logical `[pages, block_size, heads, dim]` with ND or HND strides |
| `quantized_views` | Input | Byte and scale views over K and V | INT8 payloads, FP32 scales |
| `table` | Input | Block IDs | `int32` or `int64`, contiguous inner axis |
| `descriptors` | Input | Request index, tile position, length, destination, format, and the current token's tile offset (`-1` for history tiles) | Contiguous `int32[N, 6]` |
| `kv_tokens` | Attribute | Visible token count | Python integer |
| `current_kv` | Optional input | Current K and V for the fused append | Pair of BF16 tensors, `[requests, heads, dim]` or padded along the first axis |
| `slots` | Optional input | Physical destinations in request order, supplied with `current_kv` | Contiguous int32 or int64 tensor |
| `formats` | Input | Per-request precision codes for the write-only append | Contiguous `int32[requests]` |
| Return value | Output | K and V for FIA, or reconstructed current rows from the write-only append | Contiguous BF16 TND or `[requests, heads, dim]` |

## Constraints

Eager single-token decode, full causal attention, fixed pages, head dimension 64, 128 or 256, and page size divisible by 16. History tiles are 32 tokens when the page size is divisible by 32, otherwise 16. The resident format must be stable for the step. Page placement, INT4 nibble order and scale offsets match the fixed-page reference. Runtime heads and context lengths share the same kernels for a given layout. First-use JIT compilation must be excluded from timing.

## Origin and differences

Both modes preserve the existing fixed-page MixKV byte layout. They combine page addressing, payload and scale reads, unpacking and dequantization without concatenating histories. The fused append adds a single writer per current request/head and reuses its quantization result for the attention input. This replaces the per-format write launches for eligible decode batches. `append_decode_kv` isolates that same quantize, INT4 pack and slot scatter so a probe can time write-only, gather-only and fused launches. Serving still defaults `fuse_decode_kv_write` to false. Packed pages, prefill and resident conversion use their existing implementations.

## Paged QDQ control

`quantize_dequantize_kv(key, value, row_formats)` takes BF16 current K/V rows and a contiguous int32 precision code per token. It returns contiguous BF16 current K/V with the same symmetric INT8/INT4 quantization applied, leaving BF16 rows unchanged. It handles both prefill and decode rows with head sizes 64, 128 and 256. Native cache writes and attention then use regular BF16 pages. This path measures the cost of repeated KV restoration while keeping the quantized values. Its page footprint is the BF16 footprint.

## Test cases

```sh
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mixed_kv_decode.py
```

The operator test compares full cache bytes and gathered tensors in both modes against the reference across a 640-token page boundary, nonzero storage offsets, mixed formats, half-way rounding and a zero row in ND and HND layouts. The same file also checks the write-only append against the reference store. The engine smoke checks both K and V bit for bit before FIA in every layer of the same three-format decode forward. With `--fuse-decode-kv-write`, it also checks the output of the cache write directly against the input values and reference quantizer, and requires that every layer used the fused append.

The single-card cost split is:

```sh
python benchmarks/mixed_kv_append.py --dry-run
python benchmarks/mixed_kv_append.py --check-only
python benchmarks/mixed_kv_append.py
```

For the paged QDQ control, run the same file with `-k fused_qdq` to check strided inputs, format ordering, tie rounding and zero handling against the reference. The engine smoke's `--paged-qdq` option checks the fused write preparation and native paging path in the same three-format decode forward.
