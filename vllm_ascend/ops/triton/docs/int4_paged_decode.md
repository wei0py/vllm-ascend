# int4_paged_decode

## Description

- **Function**: Fused single-token decode attention over MixKV INT4 pages. The operator unpacks nibble-packed K/V tiles on chip, applies the stored FP32 scales, and writes BF16 attention output. It does not restore the full history to BF16 TND or write that history back to HBM.
- **Formula**:
    - Packing matches MixKV: even head dimensions occupy the low nibble, odd dimensions occupy the high nibble. Signed decode is `(nibble ^ 8) - 8`.
    - Each token and KV head stores `scale = max(max(abs(x)) / 7, tiny_fp32)`. Restore is `fp32(code) * scale`.
    - Decode attention is grouped-query softmax: `softmax((Q K^T) / sqrt(dim)) V`.
- **Algorithm flow** (processed row by row, independently):
  1. Launch one program per KV head, striding across vector cores.
  2. Load the GQA group of BF16 query rows and the request sequence length.
  3. Walk the KV history in 16-token tiles. For each tile, resolve pages through the block table and unpack INT4 K once.
  4. Score the GQA group against that K tile with `tl.dot`, padding the group to 16 rows, and update online-softmax statistics.
  5. Unpack the matching INT4 V tile once, accumulate PV with `tl.dot`, then normalize and store BF16 output.
- **Supported modes**: Atlas A2 and Atlas A3. Hardware verification is pending. The current MixKV INT4 gather-plus-FIA path remains the production fallback. The fused kernel is frozen as a speed path. Quality work uses group-32 scales; the engine page layout still stores one scale per token and KV head.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `query` | Input | Decode queries, one row per request | BF16 | `[batch, q_heads, dim]` |
| `key_cache` | Input | INT4 K pages in BF16-allocated MixKV rows | BF16 allocation | `[pages, block, kv_heads, dim]` |
| `value_cache` | Input | INT4 V pages in the same layout as `key_cache` | BF16 allocation | `[pages, block, kv_heads, dim]` |
| `block_table` | Input | Physical page IDs | int32 or int64 | `[batch, max_pages]`, contiguous inner axis |
| `seq_lens` | Input | Visible KV length per request | int32 or int64 | `[batch]` |
| `softmax_scale` | Attribute | Score scale, default `dim ** -0.5` | float | scalar |
| Return value | Output | Decode attention output | BF16 | `[batch, q_heads, dim]` |

INT4 payload occupies the first `dim / 2` bytes of each BF16 row. The FP32 scale sits at bytes `[dim:dim+4]`.

## Constraints

- Head size must be 64, 128 or 256. Page size must be divisible by 16. The prototype walks 128-token pages directly and walks 640-token hybrid pages as 16-token tiles.
- Query heads must be a multiple of KV heads. The last dimension of query and caches must be contiguous.
- Each request must have a positive sequence length that fits in the block table.
- CPU and Triton-less environments use the FP32 reference `int4_paged_decode_attention`. The fused kernel is not wired into the engine in this change.
- Graph capture is not supported. First-use JIT compilation must be excluded from timing.

## Origin and Differences

- **Origin**: Developed from the MixKV INT4 packing contract in `vllm_ascend/attention/mixed_kv.py` and the Triton restore path in `vllm_ascend/ops/triton/mixed_kv_decode.py`.
- **Differences**:
    - The existing INT4 path gathers and dequantizes history into BF16 TND, then calls FIA. This operator keeps restore on chip and fuses QK, softmax and PV.
    - NPU adaptation uses Triton-Ascend vector tiles rather than a Cube matmul. Accuracy and speed on 910B are pending.

## Test Cases

CPU unit tests cover pack/unpack, the reference oracle, the probe dry-run, and a mocked kernel launch:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/triton/test_int4_paged_decode.py
python benchmarks/paged_int4_decode.py --dry-run
```

The standalone 910B probe compares native BF16 FIA, the current INT4 gather-plus-FIA path, and this fused operator. The two CPU oracles are checked with BF16 attention tolerance `rtol=0.02, atol=0.02`, because long contexts can differ by about one BF16 ulp after the final cast:

```bash
python benchmarks/paged_int4_decode.py --check-only
python benchmarks/paged_int4_decode.py
```

Single-card accuracy against the CPU reference, when an NPU is available:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_int4_paged_decode.py
```
