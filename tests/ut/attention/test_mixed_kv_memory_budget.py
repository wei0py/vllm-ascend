# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm_ascend.core import mixed_kv_memory_budget as budget


def test_qwen35_27b_geometry_matches_official_config():
    geometry = budget.qwen35_27b_geometry()
    assert geometry.total_layers == 64
    assert geometry.full_attention_layers == 16
    assert geometry.linear_attention_layers == 48
    assert geometry.num_attention_heads == 24
    assert geometry.num_key_value_heads == 4
    assert geometry.head_size == 256


def test_tp_head_sharding_and_replication():
    assert budget.local_heads(2, 24, 4) == (12, 2, False)
    assert budget.local_heads(4, 24, 4) == (6, 1, False)
    assert budget.local_heads(8, 24, 4) == (3, 1, True)
    with pytest.raises(ValueError):
        budget.local_heads(3, 24, 4)
    with pytest.raises(ValueError):
        budget.local_heads(16, 24, 4)


def test_27b_budget_matches_documented_table():
    tp2 = budget.estimate_qwen35_27b_budget(2)
    assert tp2.resident_tokens == 262144
    assert tp2.local_q_heads == 12 and tp2.local_kv_heads == 2
    assert tp2.weight_gib == pytest.approx(25.8734631, abs=1e-6)
    assert tp2.kv_bf16_gib == pytest.approx(8.0)
    assert tp2.kv_int8_gib == pytest.approx(4.0)
    assert tp2.kv_fixed_dual_gib == pytest.approx(12.0)
    assert tp2.total_bf16_gib == pytest.approx(33.8734631, abs=1e-6)
    assert tp2.total_int8_gib == pytest.approx(29.8734631, abs=1e-6)
    assert tp2.total_fixed_dual_gib == pytest.approx(37.8734631, abs=1e-6)
    assert tp2.headroom_bf16_gib < 0
    assert tp2.headroom_int8_gib == pytest.approx(2.1265369, abs=1e-6)
    assert tp2.headroom_fixed_dual_gib < 0
    assert tp2.d1_prefill_peak_gib == pytest.approx(12.0)
    assert tp2.d1_fallback_reserve_gib == pytest.approx(4.0)
    assert tp2.total_d1_int8_with_fallback_gib == pytest.approx(33.8734631, abs=1e-6)

    tp4 = budget.estimate_qwen35_27b_budget(4)
    assert tp4.local_q_heads == 6 and tp4.local_kv_heads == 1
    assert tp4.weight_gib == pytest.approx(12.9367316, abs=1e-6)
    assert tp4.kv_bf16_gib == pytest.approx(4.0)
    assert tp4.kv_int8_gib == pytest.approx(2.0)
    assert tp4.total_bf16_gib == pytest.approx(16.9367316, abs=1e-6)
    assert tp4.total_int8_gib == pytest.approx(14.9367316, abs=1e-6)
    assert tp4.total_fixed_dual_gib == pytest.approx(18.9367316, abs=1e-6)
    assert tp4.headroom_bf16_gib == pytest.approx(15.0632684, abs=1e-6)

    tp8 = budget.estimate_qwen35_27b_budget(8)
    assert tp8.local_q_heads == 3 and tp8.local_kv_heads == 1 and tp8.kv_heads_replicated
    assert tp8.weight_gib == pytest.approx(6.4683658, abs=1e-6)
    assert tp8.kv_bf16_gib == pytest.approx(4.0)
    assert tp8.total_bf16_gib == pytest.approx(10.4683658, abs=1e-6)


def test_27b_capacity_limits_and_smaller_loads():
    tp2 = budget.estimate_qwen35_27b_budget(2)
    assert tp2.max_tokens_bf16 == 200_754
    assert tp2.max_tokens_int8 == 401_508
    assert tp2.max_tokens_fixed_dual == 133_836
    assert tp2.max_tokens_d1_int8_with_fallback == tp2.max_tokens_bf16

    tp4 = budget.estimate_qwen35_27b_budget(4)
    assert tp4.max_tokens_bf16 == 1_249_330
    assert tp4.max_tokens_int8 == 2_498_660
    assert tp4.max_tokens_fixed_dual == 832_886
    assert tp4.max_tokens_d1_int8_with_fallback == tp4.max_tokens_bf16

    # TP2 fits 8 requests x 16k BF16 payload vs the 16-request table, but the
    # total still needs runtime headroom for HCCL, graph, scales and GDN state.
    modest = budget.estimate_qwen35_27b_budget(2, num_requests=8)
    assert modest.kv_bf16_gib == pytest.approx(4.0)
    assert modest.headroom_bf16_gib == pytest.approx(2.1265369, abs=1e-6)


def test_config_parser_accepts_text_config_and_markdown(capsys):
    config = {
        "text_config": {
            "num_hidden_layers": 64,
            "full_attention_interval": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
        }
    }
    geometry = budget.geometry_from_config(config)
    assert geometry.full_attention_layers == 16
    assert budget.main(["--tp", "4", "--max-tokens", "16384", "--num-requests", "16"]) == 0
    output = capsys.readouterr().out
    assert "| 4 | 6/1 | 12.94 | 4 | 2 | 6 |" in output
