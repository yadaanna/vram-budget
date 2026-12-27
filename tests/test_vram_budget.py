import json
import math

import pytest

from vram_budget.calc import (
    GIB,
    activation_bytes,
    estimate,
    fit_gpus,
    kv_cache_bytes,
    weight_bytes,
)
from vram_budget.cli import main


def test_weight_bytes_fp16_and_fp8():
    assert weight_bytes(7_000_000_000, "fp16") == 14_000_000_000
    assert weight_bytes(7_000_000_000, "bf16") == 14_000_000_000
    assert weight_bytes(7_000_000_000, "fp8") == 7_000_000_000
    assert weight_bytes(7_000_000_000, "int4") == 3_500_000_000
    assert weight_bytes(1_000_000_000, "fp32") == 4_000_000_000


def test_gguf_bpw():
    # 4.5 bits per weight => 4.5/8 bytes
    assert weight_bytes(8_000_000_000, "gguf", bpw=4.5) == 8_000_000_000 * 4.5 / 8
    with pytest.raises(ValueError):
        weight_bytes(1, "gguf")
    with pytest.raises(ValueError):
        weight_bytes(1, "fp16", bpw=4)


def test_gqa_kv_cache_exact():
    # 2 * 32 layers * 8 kv heads * 128 dim * 4096 seq * 1 batch * 2 bytes = 512 MiB
    got = kv_cache_bytes(
        layers=32,
        seq_len=4096,
        batch_size=1,
        dtype="fp16",
        attention="gqa",
        num_kv_heads=8,
        head_dim=128,
    )
    assert got == 512 * 1024 ** 2


def test_kv_scales_with_batch_and_context():
    base = kv_cache_bytes(
        layers=2, seq_len=100, batch_size=1, num_kv_heads=4, head_dim=64, attention="mha"
    )
    doubled = kv_cache_bytes(
        layers=2, seq_len=200, batch_size=2, num_kv_heads=4, head_dim=64, attention="mqa"
    )
    assert doubled == base * 4


def test_mla_compressed_cache():
    # layers * seq * batch * (rank + rope) * bytes; no factor of 2
    got = kv_cache_bytes(
        layers=61,
        seq_len=4096,
        batch_size=1,
        dtype="fp16",
        attention="mla",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    assert got == 61 * 4096 * (512 + 64) * 2


def test_activation_heuristic():
    got = activation_bytes(batch_size=1, seq_len=1024, hidden_size=4096, dtype="fp16", factor=2)
    assert got == 2 * 1 * 1024 * 4096 * 2


def test_moe_uses_stored_parameters():
    dense = estimate(
        parameters=35_000_000_000,
        weight_dtype="fp8",
        layers=48,
        seq_len=1024,
        batch_size=1,
        hidden_size=2048,
        num_kv_heads=4,
        head_dim=128,
        architecture="moe",
    )
    assert dense.weights == 35_000_000_000
    assert dense.total == dense.weights + dense.kv_cache + dense.activations + dense.overhead


def test_gpu_fit_boundaries():
    rows = {row["id"]: row for row in fit_gpus(40 * GIB)}
    assert rows["rtx-5090-32gb"]["fits"] is False
    assert rows["a100-80gb"]["fits"] is True
    assert rows["rtx-pro-6000-96gb"]["fits"] is True
    assert rows["h200-141gb"]["capacity_bytes"] == 141 * GIB
    assert rows["b200-192gb"]["capacity_bytes"] == 192 * GIB
    exact = {row["id"]: row for row in fit_gpus(32 * GIB)}
    assert exact["rtx-5090-32gb"]["fits"] is True


def test_cli_estimate_json(capsys):
    code = main([
        "estimate",
        "--params", "7e9",
        "--dtype", "fp16",
        "--layers", "32",
        "--seq", "4096",
        "--batch", "1",
        "--hidden", "4096",
        "--kv-heads", "8",
        "--head-dim", "128",
        "--json",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["weights_bytes"] == 14_000_000_000
    assert payload["kv_cache_bytes"] == 512 * 1024 ** 2
    assert math.isclose(payload["total_bytes"], payload["weights_bytes"] + payload["kv_cache_bytes"] + payload["activation_bytes"])
    names = [row["name"] for row in payload["gpus"]]
    assert "RTX PRO 6000 96GB" in names
    assert "H100 80GB" in names


def test_cli_rejects_bad_dtype(capsys):
    code = main([
        "estimate", "--params", "1e9", "--dtype", "gguf",
        "--layers", "1", "--seq", "1", "--hidden", "1",
        "--kv-heads", "1", "--head-dim", "1",
    ])
    assert code == 2
    assert "bpw" in capsys.readouterr().err
