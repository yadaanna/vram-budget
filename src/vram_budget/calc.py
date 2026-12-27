"""VRAM estimates for LLM weights, KV cache, and a simple activation term."""

from __future__ import annotations

from dataclasses import dataclass

GIB = 1024 ** 3

# Bytes per stored parameter. GGUF is specified separately as bits per weight.
DTYPE_BYTES = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}

# Nominal marketed capacity, stored as GiB * 1024**3.
# Real free memory is lower after driver and display reservations.
GPUS = {
    "rtx-5090-32gb": ("RTX 5090 32GB", 32),
    "rtx-pro-6000-96gb": ("RTX PRO 6000 96GB", 96),
    "a100-80gb": ("A100 80GB", 80),
    "h100-80gb": ("H100 80GB", 80),
    "h200-141gb": ("H200 141GB", 141),
    "b200-192gb": ("B200 192GB", 192),
}


def bytes_per_weight(dtype: str, bpw: float | None = None) -> float:
    key = dtype.lower()
    if key == "gguf":
        if bpw is None or bpw <= 0:
            raise ValueError("GGUF requires a positive --bpw (bits per weight)")
        return bpw / 8.0
    if key not in DTYPE_BYTES:
        known = ", ".join(sorted(DTYPE_BYTES) + ["gguf"])
        raise ValueError(f"unknown dtype {dtype!r}; expected one of: {known}")
    if bpw is not None:
        raise ValueError("--bpw is only valid with dtype gguf")
    return DTYPE_BYTES[key]


def weight_bytes(parameters: float, dtype: str, bpw: float | None = None) -> float:
    """Stored weight bytes. For MoE, pass the total stored parameter count."""
    if parameters < 0:
        raise ValueError("parameters must be >= 0")
    return parameters * bytes_per_weight(dtype, bpw)


def kv_cache_bytes(
    *,
    layers: int,
    seq_len: int,
    batch_size: int,
    dtype: str = "fp16",
    bpw: float | None = None,
    attention: str = "gqa",
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    kv_lora_rank: int | None = None,
    qk_rope_head_dim: int | None = None,
) -> float:
    """KV-cache bytes.

    GQA/MHA/MQA: 2 * layers * kv_heads * head_dim * seq_len * batch * bytes.
    The leading 2 is K and V. MHA is GQA with kv_heads == query heads;
    MQA is GQA with kv_heads == 1.

    MLA (compressed cache): layers * seq_len * batch * (kv_lora_rank + qk_rope_head_dim) * bytes.
    K and V share the latent, so there is no leading 2. This is the compressed
    cache, not a decompressed per-head K/V cache.
    """
    if min(layers, seq_len, batch_size) < 0:
        raise ValueError("layers, seq_len, and batch_size must be >= 0")
    elem = bytes_per_weight(dtype, bpw)
    kind = attention.lower()
    if kind in {"gqa", "mha", "mqa"}:
        if num_kv_heads is None or head_dim is None:
            raise ValueError("GQA/MHA/MQA requires num_kv_heads and head_dim")
        if num_kv_heads < 0 or head_dim < 0:
            raise ValueError("num_kv_heads and head_dim must be >= 0")
        return 2 * layers * num_kv_heads * head_dim * seq_len * batch_size * elem
    if kind == "mla":
        if kv_lora_rank is None or qk_rope_head_dim is None:
            raise ValueError("MLA requires kv_lora_rank and qk_rope_head_dim")
        if kv_lora_rank < 0 or qk_rope_head_dim < 0:
            raise ValueError("kv_lora_rank and qk_rope_head_dim must be >= 0")
        return layers * seq_len * batch_size * (kv_lora_rank + qk_rope_head_dim) * elem
    raise ValueError("attention must be one of: gqa, mha, mqa, mla")


def activation_bytes(
    *,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    dtype: str = "fp16",
    bpw: float | None = None,
    factor: float = 2.0,
) -> float:
    """Rough inference activation estimate: factor * batch * seq * hidden * bytes.

    This is a heuristic, not an exact allocator trace. The default factor of 2
    covers a residual stream plus one working buffer.
    """
    if min(batch_size, seq_len, hidden_size) < 0 or factor < 0:
        raise ValueError("activation inputs must be >= 0")
    return factor * batch_size * seq_len * hidden_size * bytes_per_weight(dtype, bpw)


@dataclass(frozen=True)
class Estimate:
    weights: float
    kv_cache: float
    activations: float
    overhead: float

    @property
    def total(self) -> float:
        return self.weights + self.kv_cache + self.activations + self.overhead


def estimate(
    *,
    parameters: float,
    weight_dtype: str,
    layers: int,
    seq_len: int,
    batch_size: int,
    hidden_size: int,
    weight_bpw: float | None = None,
    kv_dtype: str = "fp16",
    kv_bpw: float | None = None,
    attention: str = "gqa",
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    kv_lora_rank: int | None = None,
    qk_rope_head_dim: int | None = None,
    activation_dtype: str | None = None,
    activation_factor: float = 2.0,
    overhead_gib: float = 0.0,
    architecture: str = "dense",
) -> Estimate:
    arch = architecture.lower()
    if arch not in {"dense", "moe"}:
        raise ValueError("architecture must be dense or moe")
    # MoE stores every expert. The caller must pass total stored parameters.
    weights = weight_bytes(parameters, weight_dtype, weight_bpw)
    kv = kv_cache_bytes(
        layers=layers,
        seq_len=seq_len,
        batch_size=batch_size,
        dtype=kv_dtype,
        bpw=kv_bpw,
        attention=attention,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    )
    act_dtype = activation_dtype or ("fp16" if weight_dtype.lower() == "gguf" else weight_dtype)
    act_bpw = None if act_dtype.lower() != "gguf" else weight_bpw
    acts = activation_bytes(
        batch_size=batch_size,
        seq_len=seq_len,
        hidden_size=hidden_size,
        dtype=act_dtype,
        bpw=act_bpw,
        factor=activation_factor,
    )
    if overhead_gib < 0:
        raise ValueError("overhead_gib must be >= 0")
    return Estimate(weights, kv, acts, overhead_gib * GIB)


def gpu_capacity_bytes(gpu_id: str) -> int:
    if gpu_id not in GPUS:
        known = ", ".join(GPUS)
        raise ValueError(f"unknown GPU {gpu_id!r}; expected one of: {known}")
    return GPUS[gpu_id][1] * GIB


def fit_gpus(total_bytes: float) -> list[dict]:
    rows = []
    for gpu_id, (label, gb) in GPUS.items():
        capacity = gb * GIB
        rows.append(
            {
                "id": gpu_id,
                "name": label,
                "capacity_bytes": capacity,
                "fits": total_bytes <= capacity,
                "headroom_bytes": capacity - total_bytes,
            }
        )
    return rows


def format_bytes(n: float) -> str:
    sign = "-" if n < 0 else ""
    n = abs(n)
    gib = n / GIB
    if gib >= 1:
        return f"{sign}{gib:.2f} GiB"
    mib = n / (1024 ** 2)
    return f"{sign}{mib:.2f} MiB"
