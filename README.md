# vram-budget

Zero-dependency Python CLI and library for estimating LLM weights, KV-cache, and activation VRAM across Dense and MoE architectures.

## What it computes

- **Weights**: stored parameter count times bytes per parameter for FP32, FP16, BF16, FP8, INT8, INT4, or a GGUF bits-per-weight value. For MoE, pass the **total stored** parameter count, not the active count. Every expert is resident in memory.
- **KV cache**:
  - GQA / MHA / MQA: `2 * layers * kv_heads * head_dim * seq_len * batch * bytes`
  - MLA compressed cache: `layers * seq_len * batch * (kv_lora_rank + qk_rope_head_dim) * bytes`
- **Activations**: a documented heuristic, `factor * batch * seq_len * hidden * bytes`, default `factor=2`. This is not an allocator trace.
- **GPU fit**: compares the total against nominal capacities of RTX 5090 32GB, RTX PRO 6000 96GB, A100 80GB, H100 80GB, H200 141GB, and B200 192GB. Capacities are `GiB * 1024**3`. Real free memory is lower after driver reservations.

## Install

```bash
pip install .
```

## CLI

```bash
vram-budget gpus
vram-budget estimate --params 35e9 --dtype fp8 --arch moe --layers 48 --seq 32768 --batch 1 --hidden 2048 --kv-heads 4 --head-dim 128
```

The parameter counts above are an example shape for the calculator, not a claim about a specific published model.

Output from running that estimate locally:

```
architecture   moe
weights        32.60 GiB
kv cache       3.00 GiB
activations    128.00 MiB  (heuristic)
overhead       0.00 MiB
total          35.72 GiB
gpu fit
  RTX 5090 32GB          does not fit  headroom -3.72 GiB
  RTX PRO 6000 96GB      fits          headroom 60.28 GiB
  A100 80GB              fits          headroom 44.28 GiB
  H100 80GB              fits          headroom 44.28 GiB
  H200 141GB             fits          headroom 105.28 GiB
  B200 192GB             fits          headroom 156.28 GiB
```

## Library

```python
from vram_budget import estimate, weight_bytes, kv_cache_bytes

print(weight_bytes(7_000_000_000, "fp16"))
print(kv_cache_bytes(layers=32, seq_len=4096, batch_size=1, num_kv_heads=8, head_dim=128))
```

## Tests

```bash
python -m pytest
```

## License

MIT
