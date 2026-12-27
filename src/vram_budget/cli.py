"""Command-line interface for vram-budget."""

from __future__ import annotations

import argparse
import json
import sys

from .calc import GPUS, estimate, fit_gpus, format_bytes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vram-budget",
        description="Estimate LLM weight, KV-cache, and activation VRAM.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("gpus", help="List built-in GPU capacities")

    est = sub.add_parser("estimate", help="Estimate VRAM and compare GPUs")
    est.add_argument("--params", type=float, required=True, help="Stored parameter count, e.g. 35e9. For MoE use total parameters, not active parameters.")
    est.add_argument("--dtype", default="fp16", help="Weight dtype: fp32, fp16, bf16, fp8, int8, int4, gguf")
    est.add_argument("--bpw", type=float, default=None, help="Bits per weight, required for gguf")
    est.add_argument("--arch", default="dense", choices=["dense", "moe"])
    est.add_argument("--layers", type=int, required=True)
    est.add_argument("--seq", type=int, required=True, help="Context length in tokens")
    est.add_argument("--batch", type=int, default=1)
    est.add_argument("--hidden", type=int, required=True)
    est.add_argument("--attention", default="gqa", choices=["gqa", "mha", "mqa", "mla"])
    est.add_argument("--kv-heads", type=int, default=None)
    est.add_argument("--head-dim", type=int, default=None)
    est.add_argument("--kv-lora-rank", type=int, default=None)
    est.add_argument("--qk-rope-head-dim", type=int, default=None)
    est.add_argument("--kv-dtype", default="fp16")
    est.add_argument("--kv-bpw", type=float, default=None)
    est.add_argument("--activation-factor", type=float, default=2.0)
    est.add_argument("--overhead-gib", type=float, default=0.0)
    est.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "gpus":
        for gpu_id, (label, gb) in GPUS.items():
            print(f"{gpu_id}\t{label}\t{gb} GiB nominal")
        return 0

    try:
        result = estimate(
            parameters=args.params,
            weight_dtype=args.dtype,
            weight_bpw=args.bpw,
            layers=args.layers,
            seq_len=args.seq,
            batch_size=args.batch,
            hidden_size=args.hidden,
            kv_dtype=args.kv_dtype,
            kv_bpw=args.kv_bpw,
            attention=args.attention,
            num_kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            kv_lora_rank=args.kv_lora_rank,
            qk_rope_head_dim=args.qk_rope_head_dim,
            activation_factor=args.activation_factor,
            overhead_gib=args.overhead_gib,
            architecture=args.arch,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    fits = fit_gpus(result.total)
    if args.json:
        payload = {
            "architecture": args.arch,
            "weights_bytes": result.weights,
            "kv_cache_bytes": result.kv_cache,
            "activation_bytes": result.activations,
            "overhead_bytes": result.overhead,
            "total_bytes": result.total,
            "gpus": fits,
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"architecture   {args.arch}")
    print(f"weights        {format_bytes(result.weights)}")
    print(f"kv cache       {format_bytes(result.kv_cache)}")
    print(f"activations    {format_bytes(result.activations)}  (heuristic)")
    print(f"overhead       {format_bytes(result.overhead)}")
    print(f"total          {format_bytes(result.total)}")
    print("gpu fit")
    for row in fits:
        status = "fits" if row["fits"] else "does not fit"
        print(f"  {row['name']:<22} {status:<13} headroom {format_bytes(row['headroom_bytes'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
