"""Zero-dependency LLM VRAM estimator."""

from .calc import (
    DTYPE_BYTES,
    GPUS,
    Estimate,
    activation_bytes,
    estimate,
    fit_gpus,
    kv_cache_bytes,
    weight_bytes,
)

__all__ = [
    "DTYPE_BYTES",
    "GPUS",
    "Estimate",
    "activation_bytes",
    "estimate",
    "fit_gpus",
    "kv_cache_bytes",
    "weight_bytes",
]

__version__ = "0.1.0"
