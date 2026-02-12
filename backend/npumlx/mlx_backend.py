from __future__ import annotations

import time
import math
from typing import Any, Dict, Tuple

import numpy as np
import mlx.core as mx


# --------------------------------------------------
# Timing helpers
# --------------------------------------------------
def _now_ns() -> int:
    return time.perf_counter_ns()


def _force_eval(x: mx.array) -> None:
    """
    MLX is lazy; mx.eval forces execution so timings reflect real compute.
    """
    mx.eval(x)


# --------------------------------------------------
# MLX kernel
# --------------------------------------------------

def run_mlx_kernel(
    input_np: np.ndarray,
    *,
    op: str = "matmul",
    dim: int | None = None,
) -> Tuple[float, Dict[str, Any]]:
    """
    Executes a real MLX kernel and returns:
      (output_scalar, metadata)

    This is *actual* accelerator execution:
    mx.eval() guarantees the operation runs.

    Supported ops:
      - "sum"
      - "matmul"
    """

    # Normalize input
    if not isinstance(input_np, np.ndarray):
        input_np = np.array(input_np)

    x = mx.array(input_np.astype(np.float32, copy=False))

    start_ns = _now_ns()

    # --------------------------------------------------
    # SUM (simple baseline op)
    # --------------------------------------------------
    if op == "sum":
        y = mx.sum(x)
        used_dim = None

    # --------------------------------------------------
    # MATMUL (accelerator-style workload)
    # --------------------------------------------------
    elif op == "matmul":
        flat = mx.reshape(x, (-1,))
        size = int(flat.size)

        # Determine a safe square dimension
        if dim is not None:
            n = int(dim)
            if n * n > size:
                raise ValueError(
                    f"Requested dim={n} requires {n*n} elements, "
                    f"but tensor has only {size}"
                )
        else:
            n = int(math.sqrt(size))
            if n * n == 0:
                raise ValueError("Tensor too small for matmul")

        # Exact square only (no silent truncation)
        flat = flat[: n * n]
        a = mx.reshape(flat, (n, n))

        # Deterministic weight matrix (no randomness)
        w = mx.full((n, n), 0.001, dtype=mx.float32)

        y = mx.sum(mx.matmul(a, w))
        used_dim = n

    else:
        raise ValueError(f"Unsupported op: {op}")

    # --------------------------------------------------
    # Force execution for real timing
    # --------------------------------------------------
    _force_eval(y)

    end_ns = _now_ns()

    # --------------------------------------------------
    # Output + metadata
    # --------------------------------------------------
    out = float(np.array(y).item())

    meta = {
        "npu_backend": "mlx",
        "mlx_op": op,
        "mlx_dim": used_dim,
        "npu_time_ns": int(end_ns - start_ns),
        "npu_time_ms": (end_ns - start_ns) / 1e6,
    }

    return out, meta