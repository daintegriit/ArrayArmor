from fastapi import FastAPI
import numpy as np
import random
import math
import base64


# ==================================================
# Memory Service – Untrusted Memory / DMA Window
# ==================================================
#
# GUARANTEES:
# - Memory performs NO hashing
# - Memory performs NO integrity validation
# - Memory performs NO trust decisions
#
# Models an untrusted DMA / memory window that:
#   1. Receives tensors from the CPU
#   2. May silently corrupt them (RowHammer simulation)
#   3. Returns the resulting tensor verbatim
#
# Integrity is enforced ONLY by the NPU boundary.
# ==================================================

app = FastAPI()


# --------------------------------------------------
# Utility: RowHammer-style fault injection
# --------------------------------------------------
def rowhammer_flip(arr: np.ndarray, flip_prob: float) -> np.ndarray:
    """
    Real bit-level corruption over raw tensor memory.
    """

    # Work on a copy
    arr = arr.copy()

    # View raw memory as bytes
    byte_view = arr.view(np.uint8).reshape(-1)

    total_bytes = byte_view.size

    # Number of bit flips
    num_flips = max(1, int(total_bytes * flip_prob))

    for _ in range(num_flips):
        byte_idx = random.randrange(total_bytes)
        bit_idx = random.randrange(8)

        byte_view[byte_idx] ^= (1 << bit_idx)

    return byte_view.view(arr.dtype).reshape(arr.shape)

# --------------------------------------------------
# Health check
# --------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "component": "memory"}


# --------------------------------------------------
# Core memory endpoint (MATCHES CPU EXPECTATION)
# --------------------------------------------------
@app.post("/validate")
def memory_stage(payload: dict):
    if "tensor" not in payload:
        return {"status": "rejected", "reason": "missing_tensor"}

    arr = np.array(payload["tensor"], dtype=np.float32)
    arr = np.ascontiguousarray(arr)

    if arr.size == 0:
        return {"status": "rejected", "reason": "empty_tensor"}

    simulate_rowhammer = bool(payload.get("simulate_rowhammer", False))
    flip_prob = float(payload.get("flip_prob", 0.0))

    if simulate_rowhammer:
        arr = rowhammer_flip(arr, flip_prob)  # FULL IEEE flips allowed

    raw = arr.tobytes(order="C")
    b64 = base64.b64encode(raw).decode("ascii")

    return {
        "memory_status": "ok",
        "rowhammer_applied": simulate_rowhammer,
        "flip_probability": flip_prob if simulate_rowhammer else 0.0,

        # ✅ Transport-safe tensor (preserves NaN/Inf exactly)
        "tensor_after_memory_b64": b64,
        "tensor_dtype": "float32",
        "tensor_shape": list(arr.shape),

        # passthrough
        "h0": payload.get("h0"),
        "hash_algo": payload.get("hash_algo"),
    }