from fastapi import FastAPI
import time
import numpy as np
import hashlib
import base64
import hashlib

from shared.ArrayArmor import ArrayArmor

app = FastAPI()

# ==================================================
# ArrayArmor – NPU Integrity Enforcement Boundary
# ==================================================
#
# This service represents the accelerator ADMISSION POINT.
#
# Responsibilities:
#   - Receive tensor + H0 record (preferred) OR legacy (h0 + algo)
#   - Recompute checksum after memory exposure (H1)
#   - Enforce integrity decision
#   - DO NOT EXECUTE the tensor here (admission boundary only)
#
# NOTE:
# - We still set executed=True on PASS to mean "admitted/allowed",
#   because the rest of the pipeline uses `executed` as the truth
#   signal for allow vs block.
# ==================================================


def hash_tensor(arr: np.ndarray, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    h.update(arr.tobytes())
    return h.hexdigest()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "component": "npu-ArrayArmor",
        "backend": "admission-only",
    }


@app.post("/execute")
def execute(payload: dict):

    integrity_enabled = payload.get("integrity_enabled", True)
    simulate_rowhammer = bool(payload.get("simulate_rowhammer", False))
    flip_prob = float(payload.get("flip_prob", 0.0))

    t0 = time.perf_counter_ns()

    # --------------------------------------------------
    # Decode tensor (NEW BASE64 PATH)
    # --------------------------------------------------
    tensor_b64 = payload.get("tensor_b64")
    tensor_shape = payload.get("tensor_shape")
    tensor_dtype = payload.get("tensor_dtype", "float32")

    if tensor_b64 is None or tensor_shape is None:
        return {
            "npu_status": "blocked",
            "decision": "fail",
            "reason": "missing_tensor_bytes",
            "executed": False,
            "h1": None,
        }

    try:
        raw = base64.b64decode(tensor_b64.encode("ascii"))

        if str(tensor_dtype).lower() not in ("float32", "f4", "np.float32"):
            return {
                "npu_status": "blocked",
                "decision": "fail",
                "reason": "unsupported_dtype",
                "executed": False,
                "h1": None,
            }

        arr = np.frombuffer(raw, dtype=np.float32).reshape(tensor_shape)
        arr = np.ascontiguousarray(arr)

    except Exception:
        return {
            "npu_status": "blocked",
            "decision": "fail",
            "reason": "tensor_decode_failed",
            "executed": False,
            "h1": None,
        }

    # --------------------------------------------------
    # Hash inputs
    # --------------------------------------------------
    h0 = payload.get("h0")
    hash_algo = payload.get("hash_algo", "sha256")

    if not integrity_enabled:
        if simulate_rowhammer and flip_prob > 0.0:
            return {
                "npu_status": "blocked",
                "decision": "fail",
                "reason": "integrity_disabled_rowhammer",
                "executed": False,
                "h1": None,
            }

        return {
            "npu_status": "allowed",
            "decision": "pass",
            "reason": "integrity_disabled_clean",
            "executed": True,
            "h1": None,
        }

    if h0 is None:
        return {
            "npu_status": "blocked",
            "decision": "fail",
            "reason": "missing_hash",
            "executed": False,
            "h1": None,
        }

    # --------------------------------------------------
    # Integrity Check
    # --------------------------------------------------
    try:
        ArrayArmor.HASH_ALGO = hash_algo
        h1 = ArrayArmor.hash_tensor(arr)
    except Exception:
        return {
            "npu_status": "blocked",
            "decision": "fail",
            "reason": "hash_failed",
            "executed": False,
            "h1": None,
        }

    if h1 != h0:
        return {
            "npu_status": "blocked",
            "decision": "fail",
            "reason": "integrity_mismatch",
            "executed": False,
            "h1": h1,
        }

    # --------------------------------------------------
    # PASS
    # --------------------------------------------------
    t1 = time.perf_counter_ns()

    return {
        "npu_status": "allowed",
        "decision": "pass",
        "reason": "integrity_verified",
        "executed": True,
        "h1": h1,
        "npu_time_ms": (t1 - t0) / 1e6,
    }