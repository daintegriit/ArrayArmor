from fastapi import FastAPI
import numpy as np
import requests
import uuid
import base64
import json
from datetime import datetime
from pathlib import Path

from shared.ArrayArmor import ArrayArmor

app = FastAPI()

MEMORY_URL = "http://memory:8021/validate"
NPU_URL = "http://npu:8022/execute"

MIN_ALLOWED = -1e6
MAX_ALLOWED = 1e6
MAX_STD = 1e5
MIN_NONZERO_RATIO = 0.0001

@app.get("/health")
def health():
    return {"status": "ok", "component": "cpu-frontend"}


# ==================================================
# SOFT / HARD REJECT (NO LOGGING — RETURNS ONLY)
# ==================================================
# NOTE: We keep our structure, but we MUST accept hash_time_s
# because our code passes it in multiple places (that was the crash).
def _soft_reject(
    experiment_id,
    timestamp,
    experiment_mode,
    tensor_state,
    fault_pattern,
    simulate_rowhammer,
    flip_prob,
    reason,
    hash_algo,
    hash_time_ns,
    hash_time_ms,
    hash_time_s=None,
):
    return {
        "cpu_status": "blocked",
        "rejection_reason": reason,
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "experiment_mode": experiment_mode,
        "tensor_state": tensor_state,
        "fault_pattern": fault_pattern,
        "rowhammer_requested": simulate_rowhammer,
        "flip_prob": flip_prob,
        "hash_algo": hash_algo,
        "hash_time_ns": hash_time_ns,
        "hash_time_ms": hash_time_ms,
        "hash_time_s": hash_time_s,
        "memory_result": None,
        "npu_result": {
            "npu_status": "skipped",
            "decision": "fail",
            "reason": reason,
            "executed": False,
        },
    }


@app.post("/process")
def process_tensor(payload: dict):
    experiment_id = str(uuid.uuid4())
    timestamp = datetime.utcnow().isoformat() + "Z"

    tensor = payload.get("tensor", [])
    simulate_rowhammer = payload.get("simulate_rowhammer", False)
    flip_prob = payload.get("flip_prob", 0.05)
    disable_integrity = payload.get("disable_integrity", False)

    experiment_mode = payload.get("experiment_mode", "unknown")
    tensor_state = payload.get("tensor_state", "unknown")
    fault_pattern = payload.get("fault_pattern", experiment_mode)

    # ---------------------------
    # Layer 1: Sanity checks
    # ---------------------------
    try:
        arr = np.array(tensor, dtype=np.float32)
    except Exception:
        resp = _soft_reject(
            experiment_id, timestamp,
            experiment_mode, tensor_state,
            fault_pattern, simulate_rowhammer, flip_prob,
            "tensor_cast_failed",
            tensor, None, None, None, None, None
        )
        return resp

    # ---------------------------
    # Layer ArrayArmor (H0)
    # ---------------------------
    h0 = None
    hash_algo = None
    hash_time_ns = None
    hash_time_ms = None
    hash_time_s = None

    if not disable_integrity:
        record = ArrayArmor.integrity_record(arr)
        h0 = record["tensor_hash"]
        hash_algo = record["hash_algo"]
        hash_time_ns = record["hash_time_ns"]
        hash_time_ms = record["hash_time_ms"]
        hash_time_s = record.get("hash_time_s")

    # ---------------------------
    # Layer 3: Memory
    # ---------------------------
    # IMPORTANT: keep our fields exactly, but request base64 transport
    # so IEEE NaN/Inf bytes do not break JSON.
    memory_payload = {
        "tensor": arr.tolist(),
        "simulate_rowhammer": simulate_rowhammer,
        "flip_prob": flip_prob,
        "experiment_mode": experiment_mode,
        "tensor_state": tensor_state,
        "fault_pattern": fault_pattern,
        "h0": h0,
        "hash_algo": hash_algo,

        # NEW (non-breaking): ask memory to return raw bytes in base64
        "return_b64": True,
    }

    try:
        mem_resp = requests.post(MEMORY_URL, json=memory_payload, timeout=5)
        mem_resp.raise_for_status()
        memory_result = mem_resp.json()
    except Exception:
        resp = _soft_reject(
            experiment_id, timestamp,
            experiment_mode, tensor_state,
            fault_pattern, simulate_rowhammer, flip_prob,
            "memory_unreachable",
            tensor, h0, hash_algo, hash_time_ns, hash_time_ms, hash_time_s
        )
        return resp

    # ---------------------------
    # Extract tensor after memory
    # Supports:
    #   (A) b64 transport: tensor_after_memory_b64 + tensor_shape
    #   (B) legacy list: tensor_after_memory
    # ---------------------------
    tensor_after_memory = None

    b64 = memory_result.get("tensor_after_memory_b64")
    shape = memory_result.get("tensor_shape")
    dtype = memory_result.get("tensor_dtype", "float32")

    if b64 is not None and shape is not None:
        # decode raw IEEE bytes
        try:
            raw = base64.b64decode(b64.encode("ascii"))

            # only float32 is expected here because CPU sends float32
            # keeping dtype field for forward-compatibility
            if str(dtype).lower() not in ("float32", "f4", "np.float32"):
                # we can still fail safely without crashing
                resp = _soft_reject(
                    experiment_id, timestamp,
                    experiment_mode, tensor_state,
                    fault_pattern, simulate_rowhammer, flip_prob,
                    "memory_unsupported_dtype",
                    tensor, h0, hash_algo, hash_time_ns, hash_time_ms, hash_time_s
                )
                return resp

            arr_mem = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            tensor_after_memory = arr_mem.tolist()
        except Exception:
            resp = _soft_reject(
                experiment_id, timestamp,
                experiment_mode, tensor_state,
                fault_pattern, simulate_rowhammer, flip_prob,
                "memory_decode_failed",
                tensor, h0, hash_algo, hash_time_ns, hash_time_ms, hash_time_s
            )
            return resp
    else:
        # fallback legacy path
        tensor_after_memory = memory_result.get("tensor_after_memory")

    if tensor_after_memory is None:
        resp = _soft_reject(
            experiment_id, timestamp,
            experiment_mode, tensor_state,
            fault_pattern, simulate_rowhammer, flip_prob,
            "memory_missing_tensor",
            tensor, h0, hash_algo, hash_time_ns, hash_time_ms, hash_time_s
        )
        return resp

    # ---------------------------
    # Layer 4: NPU (DECISION AUTHORITY)
    # ---------------------------
    try:
        # Convert to canonical numpy array
        arr_npu = np.array(tensor_after_memory, dtype=np.float32)
        arr_npu = np.ascontiguousarray(arr_npu)

        # Encode raw IEEE bytes
        tensor_b64 = base64.b64encode(arr_npu.tobytes()).decode("ascii")

        npu_resp = requests.post(
            NPU_URL,
            json={
                "tensor_b64": tensor_b64,
                "tensor_shape": arr_npu.shape,
                "tensor_dtype": "float32",

                "h0": h0,
                "hash_algo": hash_algo,
                "integrity_disabled": disable_integrity,
                "integrity_enabled": not disable_integrity,
                "simulate_rowhammer": simulate_rowhammer,
                "flip_prob": flip_prob,
            },
            timeout=10,
        )
        npu_resp.raise_for_status()
        npu_result = npu_resp.json()
    except Exception:
        resp = _soft_reject(
            experiment_id, timestamp,
            experiment_mode, tensor_state,
            fault_pattern, simulate_rowhammer, flip_prob,
            "npu_unreachable",
            tensor_after_memory, h0, hash_algo, hash_time_ns, hash_time_ms, hash_time_s
        )
        return resp

    # ---------------------------
    # PASS
    # ---------------------------
    cpu_status = "passed" if npu_result.get("decision") == "pass" else "blocked"

    out = {
        "cpu_status": cpu_status,
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "experiment_mode": experiment_mode,
        "tensor_state": tensor_state,
        "fault_pattern": fault_pattern,
        "hash_algo": hash_algo,
        "hash_time_ns": hash_time_ns,
        "hash_time_ms": hash_time_ms,
        "hash_time_s": hash_time_s,
        "memory_result": memory_result,
        "npu_result": npu_result,
    }

    return out