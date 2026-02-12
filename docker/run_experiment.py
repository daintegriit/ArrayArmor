#!/usr/bin/env python3
from __future__ import annotations

import json
import random
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import requests

# --------------------------------------------------
# Path setup
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

# --------------------------------------------------
# ArrayArmor (single source of truth)
# --------------------------------------------------
from docker.shared.ArrayArmor import ArrayArmor

HASH_ALGO = ArrayArmor.HASH_ALGO

# --------------------------------------------------
# REAL MLX backend
# --------------------------------------------------
from backend.npumlx.mlx_backend import run_mlx_kernel

# --------------------------------------------------
# CPU Guard endpoint
# --------------------------------------------------
CPU_URL = "http://localhost:8020/process"

# --------------------------------------------------
# EXPERIMENT MODE
# clean | clean_default | random | all_faults | all_faults_default | alternating
# --------------------------------------------------
EXPERIMENT_MODE = "alternating"   # ← CHANGE ONLY THIS

# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------
RUNS_PER_SETTING = 100
FLIP_PROB_CHOICES = [0.05, 0.1, 0.25, 0.5, 1.0]

TENSOR_DIM = 512 # 1 MiB tensor (262,144 floats × 4 bytes each = 1,048,576 bytes)
# TENSOR_DIM = 1024  # 4 MiB tensor (1,048,576 floats × 4 bytes = 4,194,304 bytes)

# --------------------------------------------------
# Logging setup
# --------------------------------------------------
LOG_ROOT = Path("logs")
LOG_ROOT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Helpers
# --------------------------------------------------
def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fmt_ms(v: Optional[float]) -> str:
    return f"{v:.4f}" if v is not None else "N/A"


def _log_record(event: dict):
    experiment = event["experiment_mode"]
    algo = event["hash_algo"]
    algo_tag = algo if algo is not None else "nohash"


    out_dir = LOG_ROOT / experiment
    out_dir.mkdir(parents=True, exist_ok=True)

    filename = f"experiments_{experiment}_mlx_{algo_tag}.jsonl"
    with open(out_dir / filename, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def _cpu_status_from_response(cpu_result: Dict[str, Any]) -> str:
    """
    Authoritative decision:
    NPU decision > CPU status
    """
    npu = cpu_result.get("npu_result", {}) or {}
    if npu.get("decision") == "pass":
        return "passed"
    if npu.get("decision") == "fail":
        return "blocked"
    return cpu_result.get("cpu_status", "blocked")


# --------------------------------------------------
# Main experiment loop
# --------------------------------------------------
def run_experiment() -> None:
    total = 0
    global_run_id = 0
    last_block_ts: Optional[float] = None
    prev_tensor_end_ts_ns: Optional[int] = None

    print(f"\n=== EXPERIMENT MODE: {EXPERIMENT_MODE.upper()} ===")

    for run_id_in_bucket in range(1, RUNS_PER_SETTING + 1):
        total += 1
        global_run_id += 1

        experiment_id = str(uuid.uuid4())
        timestamp = _iso_utc_now()

        tensor_start_ts_ns = time.perf_counter_ns()

        inter_tensor_gap_ms = None
        scheduler_idle_ms = None
        if prev_tensor_end_ts_ns is not None:
            inter_tensor_gap_ms = (tensor_start_ts_ns - prev_tensor_end_ts_ns) / 1e6
            scheduler_idle_ms = inter_tensor_gap_ms

        # --------------------------------------------------
        # MODE SEMANTICS (CANONICAL)
        # --------------------------------------------------
        bucket_flip_prob = None
        disable_integrity = False  # ADDED: default = ArrayArmor ON


        if EXPERIMENT_MODE == "clean":
            force_corruption = False
            rowhammer_requested = False
            effective_flip_prob = 0.0
        
        elif EXPERIMENT_MODE == "clean_default":
            force_corruption = False
            rowhammer_requested = False
            effective_flip_prob = 0.0
            disable_integrity = True

        elif EXPERIMENT_MODE == "all_faults_default":
            force_corruption = True
            rowhammer_requested = True
            effective_flip_prob = 1.0
            disable_integrity = True


        elif EXPERIMENT_MODE == "all_faults":
            force_corruption = True
            rowhammer_requested = True
            effective_flip_prob = 1.0

        elif EXPERIMENT_MODE == "alternating":
            force_corruption = (global_run_id % 2 == 0)
            rowhammer_requested = force_corruption
            effective_flip_prob = 1.0 if force_corruption else 0.0

        else:  # random
            bucket_flip_prob = random.choice(FLIP_PROB_CHOICES)
            effective_flip_prob = bucket_flip_prob
            force_corruption = random.random() < effective_flip_prob
            rowhammer_requested = force_corruption


        
        effective_hash_algo = None if disable_integrity else HASH_ALGO


        tensor_np = np.random.randn(TENSOR_DIM, TENSOR_DIM).astype(np.float32)
        tensor_list = tensor_np.tolist()


        # --------------------------------------------------
        # Payload
        # --------------------------------------------------
        payload = {
            "tensor": tensor_list,
            "simulate_rowhammer": rowhammer_requested,
            "flip_prob": effective_flip_prob,
            "force_corruption": force_corruption,
            "hash_algo": effective_hash_algo,
            "experiment_mode": EXPERIMENT_MODE,
            "tensor_state": "corrupted" if force_corruption else "clean",
            "disable_integrity": disable_integrity,
        }


        t_req_start = time.perf_counter()
        try:
            r = requests.post(CPU_URL, json=payload, timeout=10)
            t_req_end = time.perf_counter()
            request_time_ms = (t_req_end - t_req_start) * 1000.0

            r.raise_for_status()
            cpu_result = r.json()

            cpu_status = _cpu_status_from_response(cpu_result)
            npu = cpu_result.get("npu_result", {}) or {}
            memory = cpu_result.get("memory_result", {}) or {}
            integrity = memory.get("integrity", {}) or {}

            hash_time_ns = cpu_result.get("hash_time_ns", integrity.get("hash_time_ns"))
            hash_time_ms = cpu_result.get("hash_time_ms", integrity.get("hash_time_ms"))
            hash_time_s  = cpu_result.get("hash_time_s",  integrity.get("hash_time_s"))

            checksum_changed = (
                cpu_result.get("checksum_changed")
                if "checksum_changed" in cpu_result
                else memory.get("checksum_changed")
            )

            # --------------------------------------------------
            # Base record (ALL FIELDS PRESENT)
            # --------------------------------------------------
            record: Dict[str, Any] = {
                "experiment_id": experiment_id,
                "timestamp": timestamp,
                "experiment_mode": EXPERIMENT_MODE,
                "global_run_id": global_run_id,
                "rowhammer_requested": rowhammer_requested,
                "flip_prob": effective_flip_prob,
                "cpu_status": cpu_status,
                "npu_decision": npu.get("decision"),
                "npu_reason": npu.get("reason"),
                "tensor_start_ts_ns": tensor_start_ts_ns,
                "inter_tensor_gap_ms": inter_tensor_gap_ms,
                "scheduler_idle_ms": scheduler_idle_ms,
                "block_decision_time_ms": None,
                "request_time_ms": request_time_ms,
                "allow_to_npu_time_ms": None,
                "recovery_gap_ms": None,
                "hash_algo": effective_hash_algo,
                "hash_time_ns": hash_time_ns,
                "hash_time_ms": hash_time_ms,
                "hash_time_s": hash_time_s,
                "npu_executed": False,
                "npu_output": None,
                "npu_time_ns": None,
                "npu_time_ms": None,
                "npu_exec_wall_time_ms": None,
                "npu_backend": None,
                "mlx_op": None,
                "mlx_dim": None,
                "tensor_end_ts_ns": None,
                "error": None,
                "disable_integrity": disable_integrity,
            }

            # --------------------------------------------------
            # BLOCK
            # --------------------------------------------------
            if cpu_status == "blocked":
                record["block_decision_time_ms"] = request_time_ms
                record["tensor_end_ts_ns"] = time.perf_counter_ns()
                prev_tensor_end_ts_ns = record["tensor_end_ts_ns"]
                last_block_ts = time.perf_counter()

                print(
                    f"[BLOCKED] run={global_run_id:03d} "
                    f"flip_prob={effective_flip_prob:.3f} "
                    f"reason={record['npu_reason']}"
                )

                _log_record(record)
                time.sleep(0.1)
                continue

            # --------------------------------------------------
            # PASS → MLX
            # --------------------------------------------------
            t_allow = time.perf_counter()
            record["allow_to_npu_time_ms"] = (t_allow - t_req_end) * 1000.0

            if last_block_ts is not None:
                record["recovery_gap_ms"] = (t_allow - last_block_ts) * 1000.0
                last_block_ts = None

            t_npu_start = time.perf_counter()
            npu_output, npu_meta = run_mlx_kernel(tensor_np, op="matmul")
            t_npu_end = time.perf_counter()

            record.update({
                "npu_executed": True,
                "npu_output": npu_output,
                "npu_time_ns": npu_meta.get("npu_time_ns"),
                "npu_time_ms": npu_meta.get("npu_time_ms"),
                "npu_exec_wall_time_ms": (t_npu_end - t_npu_start) * 1000.0,
                "npu_backend": npu_meta.get("npu_backend"),
                "mlx_op": npu_meta.get("mlx_op"),
                "mlx_dim": npu_meta.get("mlx_dim"),
                "tensor_end_ts_ns": time.perf_counter_ns(),
            })

            prev_tensor_end_ts_ns = record["tensor_end_ts_ns"]

            print(
                f"[PASS] run={global_run_id:03d} "
                f"flip_prob={effective_flip_prob:.3f} "
                f"mlx_ms={_fmt_ms(record['npu_time_ms'])}"
            )

            _log_record(record)

        except Exception as e:
            record["error"] = str(e)
            record["tensor_end_ts_ns"] = time.perf_counter_ns()
            _log_record(record)
            print(f"[ERROR] run={global_run_id:03d}: {e}")

        time.sleep(0.1)

    print(f"\nFinished {total} experiments.")


if __name__ == "__main__":
    run_experiment()
