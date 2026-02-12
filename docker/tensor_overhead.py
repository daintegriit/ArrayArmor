#!/usr/bin/env python3
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from docker.shared.ArrayArmor import ArrayArmor

# ==================================================
# Logging
# ==================================================
LOG_ROOT = Path("logs/tensor_overhead")
LOG_ROOT.mkdir(parents=True, exist_ok=True)

HASH_ALGO = ArrayArmor.HASH_ALGO

# ==================================================
# Tensor profiles (MODEL-DERIVED, MODEL-AGNOSTIC)
# ==================================================
TENSOR_PROFILES: Dict[str, Dict] = {
    "bert_768": {
        "label": "bert_768",
        "description": "BERT-base embedding vector (768)",
        "shape": (768,),
        "dtype": np.float32,
    },
    "bert_1024": {
        "label": "bert_1024",
        "description": "BERT-large embedding vector (1024)",
        "shape": (1024,),
        "dtype": np.float32,
    },
    "bert_seq_128x768": {
        "label": "bert_seq_128x768",
        "description": "BERT token sequence (128 × 768)",
        "shape": (128, 768),
        "dtype": np.float32,
    },
    "vision_2048": {
        "label": "vision_2048",
        "description": "Vision backbone feature vector (2048)",
        "shape": (2048,),
        "dtype": np.float32,
    },
    "custom": {
        "label": "custom",
        "description": "User-defined tensor shape",
        "shape": None,
        "dtype": np.float32,
    },
}

# ==================================================
# Utilities
# ==================================================
def generate_tensor(shape: Tuple[int, ...], dtype) -> np.ndarray:
    return np.random.randn(*shape).astype(dtype)


def select_profile() -> Dict:
    print("\nAvailable tensor profiles:\n")
    keys = list(TENSOR_PROFILES.keys())
    for i, k in enumerate(keys, start=1):
        desc = TENSOR_PROFILES[k]["description"]
        print(f"{i}) {k:20s} — {desc}")

    choice = int(input("\nSelect tensor profile: ")) - 1
    key = keys[choice]
    profile = TENSOR_PROFILES[key]

    if key == "custom":
        dims = input("Enter tensor shape (e.g. 768 or 128,768): ")
        shape = tuple(int(x.strip()) for x in dims.split(","))
        profile = {
            "label": f"custom_{'x'.join(map(str, shape))}",
            "description": "Custom tensor",
            "shape": shape,
            "dtype": np.float32,
        }

    return profile


# ==================================================
# Measurement
# ==================================================
def measure_tensor(tensor: np.ndarray, label: str) -> None:
    raw_bytes = tensor.nbytes

    t0 = time.perf_counter_ns()
    record = ArrayArmor.integrity_record(tensor)
    t1 = time.perf_counter_ns()

    protected_bytes = len(json.dumps(record).encode("utf-8"))
    ratio = protected_bytes / raw_bytes

    hash_bits = {
        "sha256": 256,
        "sha512": 512,
        "blake2b": 512,
    }.get(record["hash_algo"], None)

    hash_time_ns = record["hash_time_ns"]

    # --------------------------------------------------
    # Throughput (Gbps)
    # --------------------------------------------------
    hash_throughput_gbps = None
    if hash_time_ns and hash_time_ns > 0:
        hash_throughput_gbps = (raw_bytes * 8) / hash_time_ns

    entry = {
        "timestamp": time.time(),
        "tensor_label": label,
        "tensor_shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "raw_tensor_bytes": raw_bytes,
        "hash_algo": record["hash_algo"],
        "hash_bits": hash_bits,
        "protected_record_bytes": protected_bytes,
        "inflation_ratio": ratio,
        "hash_time_ns": hash_time_ns,
        "hash_throughput_gbps": hash_throughput_gbps,
        "total_record_time_ns": t1 - t0,
    }

    out_file = LOG_ROOT / f"{label}_{HASH_ALGO}.jsonl"
    with open(out_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    print(
        f"\n[OVERHEAD]"
        f"\n  Tensor: {label}"
        f"\n  Raw size: {raw_bytes} B"
        f"\n  Protected size: {protected_bytes} B"
        f"\n  Inflation ratio: {ratio:.2f}×"
        f"\n  Hash: {record['hash_algo']} ({hash_bits} bits)"
        f"\n  Hash time: {hash_time_ns} ns"
        f"\n  Hash throughput: {hash_throughput_gbps:.2f} Gbps"
    )


# ==================================================
# Main
# ==================================================
if __name__ == "__main__":
    print("\n=== ArrayArmor Tensor Overhead & Throughput Measurement ===")

    profile = select_profile()
    tensor = generate_tensor(profile["shape"], profile["dtype"])

    measure_tensor(tensor, profile["label"])
