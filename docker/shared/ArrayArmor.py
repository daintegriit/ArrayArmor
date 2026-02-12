import hashlib
import numpy as np
import time
from typing import Dict, Any, Optional


class ArrayArmor:
    """
    ArrayArmor v1 – Deterministic Tensor Integrity

    This class provides a minimal, stateless, deterministic mechanism
    for detecting silent tensor corruption across trust boundaries.

    Design goals:
    - Hash the *actual memory-relevant bytes* of a tensor
    - Be framework-agnostic (not PyTorch, not MLX)
    - Be usable before and after untrusted memory windows
    - Measure security-relevant performance cost

    Intended usage pattern:
        H0 = ArrayArmor.integrity_record(tensor)   # BEFORE memory
        ... tensor crosses untrusted boundary ...
        H1 = ArrayArmor.integrity_record(tensor)   # AFTER memory
        integrity_preserved = (H0["tensor_hash"] == H1["tensor_hash"])
    """
    
    # Supported cryptographic hash functions
    SUPPORTED_HASHES = ["sha256", "sha512", "blake2b"]
    # Active hash algorithm (configurable)
    HASH_ALGO = "blake2b"

    # Stores timing for the most recent hash call
    _last_hash_time_ns: Optional[int] = None

    @staticmethod
    def canonicalize(arr: np.ndarray) -> np.ndarray:
        """
        Canonicalize a tensor into a deterministic memory layout.
        Ensure tensor is in a contiguous form so hashing is deterministic 
        across runs and platforms.
        """
        if not isinstance(arr, np.ndarray):
            raise TypeError("ArrayArmor expects a numpy.ndarray")

        # force deterministic byte layout
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)

        return arr

    @classmethod
    def _validate_hash_algo(cls) -> None:
        """
        Ensure the configured hash algorithm is supported.
        """
        if cls.HASH_ALGO not in cls.SUPPORTED_HASHES:
            raise ValueError(
                f"Unsupported hash algorithm: {cls.HASH_ALGO}. "
                f"Supported: {cls.SUPPORTED_HASHES}"
            )

    @classmethod
    def hash_tensor(cls, arr: np.ndarray) -> str:
        """
        Compute a cryptographic hash over canonical tensor bytes.

        Key properties:
        - Hashes raw memory bytes (arr.tobytes())
        - Independent of ML frameworks
        - Deterministic across platforms
        - Measures hashing latency precisely

        Returns:
            Hex digest string of the tensor hash.
        """
        cls._validate_hash_algo()
        arr = cls.canonicalize(arr)

        start_ns = time.perf_counter_ns()

        h = hashlib.new(cls.HASH_ALGO)
        h.update(arr.tobytes())
        digest = h.hexdigest()

        end_ns = time.perf_counter_ns()
        cls._last_hash_time_ns = end_ns - start_ns

        return digest

    @classmethod
    def integrity_record(cls, arr: np.ndarray) -> Dict[str, Any]:
        """
        Produce a self-describing integrity record.

        This record is intentionally verbose to support:
        - Audit trails
        - Experiment replay
        - Performance analysis
        - Security evaluation

        The record captures both:
        - Integrity (hash)
        - Context (shape, dtype, size)
        """
        arr = cls.canonicalize(arr)
        tensor_hash = cls.hash_tensor(arr)

        hash_time_ns = cls._last_hash_time_ns
        hash_time_s = (hash_time_ns / 1_000_000_000) if hash_time_ns is not None else None
        hash_time_ms = (hash_time_ns / 1_000_000) if hash_time_ns is not None else None

        return {
            "hash_algo": cls.HASH_ALGO,
            "tensor_hash": tensor_hash,
            "hash_time_ns": hash_time_ns,
            "hash_time_s": hash_time_s,
            "hash_time_ms": hash_time_ms,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "size": int(arr.size),
        }

    @classmethod
    def compare(cls, before: Dict[str, Any], after: Dict[str, Any]) -> bool:
        """
        Compare two integrity records.

        Returns:
            True  → integrity preserved
            False → corruption detected

        Note:
        - Comparison is intentionally strict
        - Any byte-level mutation changes the hash
        """
        return before["tensor_hash"] == after["tensor_hash"]