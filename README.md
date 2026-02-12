# ArrayArmor

Deterministic tensor integrity enforcement across untrusted accelerator memory boundaries.

ArrayArmor detects silent tensor corruption before accelerator execution
using canonical byte hashing across CPU–accelerator trust boundaries.

## Architecture

CPU → Memory → NPU (admission) → Host MLX (execution)

The NPU container enforces integrity policy.
Accelerator execution only occurs on the host if integrity is verified.

Tensor
A multi-dimensional array of numerical data representing model inputs, intermediate values, or outputs. In this work, tensors are treated as raw memory objects, not semantic ML constructs.

Kernel
A compiled, parallel function executed on accelerator hardware that applies an operation (e.g., reduction, matrix multiply) over many data elements simultaneously. Kernels operate over entire tensors, not individual scalar values.

Accelerator
Specialized hardware (e.g., GPU, NPU) designed to execute kernels in parallel across many execution lanes. Accelerators prioritize throughput over control flow and typically assume inputs are already valid.

NPU (Neural Processing Unit)
An accelerator optimized for tensor operations such as reductions and matrix arithmetic. In this system, the NPU container represents the accelerator admission boundary, not the execution engine. It enforces integrity policy before accelerator execution occurs.

Accelerator Runtime
A software layer that translates high-level tensor operations into hardware-executable kernels, manages device memory, and schedules execution on accelerator hardware.

Direct Memory Access (DMA)
A hardware mechanism that allows devices such as accelerators, NPUs, GPUs, or NICs to read from and write to system memory without continuous CPU involvement. DMA creates an untrusted memory window in which memory contents may change asynchronously and outside CPU control.

MLX
A modern accelerator runtime developed by Apple targeting Apple Silicon accelerators.

MLX:
• Converts tensor operations into device kernels
• Manages unified memory
• Executes operations asynchronously on accelerator hardware

In this project, MLX execution occurs outside Docker, on the host system.

Tensor = raw memory data
MLX = accelerated runtime
Kernel = parallel execution unit
NPU container = integrity admission gate
ArrayArmor = cryptographic memory boundary enforcement

## ArrayArmor System Overview

ArrayArmor is a deterministic tensor integrity.

It hashes the canonical memory bytes of a tensor:

• Before an untrusted memory window (H₀)
• After the untrusted memory window (H₁)

If H₀ ≠ H₁ → integrity violation detected.

ArrayArmor detects:

• Silent memory corruption
• RowHammer-style bit flips
• DMA / unified memory faults
• TOCTOU violations

ArrayArmor does not detect:

• Logical model errors
• Adversarial examples
• Numerical instability

It strictly enforces memory integrity at the CPU–accelerator boundary.

Unlike ML frameworks (e.g., PyTorch), ArrayArmor:

• Operates outside the ML runtime
• Enforces integrity at the memory boundary
• Makes a decision before accelerator execution

##################################################################################################
## CPU (ArrayArmorCPU)
##################################################################################################
Runs inside Docker.

The CPU service is the trust anchor.

It:

• Constructs tensors
• Enforces semantic sanity checks (NaN, bounds, sparsity, distribution)
• Computes H₀ (baseline hash)
• Sends tensors through the untrusted memory service
• Forwards post-memory tensors + H₀ to the NPU admission service

The CPU does not execute accelerator kernels.

## MEMORY (ArrayArmorMEMORY)

Runs inside Docker

Models the untrusted memory boundary.

It:

• Receives tensor + H₀
• Optionally injects RowHammer-style corruption
• Returns modified tensor bytes
• Does not enforce integrity policy

This simulates real accelerator memory pipelines where memory is shared but not verified.


## NPU (ArrayArmorNPU)

Runs inside Docker

Represents the accelerator admission boundary.

It:

• Receives tensor after memory exposure
• Recomputes H₁
• Compares H₀ and H₁
• Decides PASS or BLOCK
• Does not execute kernels

The NPU container enforces integrity policy only.

It mirrors real accelerator execution pipelines where integrity validation is not performed by the accelerator hardware itself.

## MLX execution (accelerator path)

Runs on the host, not in Docker

•	Executes kernels on Apple silicon accelerators
•	Measures real accelerator execution time
•	Runs only if ArrayArmor allows execution

decision = "pass"

All integrity modeling occurs inside Docker for portability, while real accelerator execution occurs natively on the host.

Execution Path:
CPU → Memory → NPU (decision only) → Host MLX (if allowed)


## run_experiment.py

This script orchestrates controlled experiments across the full pipeline.

It:

• Generates random tensors
• Sends them through CPU → Memory → NPU
• Logs integrity metrics
• Injects controlled memory corruption
• Executes MLX kernels only if permitted

This enables measurement of:

• Security overhead
• Detection accuracy
• Accelerator timing behavior
• Recovery latency
• Integrity enforcement correctness


## Configuration & Experiment Settings

1. Changing the HAsh Algorithm
docker/cpu/ArrayArmor.py

Look for:
SUPPORTED_HASHES = ["sha256", "sha512", "blake2b"]
HASH_ALGO = "sha256"

To change the algorithm:
HASH_ALGO = "sha512"

Then rebuild Docker:
docker compose down
docker compose build --no-cache
docker compose up

2. Changing Experiment Mode
Inside:
run_experiment.py

Change:
EXPERIMENT_MODE = "alternating"

Available modes:
clean
clean_default
random
all_faults
all_faults_default
alternating

3. Changing Tensor Size
Inside run_experiment.py:
TENSOR_DIM = 512

Examples:
TENSOR_DIM = 256   # smaller tensor
TENSOR_DIM = 1024  # ~4MB tensor
Change as needed

4. Changing Number of Runs
RUNS_PER_SETTING = 100

5. Changing RowHammer Flip Probabilities
FLIP_PROB_CHOICES = [0.05, 0.1, 0.25, 0.5, 1.0]
Higher values increase corruption likelihood.

Execution Path:

CPU → Memory → NPU (admission decision) → Host MLX (execution if allowed)


## Quick Start From Terminal 

1. Build Containers
cd docker
docker compose build --no-cache

2. Start Services
docker compose up

You should see:
•	CPU service running
•	Memory service running
•	NPU admission service running

3. Run experiments (from project root)
python3 run_experiment.py

MLX execution will occur on the host only when:
decision = "pass"


## tensor_overhead.py — Integrity Overhead & Throughput Analysis

tensor_overhead.py measures the cryptographic overhead introduced by ArrayArmor/TensorGuard when hashing tensors of various shapes and sizes.

This script is model-agnostic and simulates real-world tensor shapes derived from NLP and vision models.

It answers:
•	How large is the integrity record compared to raw tensor size?
•	What is the inflation ratio?
•	How long does hashing take?
•	What is the hash throughput (Gbps)?
•	How does performance scale across tensor dimensions?

Purpose
ArrayArmor enforces tensor memory integrity by hashing canonical tensor bytes before and after untrusted memory exposure.

This script quantifies:
•	Raw tensor size
•	Protected record size
•	Hash algorithm bit strength
•	Hash latency (ns)
•	Hash throughput (Gbps)
•	Integrity inflation ratio

This allows empirical measurement of security overhead vs tensor size.

Built-In Tensor Profiles

The script includes model-derived, model-agnostic tensor shapes representative of real ML workloads:

| Profile | Description | Shape |
|----------|-------------|--------|
| `bert_768` | BERT-base embedding vector | (768,) |
| `bert_1024` | BERT-large embedding vector | (1024,) |
| `bert_seq_128x768` | BERT token sequence | (128, 768) |
| `vision_2048` | Vision backbone feature vector | (2048,) |
| `custom` | User-defined tensor | Any shape |

All tensors use `float32` to model realistic accelerator memory representations.

## ▶ Running the Measurement

From the project root:
python3 tensor_overhead.py