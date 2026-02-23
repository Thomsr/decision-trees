# GPU Size-2 Decision Tree Solver

## Prerequisites

- CUDA Toolkit >= 11.0  (provides `nvcc`, `libcudart`)
- Rust >= 1.70          (stable)
- `ar`                  (comes with binutils, already on any Linux system)

Check you have nvcc:
```bash
nvcc --version
```

## GPU Architecture Flag

In `build.rs`, line 23, change `-arch=sm_86` to match your GPU:

| GPU                | arch    |
|--------------------|---------|
| RTX 3060 Ti / 3080 | sm_86   |
| RTX 2080 / 2070    | sm_75   |
| GTX 1080 / 1070    | sm_61   |
| GTX 980 / 970      | sm_52   |

Or use `-arch=native` if your nvcc >= 11.6 (auto-detects).

## Build

```bash
cargo build --release
```

Cargo will automatically:
1. Run `build.rs`, which calls `nvcc` to compile `cuda/fq_solver.cu`
2. Pack the result into `libfq_solver.a`
3. Link it into the final binary together with `libcudart`

If nvcc is not on your PATH, add it:
```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

## Run

```bash
cargo run --release
```

Or with a specific dataset:
```bash
./target/release/gpu_solver
```
(Edit the `problem_name` in `main.rs` to point at your file, or add CLI arg parsing.)

## Tuning

`GPU_MIN_SUBSET` in `src/main.rs` (default 64):
- Subsets smaller than this go to the CPU fallback
- Each GPU kernel launch costs ~10 microseconds overhead
- Tune up if you see the GPU being called for tiny subsets
- Tune down if your dataset is very large and subsets stay big

## What runs on GPU

**Kernel 1 — compute_subset_fq**: 
- Grid: F×F blocks (one per feature pair)
- Block: 256 threads, each processes a stride of subset rows
- Shared memory reduction within each block
- Computes FQ+(fi=1, fj=1) and FQ-(fi=1, fj=1) for every pair

**Kernel 2 — search_size2**:
- Grid: ceil(F²×2 / 256) blocks
- Each thread evaluates one (root, child, shape) candidate in O(1)
- Uses atomicCAS to report the first perfect tree found

## What stays on CPU

- The recursive search (inherently sequential)
- The memoization cache
- All tree sizes other than 2
- Size-2 subproblems with fewer than GPU_MIN_SUBSET rows