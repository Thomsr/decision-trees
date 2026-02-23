// fq_solver.cu
//
// Two kernels:
//
//   1. compute_subset_fq  — given a subset of row indices, compute all
//      single and pair frequency counts for that subset.
//      Grid:  one block per (feature_i, feature_j) pair  -> F*F blocks
//      Block: BLOCK_SIZE threads, each handles a stride of subset rows
//      Reduction: shared memory -> one output value per block
//
//   2. search_size2  — given precomputed counts, check all (root, child, shape)
//      candidates for a perfect 2-node tree. Each thread handles one candidate.
//      Grid:  ceil(F*F*2 / 256) blocks
//      Block: 256 threads
//
// Called from Rust via the C API in fq_solver.h.

#include "fq_solver.h"
#include <cuda_runtime.h>
#include <cstdio>

#define BLOCK_SIZE 256

// ---------------------------------------------------------------------------
// Kernel 1: compute_subset_fq
//
// col_features[f * N + r] = value of feature f for row r  (u8, 0 or 1)
// labels[r]               = 0 or 1
// subset_rows[s]          = row index of the s-th subset member
//
// Each block is assigned one (i, j) pair via blockIdx.x = i*F + j.
// Threads within the block cooperatively reduce over the S subset rows.
//
// Outputs written once per block (no atomics needed between blocks):
//   pos_pair[i*F+j] = FQ+(fi=1, fj=1)   (pos = label==1)
//   neg_pair[i*F+j] = FQ-(fi=1, fj=1)
//
// Single counts: only written by blocks where j==i (diagonal blocks).
//   pos_single[i] = FQ+(fi=1)
//   neg_single[i] = FQ-(fi=1)
//
// d_pos and d_neg are written by block 0 only.
// ---------------------------------------------------------------------------
__global__ void compute_subset_fq(
    const uint8_t* __restrict__ col_features,  // [F * N], column-major
    const uint8_t* __restrict__ labels,        // [N]
    const uint32_t* __restrict__ subset_rows,  // [S]
    int S,   // subset size
    int F,   // number of features
    int N,   // total dataset rows (stride for col_features)
    int32_t* __restrict__ pos_single,          // [F]
    int32_t* __restrict__ neg_single,          // [F]
    int32_t* __restrict__ pos_pair,            // [F*F]
    int32_t* __restrict__ neg_pair,            // [F*F]
    int32_t* __restrict__ d_pos,               // scalar
    int32_t* __restrict__ d_neg                // scalar
) {
    // Each block handles one (i,j) pair
    int block_id = blockIdx.x;
    int i = block_id / F;
    int j = block_id % F;

    if (i >= F || j >= F) return;

    __shared__ int32_t s_pos[BLOCK_SIZE];
    __shared__ int32_t s_neg[BLOCK_SIZE];

    int tid = threadIdx.x;
    int32_t local_pos = 0;
    int32_t local_neg = 0;

    // Strided iteration over subset rows
    for (int s = tid; s < S; s += BLOCK_SIZE) {
        uint32_t r = subset_rows[s];
        uint8_t vi = col_features[i * N + r];
        uint8_t vj = col_features[j * N + r];
        if (vi == 1 && vj == 1) {
            if (labels[r] == 1) local_pos++;
            else                 local_neg++;
        }
    }

    s_pos[tid] = local_pos;
    s_neg[tid] = local_neg;
    __syncthreads();

    // Standard parallel reduction within block
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_pos[tid] += s_pos[tid + stride];
            s_neg[tid] += s_neg[tid + stride];
        }
        __syncthreads();
    }

    // Thread 0 writes the result for this (i,j) pair
    if (tid == 0) {
        pos_pair[i * F + j] = s_pos[0];
        neg_pair[i * F + j] = s_neg[0];

        // Diagonal block: also write single counts
        if (i == j) {
            pos_single[i] = s_pos[0];
            neg_single[i] = s_neg[0];
        }

        // Block 0 (i=0, j=0): write d_pos and d_neg
        // We reuse the diagonal pass: count all rows where fi=1 is already
        // handled. For d_pos/d_neg we need total counts — handled by a separate
        // reduction in the host wrapper (see fq_solver_launch).
    }
}

// Separate small kernel: count d_pos and d_neg over the subset.
// One block, BLOCK_SIZE threads.
__global__ void count_labels(
    const uint8_t* __restrict__ labels,
    const uint32_t* __restrict__ subset_rows,
    int S,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_neg
) {
    __shared__ int32_t s_pos[BLOCK_SIZE];
    __shared__ int32_t s_neg[BLOCK_SIZE];

    int tid = threadIdx.x;
    int32_t lp = 0, ln = 0;

    for (int s = tid; s < S; s += BLOCK_SIZE) {
        uint8_t lbl = labels[subset_rows[s]];
        if (lbl == 1) lp++; else ln++;
    }

    s_pos[tid] = lp;
    s_neg[tid] = ln;
    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_pos[tid] += s_pos[tid + stride];
            s_neg[tid] += s_neg[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *d_pos = s_pos[0];
        *d_neg = s_neg[0];
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: search_size2
//
// Each thread handles one (root, child, shape) candidate:
//   thread_id = root * F * 2 + child * 2 + shape
//   shape 0 = child on root=0 branch (Shape A)
//   shape 1 = child on root=1 branch (Shape B)
//
// Uses O(1) arithmetic from precomputed counts.
// Writes to found_flag (atomic) and result arrays on first perfect tree found.
// ---------------------------------------------------------------------------
__global__ void search_size2(
    const int32_t* __restrict__ pos_single,
    const int32_t* __restrict__ neg_single,
    const int32_t* __restrict__ pos_pair,
    const int32_t* __restrict__ neg_pair,
    int32_t d_pos,
    int32_t d_neg,
    int F,
    int32_t* __restrict__ result_root,
    int32_t* __restrict__ result_child,
    int32_t* __restrict__ result_shape,
    int32_t* __restrict__ found_flag   // 0 = not found, 1 = found
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = F * F * 2;
    if (tid >= total) return;

    // Already found by another thread — bail early
    if (*found_flag) return;

    int shape = tid % 2;
    int pair  = tid / 2;
    int root  = pair / F;
    int child = pair % F;

    if (root == child) return;

    // Pair contingency cells via equations (2)-(5) — all O(1)
    int32_t p11 = pos_pair[root * F + child];
    int32_t pi  = pos_single[root];
    int32_t pj  = pos_single[child];
    int32_t n11 = neg_pair[root * F + child];
    int32_t ni  = neg_single[root];
    int32_t nj  = neg_single[child];

    int32_t p01 = pj - p11;
    int32_t p10 = pi - p11;
    int32_t p00 = d_pos - pi - pj + p11;
    int32_t n01 = nj - n11;
    int32_t n10 = ni - n11;
    int32_t n00 = d_neg - ni - nj + n11;

    int32_t pos_root1 = pi;
    int32_t neg_root1 = ni;
    int32_t pos_root0 = d_pos - pi;
    int32_t neg_root0 = d_neg - ni;

    bool perfect = false;
    if (shape == 0) {
        // Shape A: child on root=0 branch
        int32_t ms = min(p00, n00) + min(p01, n01) + min(pos_root1, neg_root1);
        perfect = (ms == 0);
    } else {
        // Shape B: child on root=1 branch
        int32_t ms = min(pos_root0, neg_root0) + min(p10, n10) + min(p11, n11);
        perfect = (ms == 0);
    }

    if (perfect) {
        // Atomic: only first winner writes result
        int32_t old = atomicCAS(found_flag, 0, 1);
        if (old == 0) {
            *result_root  = root;
            *result_child = child;
            *result_shape = shape;
        }
    }
}

// ---------------------------------------------------------------------------
// GPU context — persistent allocations reused across calls
// ---------------------------------------------------------------------------
struct GpuContext {
    // Dataset (uploaded once)
    uint8_t*  d_col_features;  // [F * N]
    uint8_t*  d_labels;        // [N]
    int F, N;

    // Per-call buffers (allocated once, sized for max possible subset)
    uint32_t* d_subset_rows;
    int32_t*  d_pos_single;
    int32_t*  d_neg_single;
    int32_t*  d_pos_pair;
    int32_t*  d_neg_pair;
    int32_t*  d_d_pos;
    int32_t*  d_d_neg;

    // Result buffers
    int32_t*  d_result_root;
    int32_t*  d_result_child;
    int32_t*  d_result_shape;
    int32_t*  d_found_flag;
};

// Singleton context
static GpuContext* g_ctx = nullptr;

// ---------------------------------------------------------------------------
// C API implementation
// ---------------------------------------------------------------------------

int fq_gpu_init(
    const uint8_t* col_features,  // host, [F * N], column-major
    const uint8_t* labels,        // host, [N]
    int F, int N
) {
    if (g_ctx != nullptr) {
        fprintf(stderr, "fq_gpu_init: already initialized\n");
        return -1;
    }

    g_ctx = new GpuContext();
    g_ctx->F = F;
    g_ctx->N = N;

    size_t feat_bytes = (size_t)F * N * sizeof(uint8_t);
    size_t lbl_bytes  = (size_t)N * sizeof(uint8_t);

    // Upload dataset — done once
    cudaMalloc(&g_ctx->d_col_features, feat_bytes);
    cudaMalloc(&g_ctx->d_labels,       lbl_bytes);
    cudaMemcpy(g_ctx->d_col_features, col_features, feat_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(g_ctx->d_labels,       labels,       lbl_bytes,  cudaMemcpyHostToDevice);

    // Per-call buffers — sized for the whole dataset (worst case subset)
    cudaMalloc(&g_ctx->d_subset_rows, (size_t)N * sizeof(uint32_t));
    cudaMalloc(&g_ctx->d_pos_single,  (size_t)F * sizeof(int32_t));
    cudaMalloc(&g_ctx->d_neg_single,  (size_t)F * sizeof(int32_t));
    cudaMalloc(&g_ctx->d_pos_pair,    (size_t)F * F * sizeof(int32_t));
    cudaMalloc(&g_ctx->d_neg_pair,    (size_t)F * F * sizeof(int32_t));
    cudaMalloc(&g_ctx->d_d_pos,       sizeof(int32_t));
    cudaMalloc(&g_ctx->d_d_neg,       sizeof(int32_t));
    cudaMalloc(&g_ctx->d_result_root,  sizeof(int32_t));
    cudaMalloc(&g_ctx->d_result_child, sizeof(int32_t));
    cudaMalloc(&g_ctx->d_result_shape, sizeof(int32_t));
    cudaMalloc(&g_ctx->d_found_flag,   sizeof(int32_t));

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "fq_gpu_init CUDA error: %s\n", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

void fq_gpu_destroy() {
    if (g_ctx == nullptr) return;
    cudaFree(g_ctx->d_col_features);
    cudaFree(g_ctx->d_labels);
    cudaFree(g_ctx->d_subset_rows);
    cudaFree(g_ctx->d_pos_single);
    cudaFree(g_ctx->d_neg_single);
    cudaFree(g_ctx->d_pos_pair);
    cudaFree(g_ctx->d_neg_pair);
    cudaFree(g_ctx->d_d_pos);
    cudaFree(g_ctx->d_d_neg);
    cudaFree(g_ctx->d_result_root);
    cudaFree(g_ctx->d_result_child);
    cudaFree(g_ctx->d_result_shape);
    cudaFree(g_ctx->d_found_flag);
    delete g_ctx;
    g_ctx = nullptr;
}

// Main entry point called from Rust for every size-2 subproblem.
// Returns 1 if a perfect tree was found, 0 if not.
// On success, writes root/child/shape to the out pointers.
int fq_gpu_solve_size2(
    const uint32_t* subset_rows,  // host, [S]
    int S,
    int32_t* out_root,
    int32_t* out_child,
    int32_t* out_shape
) {
    if (g_ctx == nullptr) {
        fprintf(stderr, "fq_gpu_solve_size2: not initialized\n");
        return -1;
    }

    int F = g_ctx->F;
    int N = g_ctx->N;

    // --- Upload subset row indices ---
    cudaMemcpy(g_ctx->d_subset_rows, subset_rows,
               (size_t)S * sizeof(uint32_t), cudaMemcpyHostToDevice);

    // --- Kernel 1a: count labels (d_pos, d_neg) ---
    count_labels<<<1, BLOCK_SIZE>>>(
        g_ctx->d_labels, g_ctx->d_subset_rows, S,
        g_ctx->d_d_pos, g_ctx->d_d_neg
    );

    // --- Kernel 1b: compute subset pair counts ---
    // One block per (i,j) pair.  Diagonal blocks also compute single counts.
    int num_pair_blocks = F * F;
    compute_subset_fq<<<num_pair_blocks, BLOCK_SIZE>>>(
        g_ctx->d_col_features, g_ctx->d_labels, g_ctx->d_subset_rows,
        S, F, N,
        g_ctx->d_pos_single, g_ctx->d_neg_single,
        g_ctx->d_pos_pair,   g_ctx->d_neg_pair,
        g_ctx->d_d_pos,      g_ctx->d_d_neg
    );

    // Read back d_pos, d_neg to pass as scalars to search kernel
    // (avoids a device-side pointer dereference in kernel 2)
    int32_t h_d_pos, h_d_neg;
    cudaMemcpy(&h_d_pos, g_ctx->d_d_pos, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_d_neg, g_ctx->d_d_neg, sizeof(int32_t), cudaMemcpyDeviceToHost);

    // --- Reset found flag ---
    int32_t zero = 0;
    cudaMemcpy(g_ctx->d_found_flag, &zero, sizeof(int32_t), cudaMemcpyHostToDevice);

    // --- Kernel 2: search all (root, child, shape) candidates ---
    int total_candidates = F * F * 2;
    int search_blocks = (total_candidates + 255) / 256;
    search_size2<<<search_blocks, 256>>>(
        g_ctx->d_pos_single, g_ctx->d_neg_single,
        g_ctx->d_pos_pair,   g_ctx->d_neg_pair,
        h_d_pos, h_d_neg, F,
        g_ctx->d_result_root, g_ctx->d_result_child, g_ctx->d_result_shape,
        g_ctx->d_found_flag
    );

    // --- Read back results ---
    int32_t h_found;
    cudaMemcpy(&h_found, g_ctx->d_found_flag, sizeof(int32_t), cudaMemcpyDeviceToHost);

    if (h_found) {
        cudaMemcpy(out_root,  g_ctx->d_result_root,  sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(out_child, g_ctx->d_result_child, sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(out_shape, g_ctx->d_result_shape, sizeof(int32_t), cudaMemcpyDeviceToHost);
        return 1;
    }

    return 0;
}
