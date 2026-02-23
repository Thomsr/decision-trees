// fq_solver.h
// C API for the GPU frequency count solver.
// Rust calls these via unsafe FFI (declared in src/gpu.rs).

#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

  /// Upload the full dataset to the GPU and allocate persistent buffers.
  /// Must be called once before any solve calls.
  ///
  /// col_features: column-major [F * N] array of u8 (0 or 1)
  /// labels:       [N] array of u8 (0 or 1)
  /// F:            number of features
  /// N:            number of rows
  ///
  /// Returns 0 on success, -1 on error.
  int fq_gpu_init(
      const uint8_t *col_features,
      const uint8_t *labels,
      int F,
      int N);

  /// Free all GPU resources.
  void fq_gpu_destroy(void);

  /// Try to find a perfect size-2 tree for the given subset of rows.
  ///
  /// subset_rows: [S] array of row indices (u32)
  /// S:           number of rows in the subset
  /// out_root:    written on success — root feature index
  /// out_child:   written on success — child feature index
  /// out_shape:   written on success — 0=child on root=0 branch, 1=child on root=1 branch
  ///
  /// Returns 1 if a perfect tree was found, 0 if not, -1 on error.
  int fq_gpu_solve_size2(
      const uint32_t *subset_rows,
      int S,
      int32_t *out_root,
      int32_t *out_child,
      int32_t *out_shape);

#ifdef __cplusplus
}
#endif