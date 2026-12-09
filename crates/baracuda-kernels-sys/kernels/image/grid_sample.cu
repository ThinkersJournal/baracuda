// baracuda-kernels Phase 9 Category T — grid_sample + affine_grid (2D).

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "../include/baracuda_grid_sample.cuh"

BARACUDA_KERNELS_GRID_SAMPLE_2D_INSTANTIATE(grid_sample_2d_f32, float)
BARACUDA_KERNELS_GRID_SAMPLE_2D_INSTANTIATE(grid_sample_2d_f64, double)

BARACUDA_KERNELS_GRID_SAMPLE_2D_BACKWARD_INSTANTIATE(grid_sample_2d_backward_f32, float)
BARACUDA_KERNELS_GRID_SAMPLE_2D_BACKWARD_INSTANTIATE(grid_sample_2d_backward_f64, double)

BARACUDA_KERNELS_AFFINE_GRID_2D_INSTANTIATE(affine_grid_2d_f32, float)
BARACUDA_KERNELS_AFFINE_GRID_2D_INSTANTIATE(affine_grid_2d_f64, double)

// f16 / bf16: values are read as float, written back in the operand type.
BARACUDA_KERNELS_GRID_SAMPLE_2D_INSTANTIATE(grid_sample_2d_f16, __half)
BARACUDA_KERNELS_GRID_SAMPLE_2D_INSTANTIATE(grid_sample_2d_bf16, __nv_bfloat16)
BARACUDA_KERNELS_GRID_SAMPLE_2D_BACKWARD_INSTANTIATE(grid_sample_2d_backward_f16, __half)
BARACUDA_KERNELS_GRID_SAMPLE_2D_BACKWARD_INSTANTIATE(grid_sample_2d_backward_bf16, __nv_bfloat16)
BARACUDA_KERNELS_AFFINE_GRID_2D_INSTANTIATE(affine_grid_2d_f16, __half)
BARACUDA_KERNELS_AFFINE_GRID_2D_INSTANTIATE(affine_grid_2d_bf16, __nv_bfloat16)
