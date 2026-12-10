// baracuda-kernels Phase 9 Category T — roi_align + roi_pool FW + BW.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "../include/baracuda_roi.cuh"

BARACUDA_KERNELS_ROI_ALIGN_INSTANTIATE(roi_align_f32, float)
BARACUDA_KERNELS_ROI_ALIGN_INSTANTIATE(roi_align_f64, double)

BARACUDA_KERNELS_ROI_ALIGN_BACKWARD_INSTANTIATE(roi_align_backward_f32, float)
BARACUDA_KERNELS_ROI_ALIGN_BACKWARD_INSTANTIATE(roi_align_backward_f64, double)

BARACUDA_KERNELS_ROI_POOL_INSTANTIATE(roi_pool_f32, float)
BARACUDA_KERNELS_ROI_POOL_INSTANTIATE(roi_pool_f64, double)

BARACUDA_KERNELS_ROI_POOL_BACKWARD_INSTANTIATE(roi_pool_backward_f32, float)
BARACUDA_KERNELS_ROI_POOL_BACKWARD_INSTANTIATE(roi_pool_backward_f64, double)

// f16 / bf16: values are read as float, written back in the operand type.
BARACUDA_KERNELS_ROI_ALIGN_INSTANTIATE(roi_align_f16, __half)
BARACUDA_KERNELS_ROI_ALIGN_INSTANTIATE(roi_align_bf16, __nv_bfloat16)
BARACUDA_KERNELS_ROI_ALIGN_BACKWARD_INSTANTIATE(roi_align_backward_f16, __half)
BARACUDA_KERNELS_ROI_ALIGN_BACKWARD_INSTANTIATE(roi_align_backward_bf16, __nv_bfloat16)
BARACUDA_KERNELS_ROI_POOL_INSTANTIATE(roi_pool_f16, __half)
BARACUDA_KERNELS_ROI_POOL_INSTANTIATE(roi_pool_bf16, __nv_bfloat16)
BARACUDA_KERNELS_ROI_POOL_BACKWARD_INSTANTIATE(roi_pool_backward_f16, __half)
BARACUDA_KERNELS_ROI_POOL_BACKWARD_INSTANTIATE(roi_pool_backward_bf16, __nv_bfloat16)
