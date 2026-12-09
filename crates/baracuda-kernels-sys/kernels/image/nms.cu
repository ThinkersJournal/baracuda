// baracuda-kernels Phase 9 Category T — non-max suppression.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "../include/baracuda_nms.cuh"

BARACUDA_KERNELS_NMS_INSTANTIATE(nms_f32, float)
BARACUDA_KERNELS_NMS_INSTANTIATE(nms_f64, double)

// f16 / bf16: values are read as float, written back in the operand type.
BARACUDA_KERNELS_NMS_INSTANTIATE(nms_f16, __half)
BARACUDA_KERNELS_NMS_INSTANTIATE(nms_bf16, __nv_bfloat16)
