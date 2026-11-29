kind: the cuDNN, cuSOLVER, cuRAND and cuFFT facades refuse a call made inside `Stream::capture` that would create a handle or plan
---
Facade calls into cuDNN (convolution, pooling), cuSOLVER, cuRAND and cuFFT made inside `Stream::capture` with no handle or plan yet created now return `Error::Unsupported`; create the handle or plan before beginning the capture. New `Error::from_kernel_status` maps the facade's status 3 ("not supported") to `Error::Unsupported` at every plan site that previously reported it as `Error::KernelInternal(3)`.
