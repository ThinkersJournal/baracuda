kind: **BREAKING**: TensorRT `Layer` setters return `Result`, `PluginLibraryHandle` is no longer `Copy`; new builder layers; `baracuda-nvimagecodec` decode `Future` borrows its inputs, its buffers must come from the primary context, and the `-sys` value enums are now integer newtypes
---
`baracuda-tensorrt-builder`: cumulative-sum, scatter and normalization layers (ROADMAP SA-33):
`Network::add_cumulative_sum`, `add_scatter` (with `ScatterMode`) and `add_normalization`; the `baracuda-tensorrt-sys`
shim gains the matching three functions.
Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), TensorRT 10.16.1.11: `cargo gpu-test -p
baracuda-tensorrt-builder --features shim,device-tests --test builder_smoke`, 21 passed, 0 failed. Not covered:
`ScatterMode::Element`; the pre-10.15 `addNormalization` fallback was not compiled.

`baracuda-tensorrt-builder`: the 16 `Layer::set_*` methods now return `Result<()>` and fail with `Error::Call` when the
layer is of another kind. Before, safe code could call, for example, `set_conv_stride` on a concatenation layer, which
downcast the C++ object to the wrong class (undefined behaviour). `baracuda-tensorrt-sys` gains `trtLayerGetType`.

`baracuda-tensorrt-builder`: a tensor from another network, or a network, config or profile from another builder, is now
refused with `Error::Call`; the lifetimes allowed the mix and TensorRT was handed the foreign pointer.

`baracuda-tensorrt`: two ways safe code could break memory safety are closed. A `Dims` literal with `rank > 8` could
hand TensorRT an `nb_dims` past its array; `rank` is now clamped. `PluginLibraryHandle` was `Copy`, so a library could
be deregistered twice; it is now moved into `deregister_library`.

`baracuda-nvimagecodec`: JPEG and PNG encoding (ROADMAP SA-34): `Encoder::encode_interleaved_rgb8` with `EncodeFormat`.
`baracuda-nvimagecodec-sys` gains the encoder, output-stream and encode-parameter bindings of nvImageCodec 0.10.

Fixed, `baracuda-nvimagecodec`: `Future::processing_statuses` and `all_succeeded` always failed with
`INVALID_PARAMETER` (they passed a null array to ask for the count). Two embedded test images were corrupt, so the
decode tests could never have passed.

Fixed, soundness (breaking): a decode `Future` could outlive the image, buffer and code stream the library was still
using; it is now `Future<'a>`, borrows them and waits when dropped. `ChromaSubsampling`, `ColorSpec`, `SampleFormat`
and the `-sys` sample-type and buffer-kind values are integer newtypes, because the library writes them and an unlisted
value in a Rust enum is undefined behaviour. `nvimgcodecExecutionParams_t` gains the two fields added in 0.10.

`baracuda-nvimagecodec`: batch decode (`Decoder::decode_batch`) and batch encode
(`Encoder::encode_batch_interleaved_rgb8`), and JPEG2000, WebP and BMP output (ROADMAP SA-34). `-sys` gains
`nvimgcodecJpeg2kEncodeParams_t`.

`baracuda-nvimagecodec`: lossless TIFF output, `EncodeFormat::Tiff { lzw }`; it needs nvTIFF (checked with 0.9.0).

Fixed, `baracuda-nvimagecodec` (breaking): a decode into a buffer from a `Context::new` context reported success while
the buffer read back as zeros, intermittently, because nvImageCodec works in the device's primary context. Buffers must
now come from the primary context; `Image::new_interleaved_rgb8` and encode panic otherwise. A second status query on
one `Future` no longer fails with `INTERNAL_ERROR`.

`baracuda-driver`: `Context::primary`, the device's primary context as a `Context`.

Device-verified on sm_89 (RTX 4070 Laptop, driver 621.47), nvImageCodec 0.10.1 (cu13 wheel, Windows) with nvJPEG2000
0.12.0: `cargo gpu-test -p baracuda-nvimagecodec --features device-tests --test gpu_smoke`, 7 passed, 0 failed, three
runs, and 8 passed with the TIFF test and nvTIFF 0.9.0.86 added; `cargo gpu-test -p baracuda-driver --features device-tests --test interop_from_raw`, 8 passed, 0 failed. The
library printed `[ERROR] [nvimgcodec] no state` several times during passing runs; the cause is not established. Not
covered: Linux, TIFF, nvImageCodec older than 0.10, a second GPU.

`baracuda-nvjpeg`: device tests probing for the same context-ordering fault. 500 single decodes and 100 batched
decodes of 8 from a `Context::new` context, with a 1x1 JPEG and the default backend, read back no zeros (sm_89,
driver 621.47, nvJPEG from CUDA 13.3). Not covered: larger images, the hardware backend.
