# baracuda-nvimagecodec

Safe Rust wrappers for **NVIDIA nvImageCodec** — the unified GPU image codec
library. nvImageCodec supersedes the standalone nvJPEG and decodes many
container formats (JPEG, JPEG2000, TIFF, PNG, BMP, WebP, ...) behind one
batched pipeline. It's the modern path for GPU image decode in ML data
loading.

> **Coexists with [`baracuda-nvjpeg`].** That crate stays for back-compat
> callers; new code should prefer this one. nvImageCodec uses nvJPEG
> internally for the JPEG path, so linking both is fine (different `.so`).

## Coverage

- **Decode** of JPEG / PNG / JPEG2000 / TIFF (and any other codec the
  installed library supports) into caller-provided `DeviceBuffer<u8>`s, one
  image (`Decoder::decode`) or a batch (`Decoder::decode_batch`).
- **Async**: decode runs on a CUDA stream and returns a [`Future`]; the host
  blocks via `Future::wait()`.
- **Metadata probe**: `CodeStream::image_info()` reports dimensions, codec
  name, sample format, and color spec without decoding.
- 8-bit RGB output, interleaved (`Image::new_interleaved_rgb8`) or planar
  (`Image::new_planar_rgb8`).
- **Encode** (`Encoder::encode_interleaved_rgb8`, or `..._batch_...`): device
  RGB8 buffers to JPEG (quality, optional optimized Huffman, 4:2:0), PNG,
  JPEG2000 (`.jp2` or `.j2k`, lossless or a PSNR target), WebP (lossless or
  quality), BMP or lossless TIFF (uncompressed or LZW) bytes. It blocks until
  done.

Which formats work depends on the extension libraries installed: JPEG needs
nvJPEG, JPEG2000 needs nvJPEG2000 (`pip install nvidia-nvjpeg2k-cu13`) and
TIFF encode needs nvTIFF (`pip install nvidia-nvtiff-cu13`).

## Use the primary context

nvImageCodec does its GPU work in the device's **primary** CUDA context, so
allocate the buffers with `Context::primary`. From a `Context::new` context a
decode reported success while the buffer read back as zeros (nvImageCodec
0.10.1), so this crate panics on such a buffer.

### Deferred (Tier-2)

DICOM-specific settings and augmentation pipelines are follow-ups.
Augmentation belongs in a separate crate (`baracuda-cvcuda` / DALI), not here.

```rust,no_run
use baracuda_nvimagecodec::{CodeStream, Decoder, DecodeParams, Image, Instance};
use baracuda_driver::{Context, Device, DeviceBuffer};

# fn demo(jpeg: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
let ctx = Context::primary(&Device::get(0)?)?;

let instance = Instance::new()?;
let decoder = Decoder::new(&instance)?;

let stream = CodeStream::from_host_mem(&instance, jpeg)?;
let info = stream.image_info()?;

let mut buf: DeviceBuffer<u8> =
    DeviceBuffer::zeros(&ctx, (info.width * info.height * 3) as usize)?;
let image = Image::new_interleaved_rgb8(&instance, &mut buf, info.width, info.height, None)?;

let future = decoder.decode(&stream, &image, &DecodeParams::default())?;
future.wait()?;
assert!(future.all_succeeded()?);
// `buf` now holds interleaved RGB8 pixels.
# Ok(()) }
```

## Lifetimes

`CodeStream::from_host_mem` **borrows** the input bytes; the returned
`CodeStream<'data>` cannot outlive the slice. An `Image<'buf>` borrows its
output buffer mutably. These borrows are enforced at compile time, so the
classic use-after-free footguns of the C API are unrepresentable here.

## Installing nvImageCodec

`libnvimgcodec` ships separately from the CUDA toolkit (part of NVIDIA's
nvImageCodec / cuCIM family). Install via pip
(`pip install nvidia-nvimgcodec-cu13`, or `-cu12`: match your CUDA major, or
its nvJPEG will not load) or the standalone tarball, then make
sure `libnvimgcodec.so.0` (Linux) / `nvimgcodec_0.dll` (Windows) is on the
loader search path. The crate resolves it lazily — there is no link-time
dependency, so it builds without the library present (the GPU smoke tests
are gated behind the `device-tests` feature for the same reason).

Pairs with [`baracuda-nvimagecodec-sys`] for the raw FFI surface.

Part of the [baracuda](https://github.com/ciresnave/baracuda) workspace.

## License

Dual MIT / Apache-2.0.

[`baracuda-nvjpeg`]: https://docs.rs/baracuda-nvjpeg
[`baracuda-nvimagecodec-sys`]: https://docs.rs/baracuda-nvimagecodec-sys
