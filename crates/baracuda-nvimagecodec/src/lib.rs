// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe Rust wrappers for **NVIDIA nvImageCodec** — the unified GPU image
//! codec library (JPEG / JPEG2000 / TIFF / PNG / BMP / WebP / ...).
//!
//! nvImageCodec supersedes the standalone nvJPEG (also wrapped by baracuda,
//! see [`baracuda-nvjpeg`](https://docs.rs/baracuda-nvjpeg)) and unifies
//! decode of many container formats behind one batched pipeline. Decode goes
//! to caller-provided device buffers, one image or a batch at a time:
//!
//! ```text
//! Instance::new()
//!   └─ CodeStream::from_host_mem(&instance, &jpeg_bytes)   // input bitstream
//!        └─ .image_info()                                   // probe dims / codec
//!   └─ Decoder::new(&instance)
//!   └─ Image::new_interleaved_rgb8(&instance, &mut buf, w, h, stream)
//!        └─ decoder.decode(&stream, &image, &params)        // -> Future
//!             └─ future.wait()                              // block for completion
//! ```
//!
//! # The primary context
//!
//! nvImageCodec does its GPU work in the device's **primary** CUDA context.
//! Buffers handed to this crate must be allocated there, with
//! [`Context::primary`](baracuda_driver::Context::primary). Work from a context
//! made by `Context::new` is not ordered with the library's: with nvImageCodec
//! 0.10.1 a decode then reports success while the buffer reads back as zeros.
//! [`Image::new_interleaved_rgb8`] and [`Encoder`] therefore panic on such a
//! buffer.
//!
//! # Lifetimes
//!
//! `nvimgcodecCodeStreamCreateFromHostMem` **borrows** the input byte slice
//! — the bytes must stay valid until the [`CodeStream`] is dropped. This is
//! enforced at compile time: [`CodeStream`] carries a `PhantomData<&'data
//! [u8]>` and cannot outlive the slice it was built from.
//!
//! Likewise an [`Image`] borrows its output [`DeviceBuffer`] for `'buf`; the
//! buffer cannot be moved or freed while the image references it.
//!
//! Because decode is asynchronous on the supplied stream, the output buffer
//! must not be read until [`Future::wait`] returns (or the stream is
//! synchronized).
//!
//! [`Encoder`] turns device RGB8 buffers into JPEG, PNG, JPEG2000, WebP, BMP or
//! TIFF bytes. Which formats work depends on the extension modules installed with
//! the library.

#![warn(missing_debug_implementations)]

use core::cell::OnceCell;
use core::ffi::{c_char, c_int, c_uchar};
use core::marker::PhantomData;
use std::ffi::CString;
use std::path::Path;

use baracuda_cuda_sys::runtime::cudaStream_t;
use baracuda_driver::{DeviceBuffer, PrimaryContext, Stream};
use baracuda_nvimagecodec_sys::{
    NVIMGCODEC_PROCESSING_STATUS_SUCCESS, nvimgcodec, nvimgcodecCodeStream_t,
    nvimgcodecDecodeParams_t, nvimgcodecDecoder_t, nvimgcodecEncodeParams_t, nvimgcodecEncoder_t,
    nvimgcodecFuture_t, nvimgcodecImage_t, nvimgcodecImageBufferKind_t, nvimgcodecImageInfo_t,
    nvimgcodecInstance_t, nvimgcodecInstanceCreateInfo_t, nvimgcodecJpeg2kBitstreamType_t,
    nvimgcodecJpeg2kEncodeParams_t, nvimgcodecJpegEncodeParams_t, nvimgcodecProcessingStatus_t,
    nvimgcodecQualityType_t, nvimgcodecSampleDataType_t, nvimgcodecStatus_t,
};

/// Re-exported chroma-subsampling enum.
pub use baracuda_nvimagecodec_sys::nvimgcodecChromaSubsampling_t as ChromaSubsampling;
/// Re-exported color-spec enum.
pub use baracuda_nvimagecodec_sys::nvimgcodecColorSpec_t as ColorSpec;
/// Re-exported raw image-info struct, for advanced callers.
pub use baracuda_nvimagecodec_sys::nvimgcodecImageInfo_t as RawImageInfo;
/// Re-exported sample-layout enum (planar `P_*` / interleaved `I_*`).
pub use baracuda_nvimagecodec_sys::nvimgcodecSampleFormat_t as SampleFormat;

/// Error type for nvImageCodec operations.
pub type Error = baracuda_core::Error<nvimgcodecStatus_t>;
/// Result alias.
pub type Result<T, E = Error> = core::result::Result<T, E>;

#[inline]
fn check(status: nvimgcodecStatus_t) -> Result<()> {
    Error::check(status)
}

#[inline]
fn stream_raw(stream: Option<&Stream>) -> cudaStream_t {
    stream.map_or(core::ptr::null_mut(), |s| s.as_raw() as cudaStream_t)
}

// ---- instance -------------------------------------------------------------

/// nvImageCodec library instance. Owns the loaded codec registry; shared
/// across decode sessions. Create one per process (or per device).
pub struct Instance {
    raw: nvimgcodecInstance_t,
}

unsafe impl Send for Instance {}
unsafe impl Sync for Instance {}

impl core::fmt::Debug for Instance {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Instance").field("raw", &self.raw).finish()
    }
}

impl Instance {
    /// Create an instance loading the built-in codecs plus any discoverable
    /// extension modules.
    pub fn new() -> Result<Self> {
        let n = nvimgcodec()?;
        let create = n.nvimgcodec_instance_create()?;
        let info = nvimgcodecInstanceCreateInfo_t::new();
        let mut raw: nvimgcodecInstance_t = core::ptr::null_mut();
        check(unsafe { create(&mut raw, &info) })?;
        Ok(Self { raw })
    }

    /// Library + CUDA-runtime version the loaded `libnvimgcodec` reports.
    pub fn properties(&self) -> Result<Properties> {
        let n = nvimgcodec()?;
        let getp = n.nvimgcodec_get_properties()?;
        let mut props = baracuda_nvimagecodec_sys::nvimgcodecProperties_t::new();
        check(unsafe { getp(&mut props) })?;
        Ok(Properties {
            version: props.version,
            cudart_version: props.cudart_version,
        })
    }

    /// Raw `nvimgcodecInstance_t`. Use with care.
    #[inline]
    pub fn as_raw(&self) -> nvimgcodecInstance_t {
        self.raw
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        if let Ok(n) = nvimgcodec()
            && let Ok(destroy) = n.nvimgcodec_instance_destroy()
        {
            let _ = unsafe { destroy(self.raw) };
        }
    }
}

/// Library version numbers reported by [`Instance::properties`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Properties {
    /// Encoded nvImageCodec version.
    pub version: u32,
    /// CUDA runtime version the library was built against.
    pub cudart_version: u32,
}

// ---- code stream (input bitstream) ---------------------------------------

/// A parsed input bitstream. Borrows the source bytes for `'data` when
/// created from host memory (see the module-level lifetime notes).
pub struct CodeStream<'data> {
    raw: nvimgcodecCodeStream_t,
    _data: PhantomData<&'data [u8]>,
}

unsafe impl Send for CodeStream<'_> {}

impl core::fmt::Debug for CodeStream<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CodeStream")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

impl<'data> CodeStream<'data> {
    /// Build a code stream over an in-memory bitstream. `data` must outlive
    /// the returned stream — the library may parse it lazily.
    pub fn from_host_mem(instance: &Instance, data: &'data [u8]) -> Result<Self> {
        let n = nvimgcodec()?;
        let create = n.nvimgcodec_code_stream_create_from_host_mem()?;
        let mut raw: nvimgcodecCodeStream_t = core::ptr::null_mut();
        check(unsafe {
            create(
                instance.raw,
                &mut raw,
                data.as_ptr() as *const c_uchar,
                data.len(),
                // code_stream_view: NULL = parse the whole bitstream.
                core::ptr::null(),
            )
        })?;
        Ok(Self {
            raw,
            _data: PhantomData,
        })
    }

    /// Probe the stream's image metadata (dimensions, codec, sample format)
    /// without decoding.
    pub fn image_info(&self) -> Result<ImageInfo> {
        let n = nvimgcodec()?;
        let getinfo = n.nvimgcodec_code_stream_get_image_info()?;
        let mut info = nvimgcodecImageInfo_t::new();
        check(unsafe { getinfo(self.raw, &mut info) })?;
        Ok(ImageInfo::from_raw(info))
    }

    /// Raw `nvimgcodecCodeStream_t`. Use with care.
    #[inline]
    pub fn as_raw(&self) -> nvimgcodecCodeStream_t {
        self.raw
    }
}

impl CodeStream<'static> {
    /// Build a code stream that reads from a file path. The library owns the
    /// file handle, so the resulting stream has no borrow (`'static`).
    pub fn from_file(instance: &Instance, path: &Path) -> Result<Self> {
        let n = nvimgcodec()?;
        let create = n.nvimgcodec_code_stream_create_from_file()?;
        let c_path =
            CString::new(path.to_string_lossy().as_bytes()).map_err(|_| Error::Status {
                status: nvimgcodecStatus_t::INVALID_PARAMETER,
            })?;
        let mut raw: nvimgcodecCodeStream_t = core::ptr::null_mut();
        check(unsafe {
            create(
                instance.raw,
                &mut raw,
                c_path.as_ptr() as *const c_char,
                // code_stream_view: NULL = default parsing.
                core::ptr::null(),
            )
        })?;
        Ok(Self {
            raw,
            _data: PhantomData,
        })
    }
}

impl Drop for CodeStream<'_> {
    fn drop(&mut self) {
        if let Ok(n) = nvimgcodec()
            && let Ok(destroy) = n.nvimgcodec_code_stream_destroy()
        {
            let _ = unsafe { destroy(self.raw) };
        }
    }
}

/// Decoded view of an [`nvimgcodecImageInfo_t`] — the fields most callers
/// need, plus the raw struct for advanced use.
#[derive(Clone, Debug)]
pub struct ImageInfo {
    /// Image width in pixels (component 0).
    pub width: u32,
    /// Image height in pixels (component 0).
    pub height: u32,
    /// Number of planes in the source layout.
    pub num_planes: u32,
    /// Codec name as reported by the library (e.g. `"jpeg"`, `"png"`).
    pub codec_name: String,
    /// Source sample layout.
    pub sample_format: SampleFormat,
    /// Source color spec.
    pub color_spec: ColorSpec,
    raw: RawImageInfo,
}

impl ImageInfo {
    fn from_raw(raw: RawImageInfo) -> Self {
        // codec_name is a fixed NUL-terminated char buffer.
        let bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(raw.codec_name.as_ptr() as *const u8, raw.codec_name.len())
        };
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        let codec_name = String::from_utf8_lossy(&bytes[..end]).into_owned();
        // Per-plane dimensions live in plane_info[0] for the queried stream.
        let p0 = raw.plane_info[0];
        Self {
            width: p0.width,
            height: p0.height,
            num_planes: raw.num_planes,
            codec_name,
            sample_format: raw.sample_format,
            color_spec: raw.color_spec,
            raw,
        }
    }

    /// The full underlying struct, for callers that need fields this view
    /// doesn't surface.
    #[inline]
    pub fn raw(&self) -> &RawImageInfo {
        &self.raw
    }
}

// ---- image (output buffer descriptor) ------------------------------------

/// Panic unless `len` bytes hold a `width` x `height` interleaved RGB8 image.
fn check_rgb8_len(len: usize, width: u32, height: u32) {
    let needed = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(3));
    assert!(
        needed.is_some_and(|needed| len >= needed),
        "buffer too small: have {len}, need {width}x{height}x3 bytes for RGB8",
    );
}

/// Panic unless `buffer` lives in its device's primary context (see the
/// crate-level notes).
fn check_primary_context(buffer: &DeviceBuffer<u8>) -> Result<()> {
    let context = buffer.context();
    let primary = PrimaryContext::retain(&context.device()).map_err(|_| Error::Status {
        status: nvimgcodecStatus_t::INVALID_PARAMETER,
    })?;
    assert!(
        context.as_raw() == primary.as_raw(),
        "nvImageCodec needs buffers from the device's primary context: use Context::primary",
    );
    Ok(())
}

/// Description of tightly packed interleaved 8-bit sRGB pixels.
fn rgb8_info(width: u32, height: u32) -> RawImageInfo {
    let mut info = nvimgcodecImageInfo_t::new();
    info.sample_format = SampleFormat::IRGB;
    info.color_spec = ColorSpec::Srgb;
    info.num_planes = 1;
    info.plane_info[0].width = width;
    info.plane_info[0].height = height;
    info.plane_info[0].num_channels = 3;
    info.plane_info[0].row_stride = (width as usize) * 3;
    info.plane_info[0].sample_type = nvimgcodecSampleDataType_t::Uint8;
    info.plane_info[0].precision = 8;
    info
}

fn create_device_image(
    instance: &Instance,
    device_ptr: *mut core::ffi::c_void,
    mut info: RawImageInfo,
    stream: Option<&Stream>,
) -> Result<nvimgcodecImage_t> {
    info.buffer = device_ptr;
    info.buffer_kind = nvimgcodecImageBufferKind_t::StridedDevice;
    info.cuda_stream = stream_raw(stream);

    let n = nvimgcodec()?;
    let create = n.nvimgcodec_image_create()?;
    let mut raw: nvimgcodecImage_t = core::ptr::null_mut();
    check(unsafe { create(instance.raw, &mut raw, &info) })?;
    Ok(raw)
}

/// Description of 8-bit sRGB pixels as three tightly packed planes, R then G
/// then B, each directly after the one before.
fn planar_rgb8_info(width: u32, height: u32) -> RawImageInfo {
    let mut info = rgb8_info(width, height);
    info.sample_format = SampleFormat::PRGB;
    info.num_planes = 3;
    let mut plane = info.plane_info[0];
    plane.num_channels = 1;
    plane.row_stride = width as usize;
    for slot in &mut info.plane_info[..3] {
        *slot = plane;
    }
    info
}

/// An output image descriptor wrapping a caller-provided device buffer.
/// Borrows the buffer for `'buf`.
pub struct Image<'buf> {
    raw: nvimgcodecImage_t,
    _buf: PhantomData<&'buf mut DeviceBuffer<u8>>,
}

unsafe impl Send for Image<'_> {}

impl core::fmt::Debug for Image<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Image")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

impl<'buf> Image<'buf> {
    /// Build an output image for **interleaved 8-bit RGB** decode into
    /// `buffer`, which must hold at least `width * height * 3` bytes of
    /// device memory. Decode runs on `stream` (or the default stream if
    /// `None`).
    ///
    /// The buffer is borrowed mutably for the lifetime of the image; the
    /// decoded pixels are written there once the decode [`Future`] completes.
    ///
    /// # Panics
    ///
    /// If `buffer` is too small, or was not allocated in the device's primary
    /// context (see the crate-level notes).
    pub fn new_interleaved_rgb8(
        instance: &Instance,
        buffer: &'buf mut DeviceBuffer<u8>,
        width: u32,
        height: u32,
        stream: Option<&Stream>,
    ) -> Result<Self> {
        check_rgb8_len(buffer.len(), width, height);
        Self::new_output(instance, buffer, rgb8_info(width, height), stream)
    }

    /// Like [`new_interleaved_rgb8`](Self::new_interleaved_rgb8), for
    /// **planar 8-bit RGB**: `buffer` receives the whole R plane, then G, then
    /// B, each `width * height` bytes with no padding.
    ///
    /// # Panics
    ///
    /// As for [`new_interleaved_rgb8`](Self::new_interleaved_rgb8).
    pub fn new_planar_rgb8(
        instance: &Instance,
        buffer: &'buf mut DeviceBuffer<u8>,
        width: u32,
        height: u32,
        stream: Option<&Stream>,
    ) -> Result<Self> {
        check_rgb8_len(buffer.len(), width, height);
        Self::new_output(instance, buffer, planar_rgb8_info(width, height), stream)
    }

    /// `buffer` must already have been checked to hold what `info` describes.
    fn new_output(
        instance: &Instance,
        buffer: &'buf mut DeviceBuffer<u8>,
        info: RawImageInfo,
        stream: Option<&Stream>,
    ) -> Result<Self> {
        check_primary_context(buffer)?;
        let ptr = buffer.as_raw().0 as *mut core::ffi::c_void;
        let raw = create_device_image(instance, ptr, info, stream)?;
        Ok(Self {
            raw,
            _buf: PhantomData,
        })
    }

    /// Raw `nvimgcodecImage_t`. Use with care.
    #[inline]
    pub fn as_raw(&self) -> nvimgcodecImage_t {
        self.raw
    }
}

impl Drop for Image<'_> {
    fn drop(&mut self) {
        if let Ok(n) = nvimgcodec()
            && let Ok(destroy) = n.nvimgcodec_image_destroy()
        {
            let _ = unsafe { destroy(self.raw) };
        }
    }
}

// ---- decode params --------------------------------------------------------

/// Decode-time options.
#[derive(Copy, Clone, Debug)]
pub struct DecodeParams {
    /// Apply embedded EXIF orientation while decoding.
    pub apply_exif_orientation: bool,
}

impl Default for DecodeParams {
    fn default() -> Self {
        Self {
            apply_exif_orientation: true,
        }
    }
}

impl DecodeParams {
    fn to_raw(self) -> nvimgcodecDecodeParams_t {
        let mut p = nvimgcodecDecodeParams_t::new();
        p.apply_exif_orientation = self.apply_exif_orientation as c_int;
        p
    }
}

// ---- decoder --------------------------------------------------------------

/// A decoder bound to an [`Instance`].
pub struct Decoder {
    raw: nvimgcodecDecoder_t,
}

unsafe impl Send for Decoder {}

impl core::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Decoder")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

impl Decoder {
    /// Create a decoder on the current CUDA device with library-default
    /// execution parameters (all available backends, auto thread count).
    pub fn new(instance: &Instance) -> Result<Self> {
        let n = nvimgcodec()?;
        let create = n.nvimgcodec_decoder_create()?;
        let exec = baracuda_nvimagecodec_sys::nvimgcodecExecutionParams_t::new();
        let mut raw: nvimgcodecDecoder_t = core::ptr::null_mut();
        // `options` is an optional NUL-terminated tuning string; pass null.
        check(unsafe { create(instance.raw, &mut raw, &exec, core::ptr::null()) })?;
        Ok(Self { raw })
    }

    /// Decode a single `code_stream` into `image`. Returns immediately with
    /// a [`Future`]; the decode runs asynchronously on the image's stream.
    /// Call [`Future::wait`] (or synchronize the stream) before reading the
    /// output buffer.
    pub fn decode<'a>(
        &'a self,
        code_stream: &'a CodeStream<'_>,
        image: &'a Image<'_>,
        params: &DecodeParams,
    ) -> Result<Future<'a>> {
        self.decode_batch(&[(code_stream, image)], params)
    }

    /// Decode every `(code_stream, image)` pair of `batch` in one submission.
    /// Image sizes may differ. [`Future::processing_statuses`] reports one
    /// status per pair, in order.
    ///
    /// An empty batch is refused with
    /// [`nvimgcodecStatus_t::INVALID_PARAMETER`].
    pub fn decode_batch<'a>(
        &'a self,
        batch: &[(&'a CodeStream<'_>, &'a Image<'_>)],
        params: &DecodeParams,
    ) -> Result<Future<'a>> {
        let count = batch_len(batch.len())?;
        let n = nvimgcodec()?;
        let decode = n.nvimgcodec_decoder_decode()?;
        let raw_params = params.to_raw();
        let streams: Vec<_> = batch.iter().map(|(s, _)| s.raw).collect();
        let images: Vec<_> = batch.iter().map(|(_, i)| i.raw).collect();
        let mut future: nvimgcodecFuture_t = core::ptr::null_mut();
        check(unsafe {
            decode(
                self.raw,
                streams.as_ptr(),
                images.as_ptr(),
                count,
                &raw_params,
                &mut future,
            )
        })?;
        Ok(Future {
            raw: future,
            batch: images.len(),
            statuses: OnceCell::new(),
            _inputs: PhantomData,
        })
    }

    /// Raw `nvimgcodecDecoder_t`. Use with care.
    #[inline]
    pub fn as_raw(&self) -> nvimgcodecDecoder_t {
        self.raw
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if let Ok(n) = nvimgcodec()
            && let Ok(destroy) = n.nvimgcodec_decoder_destroy()
        {
            let _ = unsafe { destroy(self.raw) };
        }
    }
}

// ---- future (async completion) -------------------------------------------

/// Handle to an in-flight (or completed) batch. It borrows the decoder, code stream
/// and image it works on, and dropping it blocks until the work has finished, so none
/// of them can be freed under the library.
pub struct Future<'a> {
    raw: nvimgcodecFuture_t,
    /// Number of images submitted.
    batch: usize,
    /// The library answers the status query once per future; this keeps the answer.
    statuses: OnceCell<Vec<nvimgcodecProcessingStatus_t>>,
    _inputs: PhantomData<&'a ()>,
}

unsafe impl Send for Future<'_> {}

impl core::fmt::Debug for Future<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Future")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

impl Future<'_> {
    /// Block the host until every image in the batch has finished processing.
    pub fn wait(&self) -> Result<()> {
        let n = nvimgcodec()?;
        let wait = n.nvimgcodec_future_wait_for_all()?;
        check(unsafe { wait(self.raw) })
    }

    /// Per-image processing-status bitfields (one entry per batch image).
    /// `0x1` (`NVIMGCODEC_PROCESSING_STATUS_SUCCESS`) means success.
    pub fn processing_statuses(&self) -> Result<Vec<nvimgcodecProcessingStatus_t>> {
        if let Some(statuses) = self.statuses.get() {
            return Ok(statuses.clone());
        }
        let n = nvimgcodec()?;
        let getstatus = n.nvimgcodec_future_get_processing_status()?;
        // The library wants room for one entry per submitted image; it rejects a
        // null array, so the count cannot be queried first.
        let mut statuses = vec![0u32; self.batch];
        let mut size: usize = statuses.len();
        check(unsafe { getstatus(self.raw, statuses.as_mut_ptr(), &mut size) })?;
        statuses.truncate(size);
        Ok(self.statuses.get_or_init(|| statuses).clone())
    }

    /// Convenience: `true` iff every image decoded with `SUCCESS`.
    pub fn all_succeeded(&self) -> Result<bool> {
        Ok(self
            .processing_statuses()?
            .iter()
            .all(|&s| s == NVIMGCODEC_PROCESSING_STATUS_SUCCESS))
    }

    /// Raw `nvimgcodecFuture_t`. Use with care.
    #[inline]
    pub fn as_raw(&self) -> nvimgcodecFuture_t {
        self.raw
    }
}

impl Drop for Future<'_> {
    fn drop(&mut self) {
        // The borrows end here, so the work must be over before they do.
        let _ = self.wait();
        if let Ok(n) = nvimgcodec()
            && let Ok(destroy) = n.nvimgcodec_future_destroy()
        {
            let _ = unsafe { destroy(self.raw) };
        }
    }
}

// ---- encoder --------------------------------------------------------------

/// The batch size as the C API takes it; an empty or oversized batch is refused.
fn batch_len(len: usize) -> Result<c_int> {
    c_int::try_from(len)
        .ok()
        .filter(|&n| n > 0)
        .ok_or(Error::Status {
            status: nvimgcodecStatus_t::INVALID_PARAMETER,
        })
}

/// Output format and its settings for [`Encoder`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum EncodeFormat {
    /// Baseline JPEG with 4:2:0 chroma.
    Jpeg {
        /// Quality factor, 1 (smallest) to 100 (best).
        quality: u8,
        /// Build Huffman tables for this image: smaller output, slower.
        optimized_huffman: bool,
    },
    /// Lossless PNG.
    Png,
    /// JPEG2000.
    Jpeg2k {
        /// Target peak signal-to-noise ratio in dB; `None` is lossless.
        psnr: Option<f32>,
        /// Write a bare code stream (`.j2k`) instead of a `.jp2` file.
        raw_codestream: bool,
    },
    /// WebP.
    Webp {
        /// Quality factor, 1 to 100; `None` is lossless.
        quality: Option<u8>,
    },
    /// Uncompressed BMP.
    Bmp,
    /// Lossless TIFF. Needs the nvTIFF library.
    Tiff {
        /// Compress with LZW; otherwise the pixels are stored uncompressed.
        lzw: bool,
    },
}

/// One image of an [`Encoder::encode_batch_interleaved_rgb8`] call.
#[derive(Copy, Clone, Debug)]
pub struct Rgb8Pixels<'a> {
    /// Tightly packed interleaved RGB8, at least `width * height * 3` bytes.
    pub pixels: &'a DeviceBuffer<u8>,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

/// Host buffer an output code stream grows while the library writes it.
unsafe extern "C" fn resize_vec(ctx: *mut core::ffi::c_void, size: usize) -> *mut c_uchar {
    // SAFETY: `ctx` is the `Vec` that `encode_interleaved_rgb8` keeps alive until
    // the output stream is destroyed; the library does not call this concurrently
    // for one stream.
    let out = unsafe { &mut *ctx.cast::<Vec<u8>>() };
    if out.try_reserve(size.saturating_sub(out.len())).is_err() {
        return core::ptr::null_mut();
    }
    out.resize(size, 0);
    out.as_mut_ptr()
}

/// An encoder bound to an [`Instance`].
pub struct Encoder<'i> {
    raw: nvimgcodecEncoder_t,
    instance: &'i Instance,
}

unsafe impl Send for Encoder<'_> {}

impl core::fmt::Debug for Encoder<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Encoder")
            .field("raw", &self.raw)
            .finish_non_exhaustive()
    }
}

impl<'i> Encoder<'i> {
    /// Create an encoder on the current CUDA device with library-default
    /// execution parameters.
    pub fn new(instance: &'i Instance) -> Result<Self> {
        let n = nvimgcodec()?;
        let create = n.nvimgcodec_encoder_create()?;
        let exec = baracuda_nvimagecodec_sys::nvimgcodecExecutionParams_t::new();
        let mut raw: nvimgcodecEncoder_t = core::ptr::null_mut();
        check(unsafe { create(instance.raw, &mut raw, &exec, core::ptr::null()) })?;
        Ok(Self { raw, instance })
    }

    /// Encode the `width` x `height` interleaved RGB8 pixels at the start of
    /// `pixels` and return the compressed bytes. Blocks until encoding is done.
    /// `stream` is the CUDA stream the pixels were last written on.
    ///
    /// Fails with [`Error::Status`] carrying
    /// [`nvimgcodecStatus_t::EXECUTION_FAILED`] when the library reports that the
    /// image was not encoded (for example, no backend for the format).
    ///
    /// # Panics
    ///
    /// If `pixels` is shorter than `width * height * 3`, or was not allocated
    /// in the device's primary context.
    pub fn encode_interleaved_rgb8(
        &self,
        pixels: &DeviceBuffer<u8>,
        width: u32,
        height: u32,
        format: EncodeFormat,
        stream: Option<&Stream>,
    ) -> Result<Vec<u8>> {
        let image = Rgb8Pixels {
            pixels,
            width,
            height,
        };
        let mut out = self.encode_batch_interleaved_rgb8(&[image], format, stream)?;
        Ok(out.swap_remove(0))
    }

    /// Encode every image of `batch` to `format` in one submission and return
    /// the compressed bytes in the same order. Image sizes may differ. Blocks
    /// until encoding is done. `stream` is the CUDA stream the pixels were last
    /// written on.
    ///
    /// The call fails as a whole if any image is not encoded. An empty batch is
    /// refused with [`nvimgcodecStatus_t::INVALID_PARAMETER`].
    ///
    /// # Panics
    ///
    /// If an image's `pixels` is shorter than `width * height * 3`, or was not
    /// allocated in the device's primary context.
    pub fn encode_batch_interleaved_rgb8(
        &self,
        batch: &[Rgb8Pixels<'_>],
        format: EncodeFormat,
        stream: Option<&Stream>,
    ) -> Result<Vec<Vec<u8>>> {
        for image in batch {
            check_rgb8_len(image.pixels.len(), image.width, image.height);
            check_primary_context(image.pixels)?;
        }
        let count = batch_len(batch.len())?;
        let n = nvimgcodec()?;

        let mut params = nvimgcodecEncodeParams_t::new();
        let mut jpeg = nvimgcodecJpegEncodeParams_t::new();
        let mut jpeg2k = nvimgcodecJpeg2kEncodeParams_t::new();
        let mut chroma = None;
        let codec: &[u8] = match format {
            EncodeFormat::Jpeg {
                quality,
                optimized_huffman,
            } => {
                chroma = Some(ChromaSubsampling::Css420);
                params.quality_type = nvimgcodecQualityType_t::Quality;
                params.quality_value = f32::from(quality.clamp(1, 100));
                jpeg.optimized_huffman = c_int::from(optimized_huffman);
                params.struct_next = (&raw mut jpeg).cast();
                b"jpeg"
            }
            EncodeFormat::Png => b"png",
            EncodeFormat::Jpeg2k {
                psnr,
                raw_codestream,
            } => {
                match psnr {
                    Some(db) => {
                        params.quality_type = nvimgcodecQualityType_t::Psnr;
                        params.quality_value = db;
                    }
                    None => params.quality_type = nvimgcodecQualityType_t::Lossless,
                }
                if raw_codestream {
                    jpeg2k.stream_type = nvimgcodecJpeg2kBitstreamType_t::J2k;
                }
                // Each level halves the image, so small images allow fewer. The
                // settings are shared, so the smallest image in the batch decides.
                let side = batch.iter().map(|i| i.width.min(i.height)).min();
                jpeg2k.num_resolutions = side
                    .and_then(u32::checked_ilog2)
                    .map_or(1, |l| l.clamp(1, 6));
                jpeg2k.mct_mode = 1;
                params.struct_next = (&raw mut jpeg2k).cast();
                b"jpeg2k"
            }
            EncodeFormat::Webp { quality } => {
                match quality {
                    Some(q) => {
                        params.quality_type = nvimgcodecQualityType_t::Quality;
                        params.quality_value = f32::from(q.clamp(1, 100));
                    }
                    None => params.quality_type = nvimgcodecQualityType_t::Lossless,
                }
                b"webp"
            }
            EncodeFormat::Bmp => b"bmp",
            EncodeFormat::Tiff { lzw } => {
                // For lossless TIFF the value selects the compression.
                params.quality_type = nvimgcodecQualityType_t::Lossless;
                params.quality_value = if lzw { 1.0 } else { 0.0 };
                b"tiff"
            }
        };

        // Declared first: the output streams write into these until destroyed.
        let mut outputs: Vec<Vec<u8>> = vec![Vec::new(); batch.len()];
        let output_base = outputs.as_mut_ptr();
        let infos: Vec<RawImageInfo> = batch
            .iter()
            .map(|image| {
                let mut info = rgb8_info(image.width, image.height);
                if let Some(chroma) = chroma {
                    info.chroma_subsampling = chroma;
                }
                for (dst, &src) in info.codec_name.iter_mut().zip(codec) {
                    *dst = src as c_char;
                }
                info
            })
            .collect();

        let create_stream = n.nvimgcodec_code_stream_create_to_host_mem()?;
        let mut images: Vec<Image<'_>> = Vec::with_capacity(batch.len());
        let mut code_streams: Vec<CodeStream<'_>> = Vec::with_capacity(batch.len());
        for (index, (image, info)) in batch.iter().zip(&infos).enumerate() {
            // The encoder only reads the image, so a shared borrow of the pixels
            // suffices. The image is private to this call: `decode` can never be
            // handed it.
            let ptr = image.pixels.as_raw().0 as *mut core::ffi::c_void;
            images.push(Image {
                raw: create_device_image(
                    self.instance,
                    ptr,
                    rgb8_info(image.width, image.height),
                    stream,
                )?,
                _buf: PhantomData,
            });
            let mut raw_stream: nvimgcodecCodeStream_t = core::ptr::null_mut();
            check(unsafe {
                create_stream(
                    self.instance.raw,
                    &mut raw_stream,
                    // SAFETY: `index < outputs.len()`, and `outputs` is not resized
                    // or otherwise touched while the streams exist.
                    output_base.add(index).cast(),
                    resize_vec,
                    info,
                )
            })?;
            code_streams.push(CodeStream {
                raw: raw_stream,
                _data: PhantomData,
            });
        }

        let encode = n.nvimgcodec_encoder_encode()?;
        let raw_images: Vec<_> = images.iter().map(|i| i.raw).collect();
        let raw_streams: Vec<_> = code_streams.iter().map(|s| s.raw).collect();
        let mut future: nvimgcodecFuture_t = core::ptr::null_mut();
        check(unsafe {
            encode(
                self.raw,
                raw_images.as_ptr(),
                raw_streams.as_ptr(),
                count,
                &params,
                &mut future,
            )
        })?;
        // Declared last, so dropped (and waited on) first.
        let future: Future<'_> = Future {
            raw: future,
            batch: batch.len(),
            statuses: OnceCell::new(),
            _inputs: PhantomData,
        };
        future.wait()?;
        let ok = future.all_succeeded()?;
        drop(future);
        drop(code_streams);
        if !ok {
            return Err(Error::Status {
                status: nvimgcodecStatus_t::EXECUTION_FAILED,
            });
        }
        Ok(outputs)
    }
}

impl Drop for Encoder<'_> {
    fn drop(&mut self) {
        if let Ok(n) = nvimgcodec()
            && let Ok(destroy) = n.nvimgcodec_encoder_destroy()
        {
            let _ = unsafe { destroy(self.raw) };
        }
    }
}
