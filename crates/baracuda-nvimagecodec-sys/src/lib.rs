// SPDX-License-Identifier: MIT OR Apache-2.0
//! Raw FFI + dynamic loader for NVIDIA **nvImageCodec** — the unified GPU
//! image codec library (JPEG / JPEG2000 / TIFF / PNG / BMP / WebP / ...).
//!
//! `baracuda-nvimagecodec` wraps this with a safe, typed API. Use this
//! crate directly only if you need a function that the safe layer
//! hasn't wrapped yet (in which case please file a bug).
//!
//! nvImageCodec supersedes the standalone nvJPEG (which baracuda also wraps
//! via [`baracuda-nvjpeg-sys`](https://docs.rs/baracuda-nvjpeg-sys)) and
//! exposes a single batched high-level decode/encode pipeline:
//!
//! ```text
//! Instance  ──►  CodeStream (input bitstream)  ──►  GetImageInfo
//!                Image      (output buffer)
//!                Decoder    ──►  Decode(streams[], images[], batch) ──► Future
//! ```
//!
//! Symbols resolve lazily via `libloading`; there is no link-time dependency
//! on `libnvimgcodec.so` / `nvimgcodec_0.dll`. The struct layouts and enum
//! discriminants below target the **nvImageCodec 0.10** C ABI
//! (`nvimgcodec.h`); the versioned `struct_type` / `struct_size` preamble on
//! every public struct is the library's forward-compat mechanism and is
//! populated by the `new()` constructors here.
//!
//! Most users want the safe [`baracuda-nvimagecodec`] wrapper.
//!
//! [`baracuda-nvimagecodec`]: https://docs.rs/baracuda-nvimagecodec

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    reason = "names mirror the vendor C API (FFI bindings)"
)]
#![warn(missing_debug_implementations)]

use core::ffi::{c_char, c_int, c_uchar, c_void};
use std::sync::OnceLock;

use baracuda_core::{Library, LoaderError, platform};
use baracuda_cuda_sys::runtime::cudaStream_t;
use baracuda_types::CudaStatus;

// ---- opaque handles -------------------------------------------------------

/// Opaque `nvimgcodecInstance_t` type (FFI binding).
pub type nvimgcodecInstance_t = *mut c_void;
/// Opaque `nvimgcodecCodeStream_t` type (FFI binding).
pub type nvimgcodecCodeStream_t = *mut c_void;
/// Opaque `nvimgcodecImage_t` type (FFI binding).
pub type nvimgcodecImage_t = *mut c_void;
/// Opaque `nvimgcodecDecoder_t` type (FFI binding).
pub type nvimgcodecDecoder_t = *mut c_void;
/// Opaque `nvimgcodecEncoder_t` type (FFI binding).
pub type nvimgcodecEncoder_t = *mut c_void;
/// Opaque `nvimgcodecFuture_t` type (FFI binding).
pub type nvimgcodecFuture_t = *mut c_void;

// ---- constants ------------------------------------------------------------

/// Fixed length of the `codec_name` field in [`nvimgcodecImageInfo_t`].
pub const NVIMGCODEC_MAX_CODEC_NAME_SIZE: usize = 256;
/// Maximum number of image planes carried by [`nvimgcodecImageInfo_t`].
pub const NVIMGCODEC_MAX_NUM_PLANES: usize = 32;
/// Maximum region dimensionality.
pub const NVIMGCODEC_MAX_NUM_DIM: usize = 5;
/// Maximum out-of-bounds fill channels.
pub const NVIMGCODEC_MAX_ROI_FILL_CHANNELS: usize = 5;

/// `device_id` sentinel: use the current CUDA device.
pub const NVIMGCODEC_DEVICE_CURRENT: c_int = -1;
/// `device_id` sentinel: CPU-only decode.
pub const NVIMGCODEC_DEVICE_CPU_ONLY: c_int = -99999;

// ---- structure type tag ---------------------------------------------------

/// Versioned struct discriminator. Every public struct begins with one of
/// these; the value must match the struct it heads. Ordering follows
/// `nvimgcodec.h` (sequential, no explicit hex values).
#[repr(i32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum nvimgcodecStructureType_t {
    /// Unknown variant.
    Unknown = 0,
    /// Properties variant.
    Properties = 1,
    /// Instance Create Info variant.
    InstanceCreateInfo = 2,
    /// Device Allocator variant.
    DeviceAllocator = 3,
    /// Pinned Allocator variant.
    PinnedAllocator = 4,
    /// Decode Params variant.
    DecodeParams = 5,
    /// Encode Params variant.
    EncodeParams = 6,
    /// Orientation variant.
    Orientation = 7,
    /// Region variant.
    Region = 8,
    /// Code Stream View variant.
    CodeStreamView = 9,
    /// Code Stream Info variant.
    CodeStreamInfo = 10,
    /// Image Info variant.
    ImageInfo = 11,
    /// Image Plane Info variant.
    ImagePlaneInfo = 12,
    /// Jpeg Image Info variant.
    JpegImageInfo = 13,
    /// Jpeg Encode Params variant.
    JpegEncodeParams = 14,
    /// Tile Geometry Info variant.
    TileGeometryInfo = 15,
    /// Jpeg2k Encode Params variant.
    Jpeg2kEncodeParams = 16,
    /// Backend variant.
    Backend = 17,
    /// Io Stream Desc variant.
    IoStreamDesc = 18,
    /// Framework Desc variant.
    FrameworkDesc = 19,
    /// Decoder Desc variant.
    DecoderDesc = 20,
    /// Encoder Desc variant.
    EncoderDesc = 21,
    /// Parser Desc variant.
    ParserDesc = 22,
    /// Image Desc variant.
    ImageDesc = 23,
    /// Code Stream Desc variant.
    CodeStreamDesc = 24,
    /// Debug Messenger Desc variant.
    DebugMessengerDesc = 25,
    /// Debug Message Data variant.
    DebugMessageData = 26,
    /// Extension Desc variant.
    ExtensionDesc = 27,
    /// Executor Desc variant.
    ExecutorDesc = 28,
    /// Backend Params variant.
    BackendParams = 29,
    /// Execution Params variant.
    ExecutionParams = 30,
}

// ---- value enums ----------------------------------------------------------

/// The library writes these into structs it is handed (`GetImageInfo`), and a later
/// release can report values this binding does not list, so each is a transparent
/// integer with named constants rather than a Rust `enum`.
macro_rules! c_enum {
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident = $value:expr,)* }) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
        pub struct $name(pub i32);

        impl $name {
            $($(#[$vmeta])* pub const $variant: Self = Self($value);)*
        }
    };
}

c_enum! {
/// Output sample layout. `P_*` are planar, `I_*` interleaved.
nvimgcodecSampleFormat_t {
    /// Unknown variant.
    Unknown = 0,
    /// Planar, channels unchanged from source.
    PUnchanged = 1,
    /// Interleaved, channels unchanged from source.
    IUnchanged = 2,
    /// PY variant.
    PY = 3,
    /// IY variant.
    IY = 4,
    /// PYA variant.
    PYA = 5,
    /// IYA variant.
    IYA = 6,
    /// PRGB variant.
    PRGB = 7,
    /// IRGB variant.
    IRGB = 8,
    /// PBGR variant.
    PBGR = 9,
    /// IBGR variant.
    IBGR = 10,
    /// PYUV variant.
    PYUV = 11,
    /// IYUV variant.
    IYUV = 12,
    /// PRGBA variant.
    PRGBA = 13,
    /// IRGBA variant.
    IRGBA = 14,
    /// PYCCK variant.
    PYCCK = 15,
    /// IYCCK variant.
    IYCCK = 16,
    /// PCMYK variant.
    PCMYK = 17,
    /// ICMYK variant.
    ICMYK = 18,
}
}

c_enum! {
/// Per-sample numeric type. The encoded value packs the byte-width in the
/// upper nibble (e.g. `UINT8 = 0x0802`, `FLOAT32 = 0x200B`).
nvimgcodecSampleDataType_t {
    /// Unknown variant.
    Unknown = 0,
    /// Int8 variant.
    Int8 = 0x0801,
    /// Uint8 variant.
    Uint8 = 0x0802,
    /// Int16 variant.
    Int16 = 0x1003,
    /// Uint16 variant.
    Uint16 = 0x1004,
    /// Int32 variant.
    Int32 = 0x2005,
    /// Uint32 variant.
    Uint32 = 0x2006,
    /// Int64 variant.
    Int64 = 0x4007,
    /// Uint64 variant.
    Uint64 = 0x4008,
    /// Float16 variant.
    Float16 = 0x1009,
    /// Float32 variant.
    Float32 = 0x200B,
    /// Float64 variant.
    Float64 = 0x400D,
}
}

c_enum! {
/// Chroma subsampling of the encoded image.
nvimgcodecChromaSubsampling_t {
    /// 4:4:4 (no subsampling).
    None = 0,
    /// Css422 variant.
    Css422 = 2,
    /// Css420 variant.
    Css420 = 3,
    /// Css440 variant.
    Css440 = 4,
    /// Css411 variant.
    Css411 = 5,
    /// Css410 variant.
    Css410 = 6,
    /// Gray variant.
    Gray = 7,
    /// Css410 V variant.
    Css410V = 8,
}
}

c_enum! {
/// Color interpretation of the samples.
nvimgcodecColorSpec_t {
    /// Unknown variant.
    Unknown = 0,
    /// Srgb variant.
    Srgb = 1,
    /// Gray variant.
    Gray = 2,
    /// Sycc variant.
    Sycc = 3,
    /// Cmyk variant.
    Cmyk = 4,
    /// Ycck variant.
    Ycck = 5,
    /// Palette variant.
    Palette = 6,
    /// Icc Profile variant.
    IccProfile = 7,
}
}

c_enum! {
/// Where the image `buffer` pointer lives.
nvimgcodecImageBufferKind_t {
    /// Unknown variant.
    Unknown = 0,
    /// Strided device (GPU) memory.
    StridedDevice = 1,
    /// Strided pinned/pageable host memory.
    StridedHost = 2,
}
}

// ---- processing status (bitfield) -----------------------------------------

/// Per-image processing status returned by the future. `uint32_t` bitfield;
/// `SUCCESS` (`0x1`) means the image decoded cleanly.
pub type nvimgcodecProcessingStatus_t = u32;

/// `NVIMGCODEC_PROCESSING_STATUS_UNKNOWN` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_UNKNOWN: nvimgcodecProcessingStatus_t = 0x0;
/// `NVIMGCODEC_PROCESSING_STATUS_SUCCESS` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_SUCCESS: nvimgcodecProcessingStatus_t = 0x1;
/// `NVIMGCODEC_PROCESSING_STATUS_SATURATED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_SATURATED: nvimgcodecProcessingStatus_t = 0x2;
/// `NVIMGCODEC_PROCESSING_STATUS_FAIL` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_FAIL: nvimgcodecProcessingStatus_t = 0x3;
/// `NVIMGCODEC_PROCESSING_STATUS_IMAGE_CORRUPTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_IMAGE_CORRUPTED: nvimgcodecProcessingStatus_t = 0x7;
/// `NVIMGCODEC_PROCESSING_STATUS_CODEC_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_CODEC_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0xb;
/// `NVIMGCODEC_PROCESSING_STATUS_BACKEND_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_BACKEND_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0x13;
/// `NVIMGCODEC_PROCESSING_STATUS_CODESTREAM_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_CODESTREAM_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0x83;

/// `NVIMGCODEC_PROCESSING_STATUS_ENCODING_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_ENCODING_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0x23;
/// `NVIMGCODEC_PROCESSING_STATUS_RESOLUTION_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_RESOLUTION_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0x43;
/// `NVIMGCODEC_PROCESSING_STATUS_COLOR_SPEC_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_COLOR_SPEC_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0x5;
/// `NVIMGCODEC_PROCESSING_STATUS_ORIENTATION_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_ORIENTATION_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0x9;
/// `NVIMGCODEC_PROCESSING_STATUS_ROI_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_ROI_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0x11;
/// `NVIMGCODEC_PROCESSING_STATUS_SAMPLING_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_SAMPLING_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0x21;
/// `NVIMGCODEC_PROCESSING_STATUS_SAMPLE_TYPE_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_SAMPLE_TYPE_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0x41;
/// `NVIMGCODEC_PROCESSING_STATUS_SAMPLE_FORMAT_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_SAMPLE_FORMAT_UNSUPPORTED: nvimgcodecProcessingStatus_t =
    0x81;
/// `NVIMGCODEC_PROCESSING_STATUS_NUM_IMAGES_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_NUM_IMAGES_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0x101;
/// `NVIMGCODEC_PROCESSING_STATUS_NUM_PLANES_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_NUM_PLANES_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0x201;
/// `NVIMGCODEC_PROCESSING_STATUS_NUM_CHANNELS_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_NUM_CHANNELS_UNSUPPORTED: nvimgcodecProcessingStatus_t =
    0x401;
/// `NVIMGCODEC_PROCESSING_STATUS_QUALITY_TYPE_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_QUALITY_TYPE_UNSUPPORTED: nvimgcodecProcessingStatus_t =
    0x801;
/// `NVIMGCODEC_PROCESSING_STATUS_QUALITY_VALUE_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_QUALITY_VALUE_UNSUPPORTED: nvimgcodecProcessingStatus_t =
    0x1001;
/// `NVIMGCODEC_PROCESSING_STATUS_TILING_UNSUPPORTED` constant.
pub const NVIMGCODEC_PROCESSING_STATUS_TILING_UNSUPPORTED: nvimgcodecProcessingStatus_t = 0x2001;

// ---- status ---------------------------------------------------------------

/// `nvimgcodecStatus_t` (FFI binding).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(transparent)]
pub struct nvimgcodecStatus_t(pub i32);

impl nvimgcodecStatus_t {
    /// Associated constant `SUCCESS`.
    pub const SUCCESS: Self = Self(0);
    /// Associated constant `NOT_INITIALIZED`.
    pub const NOT_INITIALIZED: Self = Self(1);
    /// Associated constant `INVALID_PARAMETER`.
    pub const INVALID_PARAMETER: Self = Self(2);
    /// Associated constant `BAD_CODESTREAM`.
    pub const BAD_CODESTREAM: Self = Self(3);
    /// Associated constant `CODESTREAM_UNSUPPORTED`.
    pub const CODESTREAM_UNSUPPORTED: Self = Self(4);
    /// Associated constant `ALLOCATOR_FAILURE`.
    pub const ALLOCATOR_FAILURE: Self = Self(5);
    /// Associated constant `EXECUTION_FAILED`.
    pub const EXECUTION_FAILED: Self = Self(6);
    /// Associated constant `ARCH_MISMATCH`.
    pub const ARCH_MISMATCH: Self = Self(7);
    /// Associated constant `INTERNAL_ERROR`.
    pub const INTERNAL_ERROR: Self = Self(8);
    /// Associated constant `IMPLEMENTATION_UNSUPPORTED`.
    pub const IMPLEMENTATION_UNSUPPORTED: Self = Self(9);
    /// Associated constant `MISSED_DEPENDENCIES`.
    pub const MISSED_DEPENDENCIES: Self = Self(10);
    /// Associated constant `EXTENSION_NOT_INITIALIZED`.
    pub const EXTENSION_NOT_INITIALIZED: Self = Self(11);
    /// Associated constant `EXTENSION_INVALID_PARAMETER`.
    pub const EXTENSION_INVALID_PARAMETER: Self = Self(12);
    /// Associated constant `EXTENSION_BAD_CODE_STREAM`.
    pub const EXTENSION_BAD_CODE_STREAM: Self = Self(13);
    /// Associated constant `EXTENSION_CODESTREAM_UNSUPPORTED`.
    pub const EXTENSION_CODESTREAM_UNSUPPORTED: Self = Self(14);
    /// Associated constant `EXTENSION_ALLOCATOR_FAILURE`.
    pub const EXTENSION_ALLOCATOR_FAILURE: Self = Self(15);
    /// Associated constant `EXTENSION_ARCH_MISMATCH`.
    pub const EXTENSION_ARCH_MISMATCH: Self = Self(16);
    /// Associated constant `EXTENSION_INTERNAL_ERROR`.
    pub const EXTENSION_INTERNAL_ERROR: Self = Self(17);
    /// Associated constant `EXTENSION_IMPLEMENTATION_NOT_SUPPORTED`.
    pub const EXTENSION_IMPLEMENTATION_NOT_SUPPORTED: Self = Self(18);
    /// Associated constant `EXTENSION_INCOMPLETE_BITSTREAM`.
    pub const EXTENSION_INCOMPLETE_BITSTREAM: Self = Self(19);
    /// Associated constant `EXTENSION_EXECUTION_FAILED`.
    pub const EXTENSION_EXECUTION_FAILED: Self = Self(20);
    /// Associated constant `EXTENSION_CUDA_CALL_ERROR`.
    pub const EXTENSION_CUDA_CALL_ERROR: Self = Self(21);
    /// Associated constant `RESOURCE_IN_USE`.
    pub const RESOURCE_IN_USE: Self = Self(22);

    /// Returns true iff `success`.
    pub const fn is_success(self) -> bool {
        self.0 == 0
    }
}

impl CudaStatus for nvimgcodecStatus_t {
    fn code(self) -> i32 {
        self.0
    }
    fn name(self) -> &'static str {
        match self.0 {
            0 => "NVIMGCODEC_STATUS_SUCCESS",
            1 => "NVIMGCODEC_STATUS_NOT_INITIALIZED",
            2 => "NVIMGCODEC_STATUS_INVALID_PARAMETER",
            3 => "NVIMGCODEC_STATUS_BAD_CODESTREAM",
            4 => "NVIMGCODEC_STATUS_CODESTREAM_UNSUPPORTED",
            5 => "NVIMGCODEC_STATUS_ALLOCATOR_FAILURE",
            6 => "NVIMGCODEC_STATUS_EXECUTION_FAILED",
            7 => "NVIMGCODEC_STATUS_ARCH_MISMATCH",
            8 => "NVIMGCODEC_STATUS_INTERNAL_ERROR",
            9 => "NVIMGCODEC_STATUS_IMPLEMENTATION_UNSUPPORTED",
            10 => "NVIMGCODEC_STATUS_MISSED_DEPENDENCIES",
            11 => "NVIMGCODEC_STATUS_EXTENSION_NOT_INITIALIZED",
            12 => "NVIMGCODEC_STATUS_EXTENSION_INVALID_PARAMETER",
            13 => "NVIMGCODEC_STATUS_EXTENSION_BAD_CODE_STREAM",
            14 => "NVIMGCODEC_STATUS_EXTENSION_CODESTREAM_UNSUPPORTED",
            15 => "NVIMGCODEC_STATUS_EXTENSION_ALLOCATOR_FAILURE",
            16 => "NVIMGCODEC_STATUS_EXTENSION_ARCH_MISMATCH",
            17 => "NVIMGCODEC_STATUS_EXTENSION_INTERNAL_ERROR",
            18 => "NVIMGCODEC_STATUS_EXTENSION_IMPLEMENTATION_NOT_SUPPORTED",
            19 => "NVIMGCODEC_STATUS_EXTENSION_INCOMPLETE_BITSTREAM",
            20 => "NVIMGCODEC_STATUS_EXTENSION_EXECUTION_FAILED",
            21 => "NVIMGCODEC_STATUS_EXTENSION_CUDA_CALL_ERROR",
            22 => "NVIMGCODEC_STATUS_RESOURCE_IN_USE",
            _ => "NVIMGCODEC_STATUS_UNRECOGNIZED",
        }
    }
    fn description(self) -> &'static str {
        match self.0 {
            0 => "success",
            3 => "codestream (bitstream) is malformed",
            4 => "codestream format is not supported by any backend",
            9 => "no installed backend can satisfy the request",
            10 => "a runtime dependency (codec extension) is missing",
            _ => "unrecognized nvImageCodec status code",
        }
    }
    fn is_success(self) -> bool {
        nvimgcodecStatus_t::is_success(self)
    }
    fn library(self) -> &'static str {
        "nvimgcodec"
    }
}

// ---- structs --------------------------------------------------------------

/// Library properties (version numbers). Returned by `nvimgcodecGetProperties`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct nvimgcodecProperties_t {
    /// Struct type field.
    pub struct_type: nvimgcodecStructureType_t,
    /// Size of `struct_` in bytes.
    pub struct_size: usize,
    /// Struct next field.
    pub struct_next: *mut c_void,
    /// Encoded library version.
    pub version: u32,
    /// CUDA runtime version the library was built against.
    pub cudart_version: u32,
}

impl nvimgcodecProperties_t {
    /// Create a new instance.
    pub fn new() -> Self {
        Self {
            struct_type: nvimgcodecStructureType_t::Properties,
            struct_size: core::mem::size_of::<Self>(),
            struct_next: core::ptr::null_mut(),
            version: 0,
            cudart_version: 0,
        }
    }
}

impl Default for nvimgcodecProperties_t {
    fn default() -> Self {
        Self::new()
    }
}

/// EXIF-style orientation descriptor embedded in [`nvimgcodecImageInfo_t`].
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct nvimgcodecOrientation_t {
    /// Struct type field.
    pub struct_type: nvimgcodecStructureType_t,
    /// Size of `struct_` in bytes.
    pub struct_size: usize,
    /// Struct next field.
    pub struct_next: *mut c_void,
    /// Rotation in degrees (0 / 90 / 180 / 270).
    pub rotated: c_int,
    /// Flip x field.
    pub flip_x: c_int,
    /// Flip y field.
    pub flip_y: c_int,
}

impl nvimgcodecOrientation_t {
    /// Create a new instance.
    pub fn new() -> Self {
        Self {
            struct_type: nvimgcodecStructureType_t::Orientation,
            struct_size: core::mem::size_of::<Self>(),
            struct_next: core::ptr::null_mut(),
            rotated: 0,
            flip_x: 0,
            flip_y: 0,
        }
    }
}

impl Default for nvimgcodecOrientation_t {
    fn default() -> Self {
        Self::new()
    }
}

/// One image plane's geometry + sample type.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct nvimgcodecImagePlaneInfo_t {
    /// Struct type field.
    pub struct_type: nvimgcodecStructureType_t,
    /// Size of `struct_` in bytes.
    pub struct_size: usize,
    /// Struct next field.
    pub struct_next: *mut c_void,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
    /// Bytes between successive rows.
    pub row_stride: usize,
    /// Num channels field.
    pub num_channels: u32,
    /// Sample type field.
    pub sample_type: nvimgcodecSampleDataType_t,
    /// Bits of precision actually used (0 = full width of `sample_type`).
    pub precision: u8,
}

impl nvimgcodecImagePlaneInfo_t {
    /// Create a new instance.
    pub fn new() -> Self {
        Self {
            struct_type: nvimgcodecStructureType_t::ImagePlaneInfo,
            struct_size: core::mem::size_of::<Self>(),
            struct_next: core::ptr::null_mut(),
            width: 0,
            height: 0,
            row_stride: 0,
            num_channels: 0,
            sample_type: nvimgcodecSampleDataType_t::Unknown,
            precision: 0,
        }
    }
}

impl Default for nvimgcodecImagePlaneInfo_t {
    fn default() -> Self {
        Self::new()
    }
}

/// Full image descriptor — both the queried metadata (from a code stream)
/// and the output spec (for an output image). The single most important
/// struct in the API.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct nvimgcodecImageInfo_t {
    /// Struct type field.
    pub struct_type: nvimgcodecStructureType_t,
    /// Size of `struct_` in bytes.
    pub struct_size: usize,
    /// Struct next field.
    pub struct_next: *mut c_void,
    /// NUL-terminated codec name (e.g. `b"jpeg"`, `b"png"`, `b"tiff"`).
    pub codec_name: [c_char; NVIMGCODEC_MAX_CODEC_NAME_SIZE],
    /// Color spec field.
    pub color_spec: nvimgcodecColorSpec_t,
    /// Chroma subsampling field.
    pub chroma_subsampling: nvimgcodecChromaSubsampling_t,
    /// Sample format field.
    pub sample_format: nvimgcodecSampleFormat_t,
    /// Orientation field.
    pub orientation: nvimgcodecOrientation_t,
    /// Num planes field.
    pub num_planes: u32,
    /// Plane info field.
    pub plane_info: [nvimgcodecImagePlaneInfo_t; NVIMGCODEC_MAX_NUM_PLANES],
    /// Output buffer pointer (device or host per `buffer_kind`). The library
    /// derives the required size from `plane_info` (`row_stride * height` per
    /// plane); there is no separate `buffer_size` field in `nvimgcodec.h`.
    pub buffer: *mut c_void,
    /// Buffer kind field.
    pub buffer_kind: nvimgcodecImageBufferKind_t,
    /// Cuda stream field.
    pub cuda_stream: cudaStream_t,
}

impl nvimgcodecImageInfo_t {
    /// Create a new instance.
    pub fn new() -> Self {
        Self {
            struct_type: nvimgcodecStructureType_t::ImageInfo,
            struct_size: core::mem::size_of::<Self>(),
            struct_next: core::ptr::null_mut(),
            codec_name: [0; NVIMGCODEC_MAX_CODEC_NAME_SIZE],
            color_spec: nvimgcodecColorSpec_t::Unknown,
            chroma_subsampling: nvimgcodecChromaSubsampling_t::None,
            sample_format: nvimgcodecSampleFormat_t::Unknown,
            orientation: nvimgcodecOrientation_t::new(),
            num_planes: 0,
            plane_info: [nvimgcodecImagePlaneInfo_t::new(); NVIMGCODEC_MAX_NUM_PLANES],
            buffer: core::ptr::null_mut(),
            buffer_kind: nvimgcodecImageBufferKind_t::Unknown,
            cuda_stream: core::ptr::null_mut(),
        }
    }
}

impl Default for nvimgcodecImageInfo_t {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for nvimgcodecImageInfo_t {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("nvimgcodecImageInfo_t")
            .field("sample_format", &self.sample_format)
            .field("color_spec", &self.color_spec)
            .field("num_planes", &self.num_planes)
            .field("buffer", &self.buffer)
            .field("buffer_kind", &self.buffer_kind)
            .finish_non_exhaustive()
    }
}

/// Library-instance creation parameters.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct nvimgcodecInstanceCreateInfo_t {
    /// Struct type field.
    pub struct_type: nvimgcodecStructureType_t,
    /// Size of `struct_` in bytes.
    pub struct_size: usize,
    /// Struct next field.
    pub struct_next: *mut c_void,
    /// Load the built-in codecs (jpeg, png, ...). Non-zero = yes.
    pub load_builtin_modules: c_int,
    /// Discover and load external codec extension modules. Non-zero = yes.
    pub load_extension_modules: c_int,
    /// Optional override for the extension search path (NUL-terminated).
    pub extension_modules_path: *const c_char,
    /// Create debug messenger field.
    pub create_debug_messenger: c_int,
    /// Debug messenger desc field.
    pub debug_messenger_desc: *const c_void,
    /// Message severity field.
    pub message_severity: u32,
    /// Message category field.
    pub message_category: u32,
}

impl nvimgcodecInstanceCreateInfo_t {
    /// Default instance: built-in + extension modules on, no debug messenger.
    pub fn new() -> Self {
        Self {
            struct_type: nvimgcodecStructureType_t::InstanceCreateInfo,
            struct_size: core::mem::size_of::<Self>(),
            struct_next: core::ptr::null_mut(),
            load_builtin_modules: 1,
            load_extension_modules: 1,
            extension_modules_path: core::ptr::null(),
            create_debug_messenger: 0,
            debug_messenger_desc: core::ptr::null(),
            message_severity: 0,
            message_category: 0,
        }
    }
}

impl Default for nvimgcodecInstanceCreateInfo_t {
    fn default() -> Self {
        Self::new()
    }
}

/// Decode-time parameters.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct nvimgcodecDecodeParams_t {
    /// Struct type field.
    pub struct_type: nvimgcodecStructureType_t,
    /// Size of `struct_` in bytes.
    pub struct_size: usize,
    /// Struct next field.
    pub struct_next: *mut c_void,
    /// Apply embedded EXIF orientation during decode. Non-zero = yes.
    pub apply_exif_orientation: c_int,
}

impl nvimgcodecDecodeParams_t {
    /// Create a new instance.
    pub fn new() -> Self {
        Self {
            struct_type: nvimgcodecStructureType_t::DecodeParams,
            struct_size: core::mem::size_of::<Self>(),
            struct_next: core::ptr::null_mut(),
            apply_exif_orientation: 1,
        }
    }
}

impl Default for nvimgcodecDecodeParams_t {
    fn default() -> Self {
        Self::new()
    }
}

/// Decoder/encoder execution parameters (device, threads, backends).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct nvimgcodecExecutionParams_t {
    /// Struct type field.
    pub struct_type: nvimgcodecStructureType_t,
    /// Size of `struct_` in bytes.
    pub struct_size: usize,
    /// Struct next field.
    pub struct_next: *mut c_void,
    /// Device allocator field.
    pub device_allocator: *mut c_void,
    /// Pinned allocator field.
    pub pinned_allocator: *mut c_void,
    /// Max num cpu threads field.
    pub max_num_cpu_threads: c_int,
    /// Executor field.
    pub executor: *mut c_void,
    /// Device ordinal.
    pub device_id: c_int,
    /// Pre init field.
    pub pre_init: c_int,
    /// Skip pre sync field.
    pub skip_pre_sync: c_int,
    /// Num backends field.
    pub num_backends: c_int,
    /// Backends field.
    pub backends: *const c_void,
    /// Number of entries in `selections` (nvImageCodec 0.10; 0 = no restriction).
    pub num_selections: c_int,
    /// Per-codec plugin selection (nvImageCodec 0.10).
    pub selections: *const c_void,
}

impl nvimgcodecExecutionParams_t {
    /// Default: current device, library-chosen thread count, all backends.
    pub fn new() -> Self {
        Self {
            struct_type: nvimgcodecStructureType_t::ExecutionParams,
            struct_size: core::mem::size_of::<Self>(),
            struct_next: core::ptr::null_mut(),
            device_allocator: core::ptr::null_mut(),
            pinned_allocator: core::ptr::null_mut(),
            max_num_cpu_threads: 0,
            executor: core::ptr::null_mut(),
            device_id: NVIMGCODEC_DEVICE_CURRENT,
            pre_init: 0,
            skip_pre_sync: 0,
            num_backends: 0,
            backends: core::ptr::null(),
            num_selections: 0,
            selections: core::ptr::null(),
        }
    }
}

impl Default for nvimgcodecExecutionParams_t {
    fn default() -> Self {
        Self::new()
    }
}

c_enum! {
/// `nvimgcodecQualityType_t`: how `quality_value` is read.
nvimgcodecQualityType_t {
    /// The codec's own default.
    Default = 0,
    /// Lossless.
    Lossless = 1,
    /// Codec quality factor (JPEG: 1 to 100).
    Quality = 2,
    /// Quantization step.
    QuantizationStep = 3,
    /// Target PSNR.
    Psnr = 4,
    /// Target size as a ratio of the raw image.
    SizeRatio = 5,
}
}

/// Encode parameters common to all codecs.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct nvimgcodecEncodeParams_t {
    /// Struct type field.
    pub struct_type: nvimgcodecStructureType_t,
    /// Size of `struct_` in bytes.
    pub struct_size: usize,
    /// Codec-specific extension, such as [`nvimgcodecJpegEncodeParams_t`].
    pub struct_next: *mut c_void,
    /// How `quality_value` is read.
    pub quality_type: nvimgcodecQualityType_t,
    /// Quality, in the units of `quality_type`.
    pub quality_value: f32,
}

impl nvimgcodecEncodeParams_t {
    /// Create a new instance.
    pub fn new() -> Self {
        Self {
            struct_type: nvimgcodecStructureType_t::EncodeParams,
            struct_size: core::mem::size_of::<Self>(),
            struct_next: core::ptr::null_mut(),
            quality_type: nvimgcodecQualityType_t::Default,
            quality_value: 0.0,
        }
    }
}

impl Default for nvimgcodecEncodeParams_t {
    fn default() -> Self {
        Self::new()
    }
}

/// JPEG-specific encode parameters, chained from `struct_next`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct nvimgcodecJpegEncodeParams_t {
    /// Struct type field.
    pub struct_type: nvimgcodecStructureType_t,
    /// Size of `struct_` in bytes.
    pub struct_size: usize,
    /// Struct next field.
    pub struct_next: *mut c_void,
    /// Non-zero: optimized Huffman tables.
    pub optimized_huffman: c_int,
}

impl nvimgcodecJpegEncodeParams_t {
    /// Create a new instance.
    pub fn new() -> Self {
        Self {
            struct_type: nvimgcodecStructureType_t::JpegEncodeParams,
            struct_size: core::mem::size_of::<Self>(),
            struct_next: core::ptr::null_mut(),
            optimized_huffman: 0,
        }
    }
}

impl Default for nvimgcodecJpegEncodeParams_t {
    fn default() -> Self {
        Self::new()
    }
}

c_enum! {
/// `nvimgcodecJpeg2kProgOrder_t`: JPEG2000 progression order.
nvimgcodecJpeg2kProgOrder_t {
    /// Layer, resolution, component, position.
    Lrcp = 0,
    /// Resolution, layer, component, position.
    Rlcp = 1,
    /// Resolution, position, component, layer.
    Rpcl = 2,
    /// Position, component, resolution, layer.
    Pcrl = 3,
    /// Component, position, resolution, layer.
    Cprl = 4,
}
}

c_enum! {
/// `nvimgcodecJpeg2kBitstreamType_t`: JPEG2000 output container.
nvimgcodecJpeg2kBitstreamType_t {
    /// Bare code stream.
    J2k = 0,
    /// `.jp2` file.
    Jp2 = 1,
}
}

/// JPEG2000-specific encode parameters, chained from `struct_next`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct nvimgcodecJpeg2kEncodeParams_t {
    /// Struct type field.
    pub struct_type: nvimgcodecStructureType_t,
    /// Size of `struct_` in bytes.
    pub struct_size: usize,
    /// Struct next field.
    pub struct_next: *mut c_void,
    /// Output container.
    pub stream_type: nvimgcodecJpeg2kBitstreamType_t,
    /// Progression order.
    pub prog_order: nvimgcodecJpeg2kProgOrder_t,
    /// Number of resolution levels.
    pub num_resolutions: u32,
    /// Code block width: 32 or 64.
    pub code_block_w: u32,
    /// Code block height: 32 or 64.
    pub code_block_h: u32,
    /// Non-zero: multiple component transform.
    pub mct_mode: c_int,
    /// Non-zero: high-throughput (HTJ2K) encoding.
    pub ht: c_int,
}

impl nvimgcodecJpeg2kEncodeParams_t {
    /// A `.jp2` file, RPCL order, 6 resolutions, 64 x 64 code blocks.
    pub fn new() -> Self {
        Self {
            struct_type: nvimgcodecStructureType_t::Jpeg2kEncodeParams,
            struct_size: core::mem::size_of::<Self>(),
            struct_next: core::ptr::null_mut(),
            stream_type: nvimgcodecJpeg2kBitstreamType_t::Jp2,
            prog_order: nvimgcodecJpeg2kProgOrder_t::Rpcl,
            num_resolutions: 6,
            code_block_w: 64,
            code_block_h: 64,
            mct_mode: 0,
            ht: 0,
        }
    }
}

impl Default for nvimgcodecJpeg2kEncodeParams_t {
    fn default() -> Self {
        Self::new()
    }
}

/// Grows (or shrinks) the host buffer an output code stream writes into.
pub type nvimgcodecResizeBufferFunc_t =
    unsafe extern "C" fn(ctx: *mut c_void, req_size: usize) -> *mut c_uchar;

// ---- function-pointer types ----------------------------------------------

/// Function-pointer type for `nvimgcodecGetProperties`.
pub type PFN_nvimgcodecGetProperties =
    unsafe extern "C" fn(properties: *mut nvimgcodecProperties_t) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecInstanceCreate`.
pub type PFN_nvimgcodecInstanceCreate = unsafe extern "C" fn(
    instance: *mut nvimgcodecInstance_t,
    create_info: *const nvimgcodecInstanceCreateInfo_t,
) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecInstanceDestroy`.
pub type PFN_nvimgcodecInstanceDestroy =
    unsafe extern "C" fn(instance: nvimgcodecInstance_t) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecCodeStreamCreateFromHostMem`.
pub type PFN_nvimgcodecCodeStreamCreateFromHostMem = unsafe extern "C" fn(
    instance: nvimgcodecInstance_t,
    code_stream: *mut nvimgcodecCodeStream_t,
    data: *const c_uchar,
    length: usize,
    // Optional `const nvimgcodecCodeStreamView_t*` (parse offset / image
    // limit). Added on nvImageCodec `main`; older 0.x releases omit it. We
    // always pass NULL — correct on new libraries, and on the C ABIs
    // baracuda targets (x86-64 SysV / Win64) an extra trailing pointer the
    // callee ignores is harmless on older ones.
    code_stream_view: *const c_void,
) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecCodeStreamCreateFromFile`.
pub type PFN_nvimgcodecCodeStreamCreateFromFile = unsafe extern "C" fn(
    instance: nvimgcodecInstance_t,
    code_stream: *mut nvimgcodecCodeStream_t,
    file_name: *const c_char,
    // Optional `const nvimgcodecCodeStreamView_t*`; see the HostMem variant.
    code_stream_view: *const c_void,
) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecCodeStreamGetImageInfo`.
pub type PFN_nvimgcodecCodeStreamGetImageInfo = unsafe extern "C" fn(
    code_stream: nvimgcodecCodeStream_t,
    image_info: *mut nvimgcodecImageInfo_t,
) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecCodeStreamDestroy`.
pub type PFN_nvimgcodecCodeStreamDestroy =
    unsafe extern "C" fn(code_stream: nvimgcodecCodeStream_t) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecImageCreate`.
pub type PFN_nvimgcodecImageCreate = unsafe extern "C" fn(
    instance: nvimgcodecInstance_t,
    image: *mut nvimgcodecImage_t,
    image_info: *const nvimgcodecImageInfo_t,
) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecImageGetImageInfo`.
pub type PFN_nvimgcodecImageGetImageInfo = unsafe extern "C" fn(
    image: nvimgcodecImage_t,
    image_info: *mut nvimgcodecImageInfo_t,
) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecImageDestroy`.
pub type PFN_nvimgcodecImageDestroy =
    unsafe extern "C" fn(image: nvimgcodecImage_t) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecDecoderCreate`.
pub type PFN_nvimgcodecDecoderCreate = unsafe extern "C" fn(
    instance: nvimgcodecInstance_t,
    decoder: *mut nvimgcodecDecoder_t,
    exec_params: *const nvimgcodecExecutionParams_t,
    options: *const c_char,
) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecDecoderDestroy`.
pub type PFN_nvimgcodecDecoderDestroy =
    unsafe extern "C" fn(decoder: nvimgcodecDecoder_t) -> nvimgcodecStatus_t;

/// Batched decode: `streams[0..batch_size]` ➜ `images[0..batch_size]`.
/// Asynchronous — completion is signalled through `*future`.
pub type PFN_nvimgcodecDecoderDecode = unsafe extern "C" fn(
    decoder: nvimgcodecDecoder_t,
    streams: *const nvimgcodecCodeStream_t,
    images: *const nvimgcodecImage_t,
    batch_size: c_int,
    params: *const nvimgcodecDecodeParams_t,
    future: *mut nvimgcodecFuture_t,
) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecFutureWaitForAll`.
pub type PFN_nvimgcodecFutureWaitForAll =
    unsafe extern "C" fn(future: nvimgcodecFuture_t) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecFutureGetProcessingStatus`.
pub type PFN_nvimgcodecFutureGetProcessingStatus = unsafe extern "C" fn(
    future: nvimgcodecFuture_t,
    processing_status: *mut nvimgcodecProcessingStatus_t,
    size: *mut usize,
) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecFutureDestroy`.
pub type PFN_nvimgcodecFutureDestroy =
    unsafe extern "C" fn(future: nvimgcodecFuture_t) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecCodeStreamCreateToHostMem`.
pub type PFN_nvimgcodecCodeStreamCreateToHostMem = unsafe extern "C" fn(
    instance: nvimgcodecInstance_t,
    code_stream: *mut nvimgcodecCodeStream_t,
    ctx: *mut c_void,
    resize_buffer_func: nvimgcodecResizeBufferFunc_t,
    image_info: *const nvimgcodecImageInfo_t,
) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecEncoderCreate`.
pub type PFN_nvimgcodecEncoderCreate = unsafe extern "C" fn(
    instance: nvimgcodecInstance_t,
    encoder: *mut nvimgcodecEncoder_t,
    exec_params: *const nvimgcodecExecutionParams_t,
    options: *const c_char,
) -> nvimgcodecStatus_t;

/// Function-pointer type for `nvimgcodecEncoderDestroy`.
pub type PFN_nvimgcodecEncoderDestroy =
    unsafe extern "C" fn(encoder: nvimgcodecEncoder_t) -> nvimgcodecStatus_t;

/// Batched encode: `images[0..batch_size]` into `streams[0..batch_size]`.
pub type PFN_nvimgcodecEncoderEncode = unsafe extern "C" fn(
    encoder: nvimgcodecEncoder_t,
    images: *const nvimgcodecImage_t,
    streams: *const nvimgcodecCodeStream_t,
    batch_size: c_int,
    params: *const nvimgcodecEncodeParams_t,
    future: *mut nvimgcodecFuture_t,
) -> nvimgcodecStatus_t;

// ---- loader ---------------------------------------------------------------

fn nvimgcodec_candidates() -> Vec<String> {
    // nvImageCodec does not follow the `<name>64_<major>.dll` CUDA DLL
    // convention; the Windows DLL is `nvimgcodec_0.dll` and the Linux
    // soname is `libnvimgcodec.so.0`. Provide an explicit candidate list.
    match platform::os_family() {
        platform::OsFamily::Linux => vec![
            "libnvimgcodec.so.0".to_string(),
            "libnvimgcodec.so".to_string(),
        ],
        platform::OsFamily::Windows => {
            vec!["nvimgcodec_0.dll".to_string(), "nvimgcodec.dll".to_string()]
        }
        _ => Vec::new(),
    }
}

macro_rules! nvimgcodec_fns {
    ($($name:ident as $sym:literal : $pfn:ty);* $(;)?) => {
        /// `Nvimgcodec` (FFI binding).
        pub struct Nvimgcodec {
            lib: Library,
            $($name: OnceLock<$pfn>,)*
        }
        impl core::fmt::Debug for Nvimgcodec {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_struct("Nvimgcodec").field("lib", &self.lib).finish_non_exhaustive()
            }
        }
        impl Nvimgcodec {
            $(
                /// `func` (func).
                pub fn $name(&self) -> Result<$pfn, LoaderError> {
                    if let Some(&p) = self.$name.get() { return Ok(p); }
                    let raw: *mut () = unsafe { self.lib.raw_symbol($sym)? };
                    let p: $pfn = unsafe { core::mem::transmute_copy::<*mut (), $pfn>(&raw) };
                    let _ = self.$name.set(p);
                    Ok(p)
                }
            )*
            fn empty(lib: Library) -> Self {
                Self { lib, $($name: OnceLock::new(),)* }
            }
        }
    };
}

nvimgcodec_fns! {
    // Library properties
    nvimgcodec_get_properties as "nvimgcodecGetProperties": PFN_nvimgcodecGetProperties;

    // Instance lifecycle
    nvimgcodec_instance_create as "nvimgcodecInstanceCreate": PFN_nvimgcodecInstanceCreate;
    nvimgcodec_instance_destroy as "nvimgcodecInstanceDestroy": PFN_nvimgcodecInstanceDestroy;

    // Code stream (input bitstream)
    nvimgcodec_code_stream_create_from_host_mem as "nvimgcodecCodeStreamCreateFromHostMem":
        PFN_nvimgcodecCodeStreamCreateFromHostMem;
    nvimgcodec_code_stream_create_from_file as "nvimgcodecCodeStreamCreateFromFile":
        PFN_nvimgcodecCodeStreamCreateFromFile;
    nvimgcodec_code_stream_get_image_info as "nvimgcodecCodeStreamGetImageInfo":
        PFN_nvimgcodecCodeStreamGetImageInfo;
    nvimgcodec_code_stream_destroy as "nvimgcodecCodeStreamDestroy":
        PFN_nvimgcodecCodeStreamDestroy;
    nvimgcodec_code_stream_create_to_host_mem as "nvimgcodecCodeStreamCreateToHostMem":
        PFN_nvimgcodecCodeStreamCreateToHostMem;

    // Encoder
    nvimgcodec_encoder_create as "nvimgcodecEncoderCreate": PFN_nvimgcodecEncoderCreate;
    nvimgcodec_encoder_destroy as "nvimgcodecEncoderDestroy": PFN_nvimgcodecEncoderDestroy;
    nvimgcodec_encoder_encode as "nvimgcodecEncoderEncode": PFN_nvimgcodecEncoderEncode;

    // Image (output buffer descriptor)
    nvimgcodec_image_create as "nvimgcodecImageCreate": PFN_nvimgcodecImageCreate;
    nvimgcodec_image_get_image_info as "nvimgcodecImageGetImageInfo":
        PFN_nvimgcodecImageGetImageInfo;
    nvimgcodec_image_destroy as "nvimgcodecImageDestroy": PFN_nvimgcodecImageDestroy;

    // Decoder
    nvimgcodec_decoder_create as "nvimgcodecDecoderCreate": PFN_nvimgcodecDecoderCreate;
    nvimgcodec_decoder_destroy as "nvimgcodecDecoderDestroy": PFN_nvimgcodecDecoderDestroy;
    nvimgcodec_decoder_decode as "nvimgcodecDecoderDecode": PFN_nvimgcodecDecoderDecode;

    // Future (async completion)
    nvimgcodec_future_wait_for_all as "nvimgcodecFutureWaitForAll":
        PFN_nvimgcodecFutureWaitForAll;
    nvimgcodec_future_get_processing_status as "nvimgcodecFutureGetProcessingStatus":
        PFN_nvimgcodecFutureGetProcessingStatus;
    nvimgcodec_future_destroy as "nvimgcodecFutureDestroy": PFN_nvimgcodecFutureDestroy;
}

/// Resolve the process-wide nvImageCodec loader, opening `libnvimgcodec`
/// lazily on first call.
pub fn nvimgcodec() -> Result<&'static Nvimgcodec, LoaderError> {
    static NVIMGCODEC: OnceLock<Nvimgcodec> = OnceLock::new();
    if let Some(n) = NVIMGCODEC.get() {
        return Ok(n);
    }
    let candidates: Vec<&'static str> = nvimgcodec_candidates()
        .into_iter()
        .map(|s| Box::leak(s.into_boxed_str()) as &'static str)
        .collect();
    let candidates_leaked: &'static [&'static str] = Box::leak(candidates.into_boxed_slice());
    let lib = Library::open("nvimgcodec", candidates_leaked)?;
    let n = Nvimgcodec::empty(lib);
    let _ = NVIMGCODEC.set(n);
    Ok(NVIMGCODEC.get().expect("OnceLock set or lost race"))
}
