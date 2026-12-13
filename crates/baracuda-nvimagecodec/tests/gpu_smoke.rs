// SPDX-License-Identifier: MIT OR Apache-2.0
//! GPU-gated nvImageCodec smoke tests: probe + decode tiny embedded images.
//!
//! These require both an NVIDIA GPU **and** a separately-installed
//! `libnvimgcodec` (see the crate README). They are gated behind the `device-tests` feature so a plain
//! `cargo test` stays green on machines without the codec library.
#![cfg(feature = "device-tests")]

use baracuda_driver::{Context, Device, DeviceBuffer, require_optional};
use baracuda_nvimagecodec::{
    CodeStream, DecodeParams, Decoder, EncodeFormat, Encoder, Image, Instance, Rgb8Pixels,
};

/// A minimal valid baseline JPEG encoding a 1×1 grayscale image (≈200 bytes).
#[rustfmt::skip]
const MIN_JPEG: &[u8] = &[
    0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01,
    0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43,
    0x00, 0x08, 0x06, 0x06, 0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09,
    0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D, 0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12,
    0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D, 0x1A, 0x1C, 0x1C, 0x20,
    0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28, 0x37, 0x29,
    0x2C, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32,
    0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01,
    0x00, 0x01, 0x01, 0x01, 0x11, 0x00, 0xFF, 0xC4, 0x00, 0x1F, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
    0x09, 0x0A, 0x0B, 0xFF, 0xC4, 0x00, 0xB5, 0x10, 0x00, 0x02, 0x01, 0x03,
    0x03, 0x02, 0x04, 0x03, 0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7D,
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06,
    0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
    0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72,
    0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45,
    0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
    0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3,
    0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
    0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9,
    0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4,
    0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01,
    0x00, 0x00, 0x3F, 0x00, 0x2B, 0xFF, 0xD9,
];

/// A minimal valid 1×1 opaque-red PNG (8-bit RGB, single IDAT).
#[rustfmt::skip]
const MIN_PNG: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, // signature
    0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52, // IHDR len + tag
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, // 1x1
    0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53, // bit depth 8, color type 2 (RGB)
    0xDE,
    0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, // IDAT len + tag
    0x78, 0x9C, 0x63, 0xF8, 0xCF, 0xC0, 0x00, 0x00, // zlib: filter 0 + RGB(255,0,0)
    0x03, 0x01, 0x01, 0x00,
    0xC9, 0xFE, 0x92, 0xEF,                         // IDAT CRC
    0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, // IEND
    0xAE, 0x42, 0x60, 0x82,
];

fn decode_one(bytes: &[u8], label: &str, expected: [u8; 3]) {
    baracuda_driver::init().unwrap();
    let device = Device::get(0).unwrap();
    let ctx = Context::primary(&device).unwrap();

    let instance = require_optional!(Instance::new(), "libnvimgcodec shared library");
    let decoder = Decoder::new(&instance).expect("nvimgcodecDecoderCreate");

    let stream = CodeStream::from_host_mem(&instance, bytes).expect("code stream");
    let info = stream.image_info().expect("image_info");
    eprintln!(
        "{label}: codec={:?} {}x{} fmt={:?}",
        info.codec_name, info.width, info.height, info.sample_format
    );
    assert_eq!(info.width, 1);
    assert_eq!(info.height, 1);

    let mut buf: DeviceBuffer<u8> =
        DeviceBuffer::zeros(&ctx, (info.width * info.height * 3) as usize).unwrap();
    let image = Image::new_interleaved_rgb8(&instance, &mut buf, info.width, info.height, None)
        .expect("image create");

    let future = decoder
        .decode(&stream, &image, &DecodeParams::default())
        .expect("decode");
    future.wait().expect("future wait");
    assert!(
        future.all_succeeded().expect("status"),
        "{label} decode failed"
    );

    // `image` borrows `buf` mutably for its whole scope (compile-time
    // use-after-free guard); drop it before reading the decoded pixels back.
    drop(future);
    drop(image);

    let mut host = [0u8; 3];
    buf.copy_to_host(&mut host).unwrap();
    assert_eq!(host, expected, "{label}: decoded pixel");
}

#[test]
fn decode_tiny_jpeg() {
    decode_one(MIN_JPEG, "jpeg", [128, 128, 128]);
}

#[test]
fn decode_tiny_png() {
    decode_one(MIN_PNG, "png", [255, 0, 0]);
}

#[test]
fn report_properties() {
    let instance = require_optional!(Instance::new(), "libnvimgcodec shared library");
    let props = instance.properties().expect("properties");
    eprintln!(
        "nvimgcodec version {:#x}, cudart {:#x}",
        props.version, props.cudart_version
    );
}

/// A smooth gradient, so JPEG's loss stays small.
fn gradient(width: u32, height: u32) -> Vec<u8> {
    let mut px = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            px.extend_from_slice(&[(x * 2) as u8, (y * 3) as u8, (x + y) as u8]);
        }
    }
    px
}

fn decode_rgb8(instance: &Instance, ctx: &Context, bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let decoder = Decoder::new(instance).expect("nvimgcodecDecoderCreate");
    let stream = CodeStream::from_host_mem(instance, bytes).expect("code stream");
    let info = stream.image_info().expect("image_info");
    let len = (info.width * info.height * 3) as usize;
    let mut buf: DeviceBuffer<u8> = DeviceBuffer::zeros(ctx, len).unwrap();
    {
        let image = Image::new_interleaved_rgb8(instance, &mut buf, info.width, info.height, None)
            .expect("image create");
        let future = decoder
            .decode(&stream, &image, &DecodeParams::default())
            .expect("decode");
        future.wait().expect("future wait");
        assert!(future.all_succeeded().expect("status"), "decode failed");
    }
    let mut host = vec![0u8; len];
    buf.copy_to_host(&mut host).unwrap();
    (info.width, info.height, host)
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    let total: u64 = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| u64::from(a.abs_diff(b)))
        .sum();
    total as f64 / a.len() as f64
}

#[test]
fn encode_png_and_jpeg_round_trip() {
    baracuda_driver::init().unwrap();
    let ctx = Context::primary(&Device::get(0).unwrap()).unwrap();
    let instance = require_optional!(Instance::new(), "libnvimgcodec shared library");
    let encoder = Encoder::new(&instance).expect("nvimgcodecEncoderCreate");

    let (w, h) = (96u32, 64u32);
    let src = gradient(w, h);
    let pixels = DeviceBuffer::from_slice(&ctx, &src).unwrap();
    let encode = |format| {
        encoder
            .encode_interleaved_rgb8(&pixels, w, h, format, None)
            .expect("encode")
    };

    let png = encode(EncodeFormat::Png);
    assert_eq!(&png[..4], b"\x89PNG");
    let (dw, dh, back) = decode_rgb8(&instance, &ctx, &png);
    assert_eq!((dw, dh), (w, h));
    assert_eq!(back, src, "PNG is lossless");

    let jpeg = |quality, optimized_huffman| {
        encode(EncodeFormat::Jpeg {
            quality,
            optimized_huffman,
        })
    };
    let high = jpeg(95, false);
    let low = jpeg(10, false);
    let optimized = jpeg(95, true);
    assert_eq!(&high[..2], [0xFF, 0xD8]);
    assert!(low.len() < high.len(), "{} !< {}", low.len(), high.len());
    assert!(
        optimized.len() < high.len(),
        "{} !< {}",
        optimized.len(),
        high.len()
    );
    let (dw, dh, high_back) = decode_rgb8(&instance, &ctx, &high);
    assert_eq!((dw, dh), (w, h));
    let (_, _, low_back) = decode_rgb8(&instance, &ctx, &low);
    let high_err = mean_abs_diff(&src, &high_back);
    let low_err = mean_abs_diff(&src, &low_back);
    eprintln!(
        "png={} jpeg95={} ({high_err:.2}) jpeg10={} ({low_err:.2}) jpeg95opt={}",
        png.len(),
        high.len(),
        low.len(),
        optimized.len()
    );
    assert!(high_err < 3.0, "{high_err}");
    assert!(low_err > high_err, "{low_err} !> {high_err}");
}

#[test]
fn batch_encode_and_decode_round_trip() {
    baracuda_driver::init().unwrap();
    let ctx = Context::primary(&Device::get(0).unwrap()).unwrap();
    let instance = require_optional!(Instance::new(), "libnvimgcodec shared library");
    let encoder = Encoder::new(&instance).expect("nvimgcodecEncoderCreate");
    let decoder = Decoder::new(&instance).expect("nvimgcodecDecoderCreate");

    // Different sizes, so that swapped or repeated outputs cannot pass.
    let sizes = [(96u32, 64u32), (33, 17), (64, 80)];
    let sources: Vec<Vec<u8>> = sizes.iter().map(|&(w, h)| gradient(w, h)).collect();
    let buffers: Vec<DeviceBuffer<u8>> = sources
        .iter()
        .map(|s| DeviceBuffer::from_slice(&ctx, s).unwrap())
        .collect();
    let batch: Vec<Rgb8Pixels> = buffers
        .iter()
        .zip(sizes)
        .map(|(pixels, (width, height))| Rgb8Pixels {
            pixels,
            width,
            height,
        })
        .collect();

    assert!(
        encoder
            .encode_batch_interleaved_rgb8(&[], EncodeFormat::Png, None)
            .is_err()
    );

    let encoded = encoder
        .encode_batch_interleaved_rgb8(&batch, EncodeFormat::Png, None)
        .expect("batch encode");
    assert_eq!(encoded.len(), sizes.len());

    let streams: Vec<CodeStream> = encoded
        .iter()
        .map(|b| CodeStream::from_host_mem(&instance, b).expect("code stream"))
        .collect();
    let mut decoded: Vec<DeviceBuffer<u8>> = sources
        .iter()
        .map(|s| DeviceBuffer::zeros(&ctx, s.len()).unwrap())
        .collect();
    {
        let images: Vec<Image> = decoded
            .iter_mut()
            .zip(sizes)
            .map(|(buf, (w, h))| {
                Image::new_interleaved_rgb8(&instance, buf, w, h, None).expect("image")
            })
            .collect();
        let pairs: Vec<_> = streams.iter().zip(&images).collect();
        let future = decoder
            .decode_batch(&pairs, &DecodeParams::default())
            .expect("batch decode");
        future.wait().expect("future wait");
        assert_eq!(future.processing_statuses().expect("status").len(), 3);
        // Asked again on purpose: the library itself answers only once.
        assert!(future.all_succeeded().expect("status"), "decode failed");
    }
    for (buf, src) in decoded.iter().zip(&sources) {
        let mut host = vec![0u8; src.len()];
        buf.copy_to_host(&mut host).unwrap();
        assert_eq!(&host, src);
    }

    // The smallest image (17 rows) limits the resolution levels of the batch.
    for raw_codestream in [false, true] {
        let format = EncodeFormat::Jpeg2k {
            psnr: None,
            raw_codestream,
        };
        let encoded = encoder
            .encode_batch_interleaved_rgb8(&batch, format, None)
            .expect("batch encode jpeg2000");
        for ((bytes, src), size) in encoded.iter().zip(&sources).zip(sizes) {
            let (w, h, back) = decode_rgb8(&instance, &ctx, bytes);
            assert_eq!((w, h), size);
            assert!(&back == src, "raw_codestream={raw_codestream} {size:?}");
        }
    }
}

#[test]
fn encode_jpeg2000_webp_and_bmp() {
    baracuda_driver::init().unwrap();
    let ctx = Context::primary(&Device::get(0).unwrap()).unwrap();
    let instance = require_optional!(Instance::new(), "libnvimgcodec shared library");
    let encoder = Encoder::new(&instance).expect("nvimgcodecEncoderCreate");

    let (w, h) = (96u32, 64u32);
    let src = gradient(w, h);
    let pixels = DeviceBuffer::from_slice(&ctx, &src).unwrap();
    let cases = [
        (
            "jp2 lossless",
            EncodeFormat::Jpeg2k {
                psnr: None,
                raw_codestream: false,
            },
            &b"\0\0\0\x0cjP  "[..],
            true,
        ),
        (
            "j2k lossless",
            EncodeFormat::Jpeg2k {
                psnr: None,
                raw_codestream: true,
            },
            &b"\xff\x4f\xff\x51"[..],
            true,
        ),
        (
            "jp2 30 dB",
            EncodeFormat::Jpeg2k {
                psnr: Some(30.0),
                raw_codestream: false,
            },
            &b"\0\0\0\x0cjP  "[..],
            false,
        ),
        (
            "webp lossless",
            EncodeFormat::Webp { quality: None },
            &b"RIFF"[..],
            true,
        ),
        (
            "webp 20",
            EncodeFormat::Webp { quality: Some(20) },
            &b"RIFF"[..],
            false,
        ),
        ("bmp", EncodeFormat::Bmp, &b"BM"[..], true),
    ];
    let mut failures = Vec::new();
    for (label, format, magic, lossless) in cases {
        let bytes = match encoder.encode_interleaved_rgb8(&pixels, w, h, format, None) {
            Ok(bytes) => bytes,
            Err(e) => {
                failures.push(format!("{label}: {e}"));
                continue;
            }
        };
        assert!(bytes.starts_with(magic), "{label}: {:?}", &bytes[..8]);
        let (dw, dh, back) = decode_rgb8(&instance, &ctx, &bytes);
        assert_eq!((dw, dh), (w, h), "{label}");
        let err = mean_abs_diff(&src, &back);
        eprintln!("{label}: {} bytes, mean error {err:.2}", bytes.len());
        let ok = if lossless {
            back == src
        } else {
            err > 0.0 && err < 12.0
        };
        if !ok {
            failures.push(format!("{label}: mean error {err:.2}"));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn encode_tiff_uncompressed_and_lzw() {
    baracuda_driver::init().unwrap();
    let ctx = Context::primary(&Device::get(0).unwrap()).unwrap();
    let instance = require_optional!(Instance::new(), "libnvimgcodec shared library");
    let encoder = Encoder::new(&instance).expect("nvimgcodecEncoderCreate");

    // One colour, so that LZW must shrink it.
    let (w, h) = (96u32, 64u32);
    let flat = vec![7u8; (w * h * 3) as usize];
    for src in [gradient(w, h), flat.clone()] {
        let pixels = DeviceBuffer::from_slice(&ctx, &src).unwrap();
        let [plain, lzw] = [false, true].map(|lzw| {
            let bytes = encoder
                .encode_interleaved_rgb8(&pixels, w, h, EncodeFormat::Tiff { lzw }, None)
                .expect("encode tiff");
            assert_eq!(&bytes[..4], b"II*\0", "lzw={lzw}");
            let (dw, dh, back) = decode_rgb8(&instance, &ctx, &bytes);
            assert_eq!((dw, dh), (w, h));
            assert!(back == src, "lzw={lzw} is lossless");
            bytes.len()
        });
        eprintln!("tiff plain={plain} lzw={lzw}");
        assert!(plain >= src.len(), "{plain} < {}", src.len());
        if src == flat {
            assert!(lzw < src.len() / 4, "{lzw}");
        }
    }
}

#[test]
fn decode_to_planar_rgb() {
    baracuda_driver::init().unwrap();
    let ctx = Context::primary(&Device::get(0).unwrap()).unwrap();
    let instance = require_optional!(Instance::new(), "libnvimgcodec shared library");
    let encoder = Encoder::new(&instance).expect("nvimgcodecEncoderCreate");
    let decoder = Decoder::new(&instance).expect("nvimgcodecDecoderCreate");

    // Width and height differ, and so do the three channels.
    let (w, h) = (96u32, 64u32);
    let src = gradient(w, h);
    let planes: Vec<u8> = (0..3)
        .flat_map(|c| src.iter().skip(c).step_by(3).copied())
        .collect();
    let pixels = DeviceBuffer::from_slice(&ctx, &src).unwrap();
    let decode = |format| {
        let bytes = encoder
            .encode_interleaved_rgb8(&pixels, w, h, format, None)
            .expect("encode");
        let stream = CodeStream::from_host_mem(&instance, &bytes).expect("code stream");
        let mut buf: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, src.len()).unwrap();
        {
            let image = Image::new_planar_rgb8(&instance, &mut buf, w, h, None).expect("image");
            let future = decoder
                .decode(&stream, &image, &DecodeParams::default())
                .expect("decode");
            future.wait().expect("future wait");
            assert!(future.all_succeeded().expect("status"), "decode failed");
        }
        let mut host = vec![0u8; src.len()];
        buf.copy_to_host(&mut host).unwrap();
        host
    };

    assert!(decode(EncodeFormat::Png) == planes, "png");
    let jpeg = decode(EncodeFormat::Jpeg {
        quality: 95,
        optimized_huffman: false,
    });
    let err = mean_abs_diff(&planes, &jpeg);
    assert!(err < 3.0, "jpeg mean error {err:.2}");
}

/// A buffer outside the primary context is refused: decoding into one read back
/// as zeros while reporting success.
#[test]
#[should_panic(expected = "primary context")]
fn a_buffer_outside_the_primary_context_is_refused() {
    baracuda_driver::init().unwrap();
    let ctx = Context::new(&Device::get(0).unwrap()).unwrap();
    // `require_optional!` returns from the test, which `should_panic` would
    // report as a failure, so a missing library panics with the same words.
    let instance = Instance::new().expect("primary context test needs libnvimgcodec");
    let mut buf: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, 3).unwrap();
    let _ = Image::new_interleaved_rgb8(&instance, &mut buf, 1, 1, None);
}
