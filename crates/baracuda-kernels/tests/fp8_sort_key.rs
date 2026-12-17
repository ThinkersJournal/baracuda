// SPDX-License-Identifier: MIT OR Apache-2.0
//! E4M3 sort key: the host path agrees with the device path for all 256 bit patterns.
//!
//! `Fp8E4M3Sort::as_float` has two bodies, one per `__CUDA_ARCH__` (device intrinsic, host arithmetic). This test
//! compiles a small program with `nvcc` whose host pass calls the host body and whose kernel calls the device body
//! for every byte, then compares the two results bit for bit (NaNs by class) and compares `<` over all 65536 pairs.
#![cfg(feature = "device-tests")]

use std::path::PathBuf;
use std::process::Command;

const PROGRAM: &str = r#"
#include <cstdio>
#include <cstring>
#include "baracuda_sort.cuh"
using baracuda::sort::Fp8E4M3Sort;

__global__ void decode(float* out, unsigned char* lt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 256) { Fp8E4M3Sort a; a.bits = (uint8_t)i; out[i] = a.as_float(); }
    if (i < 65536) {
        Fp8E4M3Sort a, b; a.bits = (uint8_t)(i >> 8); b.bits = (uint8_t)(i & 255);
        lt[i] = a < b;
    }
}

int main() {
    float* d_out; unsigned char* d_lt;
    cudaMalloc(&d_out, 256 * sizeof(float)); cudaMalloc(&d_lt, 65536);
    decode<<<256, 256>>>(d_out, d_lt);
    float dev[256]; static unsigned char dev_lt[65536];
    if (cudaMemcpy(dev, d_out, sizeof dev, cudaMemcpyDeviceToHost) != cudaSuccess) { printf("copy failed\n"); return 2; }
    cudaMemcpy(dev_lt, d_lt, 65536, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int i = 0; i < 256; ++i) {
        Fp8E4M3Sort a; a.bits = (uint8_t)i;
        float h = a.as_float();
        uint32_t hb, db; memcpy(&hb, &h, 4); memcpy(&db, &dev[i], 4);
        bool same = (h != h) ? (dev[i] != dev[i]) : (hb == db);
        if (!same) { ++bad; printf("value mismatch byte 0x%02x host=%a device=%a\n", i, h, dev[i]); }
    }
    for (int i = 0; i < 65536; ++i) {
        Fp8E4M3Sort a, b; a.bits = (uint8_t)(i >> 8); b.bits = (uint8_t)(i & 255);
        if ((unsigned char)(a < b) != dev_lt[i]) { ++bad; if (bad < 20) printf("order mismatch 0x%02x 0x%02x\n", i >> 8, i & 255); }
    }
    printf("mismatches=%d\n", bad);
    return bad ? 1 : 0;
}
"#;

#[test]
fn host_and_device_decode_agree_for_all_256_patterns() {
    let include =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../baracuda-kernels-sys/kernels/include");
    let dir = std::env::temp_dir().join(format!("baracuda_fp8_sort_key_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("check.cu");
    let exe = dir.join(if cfg!(windows) { "check.exe" } else { "check" });
    std::fs::write(&src, PROGRAM).unwrap();
    let nvcc = std::env::var_os("CUDA_PATH")
        .map(|p| {
            PathBuf::from(p)
                .join("bin")
                .join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" })
        })
        .unwrap_or_else(|| PathBuf::from("nvcc"));
    let built = Command::new(&nvcc)
        .arg("-arch=sm_80")
        .arg("-std=c++17")
        .arg("-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH")
        .arg("-I")
        .arg(&include)
        .arg("-o")
        .arg(&exe)
        .arg(&src)
        .output()
        .expect("nvcc starts");
    assert!(
        built.status.success(),
        "nvcc failed:\n{}\n{}",
        String::from_utf8_lossy(&built.stdout),
        String::from_utf8_lossy(&built.stderr)
    );
    let ran = Command::new(&exe).output().expect("check program starts");
    let out = String::from_utf8_lossy(&ran.stdout);
    assert!(
        ran.status.success(),
        "host and device decode differ:\n{out}"
    );
    assert!(out.contains("mismatches=0"), "unexpected output:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);
}
