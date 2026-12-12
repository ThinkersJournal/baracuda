// SPDX-License-Identifier: MIT OR Apache-2.0
//! Real-GPU smoke tests for the Phase 22 cuSOLVER FFI facade.
//!
//! Each plan family gets at least one FFI symbol smoke test that
//! verifies the symbol is callable, runs successfully on a valid
//! input, reports `info == 0`, and returns a result that satisfies the
//! operation's defining identity (`A = U S V^T`, `A x = b`, ...), so a
//! wrong dtype, swapped argument or unwritten output fails.
//!
//! Coverage matches the deliverables of Phase 22:
//! - Cholesky (f32 + c-free)
//! - LU (f32)
//! - QR (f32)
//! - SVD (f32)
//! - SVD-batched Jacobi (f32)
//! - SVDA-batched (f32)
//! - Eigh (f32 symmetric + c32 Hermitian — complex variant)
//! - Eig (f32 — packed wr/wi)
//! - LstSq (f32)
//! - Solve (f32)
//! - Inverse (f32)
//! - ormqr (f32) — composes with QR for dense-Q materialization.
//!
//! Gated behind the `device-tests` feature — requires a real CUDA device.

// Many `dev_*` buffers are written by the FFI side (cuSOLVER mutates
// them through raw pointers), but the Rust side only reads `.as_raw()`
// — the borrow checker can't see the write-through, so it warns about
// unused-mut. Silence project-wide since every test exhibits this.
#![allow(
    unused_mut,
    reason = "test bindings are kept uniform across cases; some are never mutated"
)]
#![cfg(feature = "device-tests")]

use core::ffi::c_void;

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, init};
use baracuda_kernels_sys::{
    CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_SIDE_LEFT, CUDA_R_32F, CUSOLVER_EIG_MODE_VECTOR,
    baracuda_kernels_cholesky_f32_run, baracuda_kernels_cholesky_f32_workspace_size,
    baracuda_kernels_eig_run, baracuda_kernels_eig_workspace_size, baracuda_kernels_eigh_c32_run,
    baracuda_kernels_eigh_c32_workspace_size, baracuda_kernels_eigh_f32_run,
    baracuda_kernels_eigh_f32_workspace_size, baracuda_kernels_inverse_f32_run,
    baracuda_kernels_inverse_f32_workspace_size, baracuda_kernels_lstsq_f32_run,
    baracuda_kernels_lstsq_f32_workspace_size, baracuda_kernels_lu_f32_run,
    baracuda_kernels_lu_f32_workspace_size, baracuda_kernels_ormqr_f32_run,
    baracuda_kernels_qr_f32_run, baracuda_kernels_qr_f32_workspace_size,
    baracuda_kernels_solve_f32_run, baracuda_kernels_solve_f32_workspace_size,
    baracuda_kernels_svd_batched_f32_run, baracuda_kernels_svd_batched_f32_workspace_size,
    baracuda_kernels_svd_f32_run, baracuda_kernels_svd_f32_workspace_size,
    baracuda_kernels_svda_batched_f32_run, baracuda_kernels_svda_batched_f32_workspace_size,
};

fn setup() -> (Context, Stream) {
    init().expect("driver init");
    let device = Device::get(0).expect("device 0");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    (ctx, stream)
}

/// Build a deterministic SPD matrix `A = M·M^T + n·I` (column-major,
/// which equals row-major for the symmetric output).
fn spd_matrix_f32(n: usize, seed: u32) -> Vec<f32> {
    let mut m = vec![0f32; n * n];
    let mut s = seed.wrapping_mul(0x9E37_79B1);
    for v in m.iter_mut() {
        s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
        let f = ((s >> 8) as f32 / (1u32 << 24) as f32) - 0.5;
        *v = f;
    }
    let mut a = vec![0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0f32;
            for kk in 0..n {
                acc += m[i * n + kk] * m[j * n + kk];
            }
            a[i * n + j] = acc;
        }
        a[i * n + i] += n as f32;
    }
    a
}

/// Deterministic non-singular column-major matrix `A = I + 0.3 * R`
/// (R pseudo-random `[-0.5, 0.5]`).
fn nonsingular_f32(n: usize, seed: u32) -> Vec<f32> {
    let mut a = vec![0f32; n * n];
    let mut s = seed.wrapping_mul(0x9E37_79B1);
    for j in 0..n {
        for i in 0..n {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let f = ((s >> 8) as f32 / (1u32 << 24) as f32) - 0.5;
            a[j * n + i] = 0.3 * f + if i == j { 1.0 } else { 0.0 };
        }
    }
    a
}

/// Deterministic tall matrix `[M, N]` column-major with `M >= N`.
fn tall_matrix_f32(m: usize, n: usize, seed: u32) -> Vec<f32> {
    let mut a = vec![0f32; m * n];
    let mut s = seed.wrapping_mul(0x9E37_79B1);
    for v in a.iter_mut() {
        s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
        let f = ((s >> 8) as f32 / (1u32 << 24) as f32) - 0.5;
        *v = f;
    }
    // Bias the diagonal to keep it well-conditioned.
    for k in 0..n.min(m) {
        a[k * m + k] += 2.0;
    }
    a
}

/// Downloads a device buffer of `len` elements.
fn host(buf: &DeviceBuffer<f32>, len: usize) -> Vec<f32> {
    let mut v = vec![0f32; len];
    buf.copy_to_host(&mut v).expect("download");
    v
}

/// Column-major product of an `m x k` and a `k x n` matrix.
fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    for j in 0..n {
        for i in 0..m {
            c[j * m + i] = (0..k).map(|l| a[l * m + i] * b[j * k + l]).sum();
        }
    }
    c
}

/// Transpose of a column-major `m x n` matrix.
fn transpose(a: &[f32], m: usize, n: usize) -> Vec<f32> {
    (0..m * n).map(|x| a[(x % n) * m + x / n]).collect()
}

fn identity(n: usize) -> Vec<f32> {
    (0..n * n)
        .map(|x| if x % (n + 1) == 0 { 1.0 } else { 0.0 })
        .collect()
}

/// The upper triangle (the `R` of a factorization) of a column-major `m x n` matrix, as `k x n`.
fn upper(a: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    (0..k * n)
        .map(|x| {
            let (i, j) = (x % k, x / k);
            if i <= j { a[j * m + i] } else { 0.0 }
        })
        .collect()
}

/// `u[:, ..k] * diag(s) * v^T`, with `u` `m x k`, `vt` `k x n`.
fn usvt(u: &[f32], s: &[f32], vt: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let us: Vec<f32> = (0..m * k).map(|x| u[x] * s[x / m]).collect();
    matmul(&us, vt, m, k, n)
}

/// Every element within `1e-4` of the expected one, relative to the largest expected magnitude (at least 1).
fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let tol = 1e-4 * want.iter().fold(1f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "{what}: element {i}: got {g}, want {w}"
        );
    }
}

#[test]
fn cholesky_f32_ffi() {
    let (ctx, stream) = setup();
    let n: i32 = 6;
    let a_host = spd_matrix_f32(n as usize, 0xC0DE_F00D);
    let mut dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, 1).expect("alloc info");

    let mut ws_bytes: usize = 0;
    let status =
        unsafe { baracuda_kernels_cholesky_f32_workspace_size(n, n, &mut ws_bytes as *mut _) };
    assert_eq!(status, 0, "cholesky_f32_workspace_size status");
    assert!(ws_bytes > 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_bytes).expect("alloc ws");

    let status = unsafe {
        baracuda_kernels_cholesky_f32_run(
            CUBLAS_FILL_MODE_UPPER,
            n,
            n,
            dev_a.as_raw().0 as *mut c_void,
            dev_info.as_raw().0 as *mut i32,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0, "cholesky_f32_run status");
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; 1];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    assert_eq!(info_host[0], 0, "cholesky info != 0 (SPD failure)");

    let nu = n as usize;
    let u = upper(&host(&dev_a, nu * nu), nu, nu, nu);
    let utu = matmul(&transpose(&u, nu, nu), &u, nu, nu, nu);
    assert_close("cholesky U^T U = A", &utu, &a_host);
}

#[test]
fn lu_f32_ffi() {
    let (ctx, stream) = setup();
    let n: i32 = 5;
    let a_host = nonsingular_f32(n as usize, 0x42);
    let mut dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    let mut dev_pivot: DeviceBuffer<i32> =
        DeviceBuffer::zeros(&ctx, n as usize).expect("alloc pivot");
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, 1).expect("alloc info");

    let mut ws_bytes: usize = 0;
    let status =
        unsafe { baracuda_kernels_lu_f32_workspace_size(n, n, n, &mut ws_bytes as *mut _) };
    assert_eq!(status, 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_bytes).expect("alloc ws");

    let status = unsafe {
        baracuda_kernels_lu_f32_run(
            n,
            n,
            n,
            dev_a.as_raw().0 as *mut c_void,
            dev_pivot.as_raw().0 as *mut i32,
            dev_info.as_raw().0 as *mut i32,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; 1];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    assert_eq!(info_host[0], 0, "lu info != 0");

    let nu = n as usize;
    let lu = host(&dev_a, nu * nu);
    let mut pivot = vec![0i32; nu];
    dev_pivot.copy_to_host(&mut pivot).expect("dl pivot");
    let mut pa = a_host.clone();
    for (i, &p) in pivot.iter().enumerate() {
        for j in 0..nu {
            pa.swap(j * nu + i, j * nu + (p as usize - 1));
        }
    }
    let l: Vec<f32> = (0..nu * nu)
        .map(|x| match (x % nu).cmp(&(x / nu)) {
            core::cmp::Ordering::Greater => lu[x],
            core::cmp::Ordering::Equal => 1.0,
            core::cmp::Ordering::Less => 0.0,
        })
        .collect();
    let product = matmul(&l, &upper(&lu, nu, nu, nu), nu, nu, nu);
    assert_close("lu L U = P A", &product, &pa);
}

#[test]
fn qr_f32_ffi() {
    let (ctx, stream) = setup();
    let (m, n) = (6i32, 4i32);
    let a_host = tall_matrix_f32(m as usize, n as usize, 0x77);
    let mut dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    let mut dev_tau: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, m.min(n) as usize).expect("tau");
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, 1).expect("info");

    let mut ws_bytes: usize = 0;
    let status =
        unsafe { baracuda_kernels_qr_f32_workspace_size(m, n, m, &mut ws_bytes as *mut _) };
    assert_eq!(status, 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_bytes).expect("ws");

    let status = unsafe {
        baracuda_kernels_qr_f32_run(
            m,
            n,
            m,
            dev_a.as_raw().0 as *mut c_void,
            dev_tau.as_raw().0 as *mut c_void,
            dev_info.as_raw().0 as *mut i32,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; 1];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    assert_eq!(info_host[0], 0, "qr info != 0");

    let (mu, nu) = (m as usize, n as usize);
    let r = upper(&host(&dev_a, mu * nu), mu, nu, nu);
    let rtr = matmul(&transpose(&r, nu, nu), &r, nu, nu, nu);
    let ata = matmul(&transpose(&a_host, mu, nu), &a_host, nu, mu, nu);
    assert_close("qr R^T R = A^T A", &rtr, &ata);
}

#[test]
fn ormqr_f32_ffi() {
    // Compose qr + ormqr to materialize dense Q over a caller-staged
    // identity matrix.
    let (ctx, stream) = setup();
    let (m, n) = (5i32, 5i32);
    let k = m.min(n);
    let a_host = tall_matrix_f32(m as usize, n as usize, 0xAB);
    let mut dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    let mut dev_tau: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, k as usize).expect("tau");
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, 1).expect("info");

    // Identity matrix staged in the Q output.
    let mu = m as usize;
    let mut id_host = vec![0f32; mu * mu];
    for i in 0..mu {
        id_host[i * mu + i] = 1.0;
    }
    let mut dev_q = DeviceBuffer::from_slice(&ctx, &id_host).expect("stage identity");

    // QR workspace (geqrf-only — ormqr workspace will be sized separately).
    let mut ws_bytes: usize = 0;
    let status =
        unsafe { baracuda_kernels_qr_f32_workspace_size(m, n, m, &mut ws_bytes as *mut _) };
    assert_eq!(status, 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_bytes).expect("ws");

    // 1. geqrf
    let status = unsafe {
        baracuda_kernels_qr_f32_run(
            m,
            n,
            m,
            dev_a.as_raw().0 as *mut c_void,
            dev_tau.as_raw().0 as *mut c_void,
            dev_info.as_raw().0 as *mut i32,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);

    // 2. ormqr — left, op=N, K reflectors. Pre-staged identity Q gets
    //    overwritten with dense Q. ormqr internally allocates its own
    //    workspace; we re-use the QR workspace allocation which is at
    //    least as large for these small dims.
    let status = unsafe {
        baracuda_kernels_ormqr_f32_run(
            CUBLAS_SIDE_LEFT,
            CUBLAS_OP_N,
            m,
            m,
            k,
            dev_a.as_raw().0 as *const c_void,
            m,
            dev_tau.as_raw().0 as *const c_void,
            dev_q.as_raw().0 as *mut c_void,
            m,
            dev_info.as_raw().0 as *mut i32,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; 1];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    assert_eq!(info_host[0], 0, "ormqr info != 0");

    let q = host(&dev_q, mu * mu);
    let qtq = matmul(&transpose(&q, mu, mu), &q, mu, mu, mu);
    assert_close("ormqr Q^T Q = I", &qtq, &identity(mu));
    let r = upper(&host(&dev_a, mu * mu), mu, mu, mu);
    assert_close("ormqr Q R = A", &matmul(&q, &r, mu, mu, mu), &a_host);
}

#[test]
fn svd_f32_ffi() {
    let (ctx, stream) = setup();
    let (m, n) = (5i32, 3i32);
    let k = m.min(n);
    let a_host = tall_matrix_f32(m as usize, n as usize, 0xBE);
    let mut dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    let mut dev_s: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, k as usize).expect("s");
    let mut dev_u: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, (m * m) as usize).expect("u");
    let mut dev_vt: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, (n * n) as usize).expect("vt");
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, 1).expect("info");

    let mut ws_bytes: usize = 0;
    let status = unsafe { baracuda_kernels_svd_f32_workspace_size(m, n, &mut ws_bytes as *mut _) };
    assert_eq!(status, 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_bytes).expect("ws");

    let status = unsafe {
        baracuda_kernels_svd_f32_run(
            b'A',
            b'A',
            m,
            n,
            m,
            dev_a.as_raw().0 as *mut c_void,
            m,
            n,
            dev_s.as_raw().0 as *mut c_void,
            dev_u.as_raw().0 as *mut c_void,
            dev_vt.as_raw().0 as *mut c_void,
            dev_info.as_raw().0 as *mut i32,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; 1];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    assert_eq!(info_host[0], 0, "svd info != 0");

    let (mu, nu, ku) = (m as usize, n as usize, k as usize);
    let s = host(&dev_s, ku);
    assert!(
        s.windows(2).all(|w| w[0] >= w[1]) && s[ku - 1] > 0.0,
        "{s:?}"
    );
    let product = usvt(
        &host(&dev_u, mu * mu),
        &s,
        &host(&dev_vt, nu * nu),
        mu,
        ku,
        nu,
    );
    assert_close("svd U S V^T = A", &product, &a_host);
}

#[test]
fn svd_batched_f32_ffi() {
    let (ctx, stream) = setup();
    let n: i32 = 4;
    let b: i32 = 2;
    let bu = b as usize;
    let nu = n as usize;
    // Two SPD slots so the Jacobi-batched run converges deterministically.
    let mut a_host = vec![0f32; bu * nu * nu];
    for slot in 0..bu {
        let sub = spd_matrix_f32(nu, 0xABCD ^ slot as u32);
        a_host[slot * nu * nu..(slot + 1) * nu * nu].copy_from_slice(&sub);
    }
    let mut dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    let mut dev_s: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, (b * n) as usize).expect("s");
    let mut dev_u: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, (b * n * n) as usize).expect("u");
    let mut dev_v: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, (b * n * n) as usize).expect("v");
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, bu).expect("info");

    let mut ws_bytes: usize = 0;
    let status = unsafe {
        baracuda_kernels_svd_batched_f32_workspace_size(
            CUSOLVER_EIG_MODE_VECTOR,
            n,
            b,
            &mut ws_bytes as *mut _,
        )
    };
    assert_eq!(status, 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_bytes).expect("ws");

    let status = unsafe {
        baracuda_kernels_svd_batched_f32_run(
            CUSOLVER_EIG_MODE_VECTOR,
            n,
            n,
            n,
            n,
            dev_a.as_raw().0 as *mut c_void,
            dev_s.as_raw().0 as *mut c_void,
            dev_u.as_raw().0 as *mut c_void,
            dev_v.as_raw().0 as *mut c_void,
            dev_info.as_raw().0 as *mut i32,
            b,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; bu];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    for (i, &v) in info_host.iter().enumerate() {
        assert_eq!(v, 0, "svd-batched slot {} info != 0", i);
    }

    let s = host(&dev_s, bu * nu);
    let u = host(&dev_u, bu * nu * nu);
    let v = host(&dev_v, bu * nu * nu);
    for slot in 0..bu {
        let at = slot * nu * nu..(slot + 1) * nu * nu;
        let vt = transpose(&v[at.clone()], nu, nu);
        let product = usvt(&u[at.clone()], &s[slot * nu..], &vt, nu, nu, nu);
        assert_close("svd-batched U S V^T = A", &product, &a_host[at]);
    }
}

#[test]
fn svda_batched_f32_ffi() {
    let (ctx, stream) = setup();
    let (m, n) = (4i32, 3i32);
    let rank = n; // full thin SVD per slot
    let b: i32 = 2;
    let bu = b as usize;
    let mut a_host = vec![0f32; (b * m * n) as usize];
    for slot in 0..bu {
        let sub = tall_matrix_f32(m as usize, n as usize, 0x1234 ^ slot as u32);
        let base = slot * (m * n) as usize;
        a_host[base..base + sub.len()].copy_from_slice(&sub);
    }
    let dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    let mut dev_s: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, (b * rank) as usize).expect("s");
    let mut dev_u: DeviceBuffer<f32> =
        DeviceBuffer::zeros(&ctx, (b * m * rank) as usize).expect("u");
    let mut dev_v: DeviceBuffer<f32> =
        DeviceBuffer::zeros(&ctx, (b * n * rank) as usize).expect("v");
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, bu).expect("info");
    let mut h_r_nrm_f = vec![0f64; bu];

    let mut ws_bytes: usize = 0;
    let status = unsafe {
        baracuda_kernels_svda_batched_f32_workspace_size(
            CUSOLVER_EIG_MODE_VECTOR,
            rank,
            m,
            n,
            b,
            &mut ws_bytes as *mut _,
        )
    };
    assert_eq!(status, 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_bytes).expect("ws");

    let stride_a = (m as i64) * (n as i64);
    let stride_s = rank as i64;
    let stride_u = (m as i64) * (rank as i64);
    let stride_v = (n as i64) * (rank as i64);

    let status = unsafe {
        baracuda_kernels_svda_batched_f32_run(
            CUSOLVER_EIG_MODE_VECTOR,
            rank,
            m,
            n,
            m,
            m,
            n,
            stride_a,
            stride_s,
            stride_u,
            stride_v,
            dev_a.as_raw().0 as *const c_void,
            dev_s.as_raw().0 as *mut c_void,
            dev_u.as_raw().0 as *mut c_void,
            dev_v.as_raw().0 as *mut c_void,
            dev_info.as_raw().0 as *mut i32,
            h_r_nrm_f.as_mut_ptr(),
            b,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; bu];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    for (i, &v) in info_host.iter().enumerate() {
        assert_eq!(v, 0, "svda-batched slot {} info != 0", i);
    }

    let (mu, nu, ku) = (m as usize, n as usize, rank as usize);
    let s = host(&dev_s, bu * ku);
    let u = host(&dev_u, bu * mu * ku);
    let v = host(&dev_v, bu * nu * ku);
    for slot in 0..bu {
        let vt = transpose(&v[slot * nu * ku..(slot + 1) * nu * ku], nu, ku);
        let us = &u[slot * mu * ku..(slot + 1) * mu * ku];
        let product = usvt(us, &s[slot * ku..], &vt, mu, ku, nu);
        let want = &a_host[slot * mu * nu..(slot + 1) * mu * nu];
        assert_close("svda-batched U S V^T = A", &product, want);
    }
}

#[test]
fn eigh_f32_ffi() {
    let (ctx, stream) = setup();
    let n: i32 = 4;
    let a_host = spd_matrix_f32(n as usize, 0xEEEE);
    let mut dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    let mut dev_w: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, n as usize).expect("w");
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, 1).expect("info");

    let mut ws_bytes: usize = 0;
    let status = unsafe {
        baracuda_kernels_eigh_f32_workspace_size(CUBLAS_FILL_MODE_UPPER, n, &mut ws_bytes as *mut _)
    };
    assert_eq!(status, 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_bytes).expect("ws");

    let status = unsafe {
        baracuda_kernels_eigh_f32_run(
            CUBLAS_FILL_MODE_UPPER,
            n,
            n,
            dev_a.as_raw().0 as *mut c_void,
            dev_w.as_raw().0 as *mut c_void,
            dev_info.as_raw().0 as *mut i32,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; 1];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    assert_eq!(info_host[0], 0, "eigh info != 0");

    let nu = n as usize;
    let w = host(&dev_w, nu);
    assert!(w.windows(2).all(|p| p[0] <= p[1]), "{w:?}");
    let v = host(&dev_a, nu * nu);
    let vtv = matmul(&transpose(&v, nu, nu), &v, nu, nu, nu);
    assert_close("eigh V^T V = I", &vtv, &identity(nu));
    let vw: Vec<f32> = (0..nu * nu).map(|x| v[x] * w[x / nu]).collect();
    assert_close("eigh A V = V w", &matmul(&a_host, &v, nu, nu, nu), &vw);
}

#[test]
fn eigh_c32_ffi() {
    // Hermitian eigh on a complex-Hermitian input (built from a real
    // SPD matrix lifted into the real component; imag = 0 keeps the
    // matrix Hermitian trivially). Caller-side complex storage is
    // `[re_0, im_0, re_1, im_1, ...]` matching `cuComplex` layout.
    let (ctx, stream) = setup();
    let n: i32 = 4;
    let nu = n as usize;
    let real = spd_matrix_f32(nu, 0xFADE);
    let mut a_host = vec![0f32; nu * nu * 2];
    for i in 0..nu * nu {
        a_host[2 * i] = real[i];
        // imag stays 0 — Hermitian with zero imag is just symmetric real.
    }
    let mut dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    let mut dev_w: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, nu).expect("w");
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, 1).expect("info");

    let mut ws_bytes: usize = 0;
    let status = unsafe {
        baracuda_kernels_eigh_c32_workspace_size(CUBLAS_FILL_MODE_UPPER, n, &mut ws_bytes as *mut _)
    };
    assert_eq!(status, 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_bytes).expect("ws");

    let status = unsafe {
        baracuda_kernels_eigh_c32_run(
            CUBLAS_FILL_MODE_UPPER,
            n,
            n,
            dev_a.as_raw().0 as *mut c_void,
            dev_w.as_raw().0 as *mut c_void,
            dev_info.as_raw().0 as *mut i32,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; 1];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    assert_eq!(info_host[0], 0, "eigh-c32 info != 0");

    let w = host(&dev_w, nu);
    assert!(w.windows(2).all(|p| p[0] <= p[1]), "{w:?}");
    let z = host(&dev_a, nu * nu * 2);
    let re: Vec<f32> = z.iter().step_by(2).copied().collect();
    let im: Vec<f32> = z.iter().skip(1).step_by(2).copied().collect();
    for (part, v) in [("re", &re), ("im", &im)] {
        let vw: Vec<f32> = (0..nu * nu).map(|x| v[x] * w[x / nu]).collect();
        assert_close(part, &matmul(&real, v, nu, nu, nu), &vw);
    }
    for j in 0..nu {
        let norm: f32 = (j * nu..(j + 1) * nu)
            .map(|x| re[x] * re[x] + im[x] * im[x])
            .sum();
        assert_close("eigh-c32 unit eigenvector", &[norm], &[1.0]);
    }
}

#[test]
fn eig_f32_ffi() {
    let (ctx, stream) = setup();
    let n: i64 = 4;
    let nu = n as usize;
    let a_host = nonsingular_f32(nu, 0xBABE);
    let mut dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    // W has shape [2 * N] for real input (LAPACK packed wr/wi convention).
    let mut dev_w: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, 2 * nu).expect("w");
    let mut dev_vr: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, nu * nu).expect("vr");
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, 1).expect("info");

    let mut ws_dev: usize = 0;
    let mut ws_host: usize = 0;
    let status = unsafe {
        baracuda_kernels_eig_workspace_size(
            CUDA_R_32F,
            0, // NOVECTOR for VL
            CUSOLVER_EIG_MODE_VECTOR,
            n,
            &mut ws_dev as *mut _,
            &mut ws_host as *mut _,
        )
    };
    assert_eq!(status, 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_dev.max(1)).expect("ws_dev");
    let mut host_ws_buf: Vec<u8> = vec![0u8; ws_host.max(1)];

    let status = unsafe {
        baracuda_kernels_eig_run(
            CUDA_R_32F,
            0,
            CUSOLVER_EIG_MODE_VECTOR,
            n,
            n,
            0,
            n,
            dev_a.as_raw().0 as *mut c_void,
            dev_w.as_raw().0 as *mut c_void,
            core::ptr::null_mut(),
            dev_vr.as_raw().0 as *mut c_void,
            dev_info.as_raw().0 as *mut i32,
            dev_ws.as_raw().0 as *mut c_void,
            ws_dev,
            host_ws_buf.as_mut_ptr() as *mut c_void,
            ws_host,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; 1];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    assert_eq!(info_host[0], 0, "eig info != 0");

    // `w` holds the `n` real parts, then the `n` imaginary parts. A complex pair's vectors are
    // columns `j` and `j + 1` of `vr`: `x = vr_j + i vr_{j+1}`.
    let w = host(&dev_w, 2 * nu);
    let (wr, wi) = w.split_at(nu);
    let vr = host(&dev_vr, nu * nu);
    let av = matmul(&a_host, &vr, nu, nu, nu);
    let mut want = vec![0f32; nu * nu];
    let mut j = 0;
    while j < nu {
        let col = j * nu..(j + 1) * nu;
        assert!(
            vr[col.clone()].iter().any(|v| v.abs() > 0.1),
            "zero eigenvector {j}"
        );
        if wi[j] == 0.0 {
            for x in col {
                want[x] = wr[j] * vr[x];
            }
            j += 1;
        } else {
            for x in col {
                want[x] = wr[j] * vr[x] - wi[j] * vr[x + nu];
                want[x + nu] = wi[j] * vr[x] + wr[j] * vr[x + nu];
            }
            j += 2;
        }
    }
    assert_close("eig A v = lambda v", &av, &want);
}

#[test]
fn lstsq_f32_ffi() {
    let (ctx, stream) = setup();
    let (m, n, nrhs) = (6i32, 4i32, 2i32);
    let a_host = tall_matrix_f32(m as usize, n as usize, 0x55);
    let b_host: Vec<f32> = (0..(m * nrhs) as usize)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let mut dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    let mut dev_b = DeviceBuffer::from_slice(&ctx, &b_host).expect("up b");
    let mut dev_x: DeviceBuffer<f32> = DeviceBuffer::zeros(&ctx, (n * nrhs) as usize).expect("x");
    // `niters` is a HOST scalar — cuSOLVER's `_gels` writes it from
    // the host-side iterative-refinement loop, not from a kernel.
    // Passing a device pointer here triggers STATUS_ACCESS_VIOLATION.
    let mut niters_host: i32 = 0;
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, 1).expect("info");

    let mut ws_bytes: usize = 0;
    let status =
        unsafe { baracuda_kernels_lstsq_f32_workspace_size(m, n, nrhs, &mut ws_bytes as *mut _) };
    assert_eq!(status, 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_bytes.max(1)).expect("ws");

    let status = unsafe {
        baracuda_kernels_lstsq_f32_run(
            m,
            n,
            nrhs,
            m,
            m,
            n,
            dev_a.as_raw().0 as *mut c_void,
            dev_b.as_raw().0 as *mut c_void,
            dev_x.as_raw().0 as *mut c_void,
            &mut niters_host as *mut i32,
            dev_info.as_raw().0 as *mut i32,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; 1];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    assert_eq!(info_host[0], 0, "lstsq info != 0");

    // The least-squares solution leaves a residual orthogonal to the columns of `A`.
    let (mu, nu, ru) = (m as usize, n as usize, nrhs as usize);
    let ax = matmul(&a_host, &host(&dev_x, nu * ru), mu, nu, ru);
    let at = transpose(&a_host, mu, nu);
    let atax = matmul(&at, &ax, nu, mu, ru);
    assert_close(
        "lstsq A^T A x = A^T b",
        &atax,
        &matmul(&at, &b_host, nu, mu, ru),
    );
}

#[test]
fn solve_f32_ffi() {
    let (ctx, stream) = setup();
    let (n, nrhs) = (4i32, 2i32);
    let a_host = nonsingular_f32(n as usize, 0x33);
    let b_host: Vec<f32> = (0..(n * nrhs) as usize)
        .map(|i| 0.5 + i as f32 * 0.1)
        .collect();
    let mut dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    let mut dev_b = DeviceBuffer::from_slice(&ctx, &b_host).expect("up b");
    let mut dev_pivot: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, n as usize).expect("pivot");
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, 1).expect("info");

    let mut ws_bytes: usize = 0;
    let status =
        unsafe { baracuda_kernels_solve_f32_workspace_size(n, n, &mut ws_bytes as *mut _) };
    assert_eq!(status, 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_bytes).expect("ws");

    let status = unsafe {
        baracuda_kernels_solve_f32_run(
            n,
            nrhs,
            n,
            n,
            dev_a.as_raw().0 as *mut c_void,
            dev_pivot.as_raw().0 as *mut i32,
            dev_b.as_raw().0 as *mut c_void,
            dev_info.as_raw().0 as *mut i32,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; 1];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    assert_eq!(info_host[0], 0, "solve info != 0");

    let (nu, ru) = (n as usize, nrhs as usize);
    let x = host(&dev_b, nu * ru);
    assert_close("solve A x = b", &matmul(&a_host, &x, nu, nu, ru), &b_host);
}

#[test]
fn inverse_f32_ffi() {
    let (ctx, stream) = setup();
    let n: i32 = 4;
    let nu = n as usize;
    let a_host = nonsingular_f32(nu, 0x77);
    let mut dev_a = DeviceBuffer::from_slice(&ctx, &a_host).expect("up a");
    // Stage identity in inv (column-major == row-major for I).
    let mut id_host = vec![0f32; nu * nu];
    for i in 0..nu {
        id_host[i * nu + i] = 1.0;
    }
    let mut dev_inv = DeviceBuffer::from_slice(&ctx, &id_host).expect("stage I");
    let mut dev_pivot: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, nu).expect("pivot");
    let mut dev_info: DeviceBuffer<i32> = DeviceBuffer::zeros(&ctx, 1).expect("info");

    let mut ws_bytes: usize = 0;
    let status =
        unsafe { baracuda_kernels_inverse_f32_workspace_size(n, n, &mut ws_bytes as *mut _) };
    assert_eq!(status, 0);
    let mut dev_ws: DeviceBuffer<u8> = DeviceBuffer::zeros(&ctx, ws_bytes).expect("ws");

    let status = unsafe {
        baracuda_kernels_inverse_f32_run(
            n,
            n,
            n,
            dev_a.as_raw().0 as *mut c_void,
            dev_pivot.as_raw().0 as *mut i32,
            dev_inv.as_raw().0 as *mut c_void,
            dev_info.as_raw().0 as *mut i32,
            dev_ws.as_raw().0 as *mut c_void,
            ws_bytes,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    stream.synchronize().expect("sync");

    let mut info_host = vec![0i32; 1];
    dev_info.copy_to_host(&mut info_host).expect("dl info");
    assert_eq!(info_host[0], 0, "inverse info != 0");

    let inv = host(&dev_inv, nu * nu);
    assert_close(
        "inverse A A^-1 = I",
        &matmul(&a_host, &inv, nu, nu, nu),
        &identity(nu),
    );
}
