// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP S19: a `cudart` device test refuses to use the GPU outside `gpu-run`.
//!
//! These tests never call `baracuda_driver::init`, so the guard sits in the Runtime
//! loader (`baracuda-cuda-sys/gpu-run-guard`, on with `device-tests`). Each control
//! runs a child test process; the positive one only when this process holds the
//! lock, because from an ungated parent it would be the ungated use being refused.
#![cfg(feature = "device-tests")]

use baracuda_driver::require_optional;
use std::process::Command;

/// Runs only in the child process; elsewhere it does nothing.
#[test]
fn guard_child_probe() {
    if std::env::var_os("BARACUDA_GUARD_CHILD").is_none() {
        return;
    }
    let r = baracuda_runtime::init::runtime_version();
    println!("RUNTIME-RETURNED ok={}", r.is_ok());
}

fn child(marker: bool) -> (bool, String) {
    let exe = std::env::current_exe().expect("this test binary");
    let mut c = Command::new(exe);
    c.args([
        "guard_child_probe",
        "--exact",
        "--nocapture",
        "--test-threads=1",
    ])
    .env("BARACUDA_GUARD_CHILD", "1")
    .env_remove("BARACUDA_ALLOW_UNGATED_GPU");
    if marker {
        c.env("GPU_RUN_HELD", "1");
    } else {
        c.env_remove("GPU_RUN_HELD");
    }
    let o = c.output().expect("the child test process runs");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    (o.status.success(), text)
}

/// Whether `libcudart` can be loaded, asked of the loader itself rather than of the
/// runtime, so that this parent never reaches the guard.
fn cudart_present() -> Option<()> {
    baracuda_core::Library::open(
        "cuda-runtime",
        baracuda_core::platform::runtime_library_candidates(),
    )
    .ok()
    .map(|_| ())
}

#[test]
fn a_runtime_test_outside_gpu_run_is_refused_by_name() {
    require_optional!(
        cudart_present(),
        "the CUDA runtime library (without it the guard is not reached)"
    );
    let (ok, text) = child(false);
    assert!(!ok, "the child must be refused without the marker:\n{text}");
    assert!(
        text.contains("refusing to use the GPU outside gpu-run"),
        "the refusal must name gpu-run:\n{text}"
    );
    assert!(
        !text.contains("RUNTIME-RETURNED"),
        "no runtime call may return:\n{text}"
    );
}

#[test]
fn a_runtime_test_under_gpu_run_gets_through() {
    require_optional!(cudart_present(), "the CUDA runtime library");
    require_optional!(
        (std::env::var("GPU_RUN_HELD").as_deref() == Ok("1")).then_some(()),
        "this process under gpu-run (GPU_RUN_HELD=1)"
    );
    let (ok, text) = child(true);
    assert!(ok, "the child must pass with the marker:\n{text}");
    assert!(
        text.contains("RUNTIME-RETURNED"),
        "the call must return:\n{text}"
    );
}
