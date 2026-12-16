// SPDX-License-Identifier: MIT OR Apache-2.0
//! INT8 calibration through `BuilderConfig::set_int8_calibrator`: the build asks the calibrator for batches, writes a
//! scale table, and a later build given that table asks for no batches. The calibrated engine runs and stays near the
//! float reference.
//!
//! ```text
//! cargo gpu-test -p baracuda-tensorrt-builder --features shim,device-tests
//! ```

#![cfg(all(feature = "shim", feature = "device-tests"))]

use std::sync::{Arc, Mutex};

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, require_optional};
use baracuda_tensorrt::{DataType, Dims, Logger, Runtime, Severity};
use baracuda_tensorrt_builder::{
    Activation, Builder, CalibrationAlgorithm, DeviceAddress, Int8Calibrator, MatrixOp, MemoryPool,
    NetworkFlags,
};

const ROWS: usize = 8;
const INNER: usize = 16;
const COLS: usize = 16;
const BATCHES: usize = 4;

/// What the calibrator saw, shared with the test.
#[derive(Default)]
struct Seen {
    batches_given: usize,
    batch_size_calls: usize,
    names: Vec<String>,
    table_written: Vec<u8>,
    cache_reads: usize,
}

struct Calib {
    seen: Arc<Mutex<Seen>>,
    /// One (a, b) pair of device buffers per batch.
    data: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    cache: Option<Vec<u8>>,
}

impl Int8Calibrator for Calib {
    fn batch_size(&self) -> i32 {
        self.seen.lock().unwrap().batch_size_calls += 1;
        ROWS as i32
    }

    fn next_batch(&mut self, names: &[&str]) -> Option<Vec<DeviceAddress>> {
        let mut seen = self.seen.lock().unwrap();
        let i = seen.batches_given;
        if i >= self.data.len() {
            return None;
        }
        seen.batches_given += 1;
        seen.names = names.iter().map(|n| n.to_string()).collect();
        let (a, b) = &self.data[i];
        Some(
            names
                .iter()
                .map(|n| match *n {
                    "a" => a.as_raw().0,
                    "b" => b.as_raw().0,
                    other => panic!("unexpected input {other}"),
                })
                .collect(),
        )
    }

    fn read_cache(&mut self) -> Option<Vec<u8>> {
        self.seen.lock().unwrap().cache_reads += 1;
        self.cache.clone()
    }

    fn write_cache(&mut self, table: &[u8]) {
        self.seen.lock().unwrap().table_written = table.to_vec();
    }
}

/// A deterministic spread of values in `[-1, 1]`.
fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 101 + 11) % 200) as f32 - 100.0) / 100.0)
        .collect()
}

fn cpu_reference(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; ROWS * COLS];
    for i in 0..ROWS {
        for j in 0..COLS {
            let s: f32 = (0..INNER).map(|k| a[i * INNER + k] * b[k * COLS + j]).sum();
            out[i * COLS + j] = s.max(0.0);
        }
    }
    out
}

/// Build the matmul + ReLU network with `calibrator`, returning the plan bytes.
fn build_plan(logger: &Arc<Logger>, calibrator: Calib, algorithm: CalibrationAlgorithm) -> Vec<u8> {
    let builder = Builder::new(Arc::clone(logger)).expect("builder");
    let network = builder.create_network(NetworkFlags::NONE).expect("network");
    let ta = network
        .add_input(
            "a",
            DataType::Float,
            &Dims::new(&[ROWS as i64, INNER as i64]),
        )
        .expect("input a");
    let tb = network
        .add_input(
            "b",
            DataType::Float,
            &Dims::new(&[INNER as i64, COLS as i64]),
        )
        .expect("input b");
    let mm = network
        .add_matrix_multiply(&ta, MatrixOp::None, &tb, MatrixOp::None)
        .expect("matmul")
        .output(0)
        .expect("matmul output");
    let out = network
        .add_activation(&mm, Activation::Relu, None, None)
        .expect("relu")
        .output(0)
        .expect("relu output");
    out.set_name("out").expect("name");
    network.mark_output(&out).expect("mark output");

    let config = builder.create_config().expect("config");
    config.set_memory_pool_limit(MemoryPool::Workspace, 64 << 20);
    config
        .set_int8_calibrator(Box::new(calibrator), algorithm)
        .expect("install calibrator");
    assert!(config.flag(baracuda_tensorrt_builder::BuilderFlag::Int8));
    let plan = builder.build_serialized(&network, &config).expect("build");
    plan.as_slice().expect("plan bytes").to_vec()
}

fn calibration_data(ctx: &Context) -> Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)> {
    (0..BATCHES)
        .map(|i| {
            (
                DeviceBuffer::from_slice(ctx, &values(ROWS * INNER, i)).expect("upload a"),
                DeviceBuffer::from_slice(ctx, &values(INNER * COLS, i + 7)).expect("upload b"),
            )
        })
        .collect()
}

#[test]
fn calibration_gives_batches_writes_a_table_and_a_cached_table_skips_them() {
    let logger = require_optional!(
        Logger::stderr(Severity::Warning).ok().map(Arc::new),
        "C-ABI shim (Logger::new)"
    );
    baracuda_driver::init().expect("cuInit");
    let device = Device::get(0).expect("device");
    let ctx = Context::new(&device).expect("context");

    // First build: no cache, so TensorRT pulls every batch and writes a table.
    let seen = Arc::new(Mutex::new(Seen::default()));
    let plan = build_plan(
        &logger,
        Calib {
            seen: Arc::clone(&seen),
            data: calibration_data(&ctx),
            cache: None,
        },
        CalibrationAlgorithm::Entropy,
    );
    let first = seen.lock().unwrap();
    assert!(!plan.is_empty());
    assert!(
        first.batches_given >= 1,
        "the build never asked for a batch"
    );
    assert_eq!(first.names, ["a", "b"], "the inputs, in network order");
    assert!(
        !first.table_written.is_empty(),
        "no scale table was written"
    );
    assert!(first.cache_reads >= 1, "the cache was never consulted");
    let table = first.table_written.clone();
    drop(first);

    // Second build, handed the table: calibration is skipped.
    let seen2 = Arc::new(Mutex::new(Seen::default()));
    let plan2 = build_plan(
        &logger,
        Calib {
            seen: Arc::clone(&seen2),
            data: calibration_data(&ctx),
            cache: Some(table),
        },
        CalibrationAlgorithm::Entropy,
    );
    assert!(!plan2.is_empty());
    assert_eq!(
        seen2.lock().unwrap().batches_given,
        0,
        "a cached table should skip calibration"
    );

    // The min-max algorithm also calibrates.
    let seen3 = Arc::new(Mutex::new(Seen::default()));
    let plan3 = build_plan(
        &logger,
        Calib {
            seen: Arc::clone(&seen3),
            data: calibration_data(&ctx),
            cache: None,
        },
        CalibrationAlgorithm::MinMax,
    );
    assert!(!plan3.is_empty());
    assert!(!seen3.lock().unwrap().table_written.is_empty());

    // The calibrated engine runs and stays near the float reference.
    let a = values(ROWS * INNER, 90);
    let b = values(INNER * COLS, 91);
    let stream = Stream::new(&ctx).expect("stream");
    let runtime = Runtime::with_logger(Arc::clone(&logger)).expect("runtime");
    let engine = runtime.deserialize_engine(&plan).expect("deserialize");
    let exec = engine.create_execution_context().expect("exec context");
    let da = DeviceBuffer::from_slice(&ctx, &a).expect("upload");
    let db = DeviceBuffer::from_slice(&ctx, &b).expect("upload");
    let dout = DeviceBuffer::<f32>::zeros(&ctx, ROWS * COLS).expect("out");
    unsafe {
        exec.set_tensor_address("a", da.as_raw().0 as usize as *mut _)
            .expect("bind a");
        exec.set_tensor_address("b", db.as_raw().0 as usize as *mut _)
            .expect("bind b");
        exec.set_tensor_address("out", dout.as_raw().0 as usize as *mut _)
            .expect("bind out");
        exec.enqueue_v3(&stream).expect("enqueue");
    }
    stream.synchronize().expect("sync");
    let mut got = vec![0f32; ROWS * COLS];
    dout.copy_to_host(&mut got).expect("download");
    let want = cpu_reference(&a, &b);
    let peak = want.iter().cloned().fold(0f32, f32::max);
    assert!(peak > 0.5, "the reference should have real signal");
    let worst = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    assert!(
        worst <= 0.1 * peak,
        "INT8 result strays {worst} from the float reference (peak {peak})"
    );
}
