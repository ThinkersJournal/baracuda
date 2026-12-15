// SPDX-License-Identifier: MIT OR Apache-2.0
//! Builds small networks with the builder API, deserializes the plan with the
//! runtime crate, runs it on the GPU, and compares with a CPU reference.
//!
//! Gated behind `device-tests` and needing the shim:
//!
//! ```text
//! cargo gpu-test -p baracuda-tensorrt-builder --features shim,device-tests
//! ```

#![cfg(all(feature = "shim", feature = "device-tests"))]

use std::sync::Arc;

use baracuda_driver::{Context, Device, DeviceBuffer, Stream, require_optional};
use baracuda_tensorrt::{
    CustomPlugin, DataType, DimSource, Dims, Logger, PluginTensor, Runtime, Severity,
    register_plugin,
};
use baracuda_tensorrt_builder::{
    Activation, BoxFormat, Builder, BuilderConfig, BuilderFlag, ElementWiseOp, InterpolationMode,
    MatrixOp, MemoryPool, Network, NetworkFlags, PoolingType, ReduceOp, SampleMode, ScatterMode,
    TopKOp, UnaryOp,
};

fn logger() -> Option<Arc<Logger>> {
    Logger::stderr(Severity::Warning).ok().map(Arc::new)
}

/// Build with `define`, run on the device with `inputs`, and return output `out`.
fn build_and_run(
    logger: Arc<Logger>,
    define: impl for<'n> Fn(&'n Network<'_>) -> baracuda_tensorrt::Result<()>,
    inputs: &[(&str, &[f32])],
    out: &str,
    out_len: usize,
) -> Vec<f32> {
    let builder = Builder::new(Arc::clone(&logger)).expect("builder");
    let network = builder
        .create_network(NetworkFlags::STRONGLY_TYPED)
        .expect("network");
    define(&network).expect("define network");
    let config = builder.create_config().expect("config");
    config.set_memory_pool_limit(MemoryPool::Workspace, 64 << 20);
    config.set_aliased_plugin_io(true);
    let plan = builder.build_serialized(&network, &config).expect("build");

    baracuda_driver::init().expect("cuInit");
    let device = Device::get(0).expect("device");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");

    let runtime = Runtime::with_logger(logger).expect("runtime");
    let engine = runtime
        .deserialize_engine(plan.as_slice().expect("plan bytes"))
        .expect("deserialize");
    let exec = engine.create_execution_context().expect("exec context");

    let mut bufs = Vec::new();
    for (name, data) in inputs {
        let buf = DeviceBuffer::from_slice(&ctx, data).expect("upload");
        unsafe { exec.set_tensor_address(name, buf.as_raw().0 as usize as *mut _) }
            .expect("bind in");
        bufs.push(buf);
    }
    let out_buf = DeviceBuffer::<f32>::zeros(&ctx, out_len).expect("out buffer");
    unsafe { exec.set_tensor_address(out, out_buf.as_raw().0 as usize as *mut _) }
        .expect("bind out");
    unsafe { exec.enqueue_v3(&stream) }.expect("enqueue");
    stream.synchronize().expect("sync");
    let mut host = vec![0f32; out_len];
    out_buf.copy_to_host(&mut host).expect("download");
    host
}

fn assert_close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "element {i}: got {g}, want {w} (tol {tol})"
        );
    }
}

#[test]
fn element_wise_sum_matches_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let a: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..8).map(|i| 10.0 * i as f32 + 0.5).collect();
    let got = build_and_run(
        logger,
        |net| {
            let d = Dims::new(&[8]);
            let ta = net.add_input("a", DataType::Float, &d)?;
            let tb = net.add_input("b", DataType::Float, &d)?;
            let out = net
                .add_element_wise(&ta, &tb, ElementWiseOp::Sum)?
                .output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("a", &a), ("b", &b)],
        "out",
        8,
    );
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    assert_close(&got, &want, 0.0);
}

#[test]
fn matmul_then_relu_matches_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    // A is 2x3, B is 3x2; some products are negative so ReLU matters.
    let a = [1.0f32, -2.0, 3.0, -4.0, 5.0, -6.0];
    let b = [1.0f32, 0.5, -1.0, 2.0, 0.0, -3.0];
    let got = build_and_run(
        logger,
        |net| {
            let ta = net.add_input("a", DataType::Float, &Dims::new(&[2, 3]))?;
            let tb = net.add_input("b", DataType::Float, &Dims::new(&[3, 2]))?;
            let mm = net
                .add_matrix_multiply(&ta, MatrixOp::None, &tb, MatrixOp::None)?
                .output(0)?;
            let out = net
                .add_activation(&mm, Activation::Relu, None, None)?
                .output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("a", &a), ("b", &b)],
        "out",
        4,
    );
    let mut want = [0f32; 4];
    for i in 0..2 {
        for j in 0..2 {
            let s: f32 = (0..3).map(|k| a[i * 3 + k] * b[k * 2 + j]).sum();
            want[i * 2 + j] = s.max(0.0);
        }
    }
    assert!(want.contains(&0.0) && want.iter().any(|v| *v > 0.0));
    assert_close(&got, &want, 1e-4);
}

#[test]
fn constant_scale_and_unary_match_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x = [0.25f32, 1.0, 4.0, 9.0];
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[4]))?;
            let two = net
                .add_constant_f32(&Dims::new(&[4]), &[2.0, 2.0, 2.0, 2.0])?
                .output(0)?;
            let scaled = net
                .add_element_wise(&tx, &two, ElementWiseOp::Prod)?
                .output(0)?;
            let out = net.add_unary(&scaled, UnaryOp::Sqrt)?.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        4,
    );
    let want: Vec<f32> = x.iter().map(|v| (2.0 * v).sqrt()).collect();
    assert_close(&got, &want, 1e-5);
}

#[test]
fn softmax_rows_sum_to_one_and_match_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x = [1.0f32, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 2.0];
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[2, 4]))?;
            let out = net.add_softmax(&tx, 1 << 1)?.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        8,
    );
    let mut want = [0f32; 8];
    for r in 0..2 {
        let row = &x[r * 4..r * 4 + 4];
        let denom: f32 = row.iter().map(|v| v.exp()).sum();
        for (c, v) in row.iter().enumerate() {
            want[r * 4 + c] = v.exp() / denom;
        }
    }
    assert_close(&got, &want, 1e-5);
}

#[test]
fn shuffle_transpose_and_reduce_match_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x: Vec<f32> = (0..6).map(|i| i as f32).collect(); // 2x3
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[2, 3]))?;
            let shuf = net.add_shuffle(&tx)?;
            shuf.set_first_transpose(&[1, 0])?;
            let t = shuf.output(0)?; // 3x2
            let out = net
                .add_reduce(&t, ReduceOp::Sum, 1 << 1, false)?
                .output(0)?; // sum over axis 1 -> [3]
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        3,
    );
    // Transposed (3x2) rows are the columns of x; summing each gives column sums.
    let want = [0.0 + 3.0, 1.0 + 4.0, 2.0 + 5.0];
    assert_close(&got, &want, 1e-5);
}

#[test]
fn setters_reject_a_layer_of_another_kind() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let builder = require_optional!(Builder::new(logger).ok(), "libnvinfer (Builder::new)");
    let net = builder.create_network(Default::default()).unwrap();
    let x = net
        .add_input("x", DataType::Float, &Dims::new(&[1, 1, 3, 3]))
        .unwrap();
    let shuffle = net.add_shuffle(&x).unwrap();
    let resize = net.add_resize(&x).unwrap();
    let d = Dims::new(&[1, 1]);
    assert!(shuffle.set_concat_axis(0).is_err());
    assert!(shuffle.set_conv_stride(&d).is_err());
    assert!(shuffle.set_conv_padding(&d).is_err());
    assert!(shuffle.set_conv_dilation(&d).is_err());
    assert!(shuffle.set_conv_num_groups(1).is_err());
    assert!(shuffle.set_deconv_stride(&d).is_err());
    assert!(shuffle.set_deconv_padding(&d).is_err());
    assert!(shuffle.set_deconv_dilation(&d).is_err());
    assert!(shuffle.set_deconv_num_groups(1).is_err());
    assert!(shuffle.set_resize_output_dims(&d).is_err());
    assert!(shuffle.set_resize_mode(InterpolationMode::Nearest).is_err());
    assert!(shuffle.set_pool_stride(&d).is_err());
    assert!(shuffle.set_pool_padding(&d).is_err());
    assert!(resize.set_reshape_dims(&d).is_err());
    assert!(resize.set_first_transpose(&[1, 0]).is_err());
    assert!(resize.set_second_transpose(&[1, 0]).is_err());
    assert!(shuffle.set_first_transpose(&[0, 1, 3, 2]).is_ok());
}

#[test]
fn objects_from_another_network_or_builder_are_rejected() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let a = require_optional!(
        Builder::new(Arc::clone(&logger)).ok(),
        "libnvinfer (Builder::new)"
    );
    let b = Builder::new(logger).expect("second builder");
    let (net_a, net_b) = (
        a.create_network(Default::default()).unwrap(),
        b.create_network(Default::default()).unwrap(),
    );
    let dims = Dims::new(&[2]);
    let x = net_a.add_input("x", DataType::Float, &dims).unwrap();
    let y = net_b.add_input("y", DataType::Float, &dims).unwrap();
    assert!(net_a.add_element_wise(&x, &y, ElementWiseOp::Sum).is_err());
    assert!(net_a.add_concatenation(&[&x, &y]).is_err());
    assert!(net_a.mark_output(&y).is_err());
    let out_b = net_b.add_identity(&y).unwrap().output(0).unwrap();
    assert!(net_a.add_identity(&out_b).is_err());
    let config_a = a.create_config().unwrap();
    let config_b = b.create_config().unwrap();
    assert!(a.build_serialized(&net_b, &config_a).is_err());
    assert!(a.build_serialized(&net_a, &config_b).is_err());
    let profile_b = b.create_optimization_profile().unwrap();
    assert!(config_a.add_optimization_profile(&profile_b).is_err());
}

#[test]
fn concatenation_joins_along_the_chosen_axis() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let a = [1.0f32, 2.0];
    let b = [3.0f32, 4.0, 5.0];
    let got = build_and_run(
        logger,
        |net| {
            let ta = net.add_input("a", DataType::Float, &Dims::new(&[2]))?;
            let tb = net.add_input("b", DataType::Float, &Dims::new(&[3]))?;
            let cat = net.add_concatenation(&[&ta, &tb])?;
            cat.set_concat_axis(0)?;
            let out = cat.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("a", &a), ("b", &b)],
        "out",
        5,
    );
    assert_close(&got, &[1.0, 2.0, 3.0, 4.0, 5.0], 0.0);
}

#[test]
fn config_round_trips_and_network_is_inspectable() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let builder = Builder::new(logger).expect("builder");
    let config: BuilderConfig<'_> = builder.create_config().expect("config");
    config.set_memory_pool_limit(MemoryPool::Workspace, 32 << 20);
    assert_eq!(config.memory_pool_limit(MemoryPool::Workspace), 32 << 20);
    config.set_optimization_level(2);
    assert_eq!(config.optimization_level(), 2);
    assert!(!config.flag(BuilderFlag::Debug));
    config.set_flag(BuilderFlag::Debug, true);
    assert!(config.flag(BuilderFlag::Debug));

    let net = builder
        .create_network(NetworkFlags::STRONGLY_TYPED)
        .expect("network");
    let t = net
        .add_input("x", DataType::Float, &Dims::new(&[2, 5]))
        .expect("input");
    assert_eq!(t.name(), "x");
    assert_eq!(t.dimensions().as_slice(), &[2, 5]);
    assert_eq!(t.data_type(), Some(DataType::Float));
    assert_eq!(
        (net.num_inputs(), net.num_outputs(), net.num_layers()),
        (1, 0, 0)
    );
}

#[test]
fn a_network_without_outputs_fails_to_build() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let builder = Builder::new(logger).expect("builder");
    let config = builder.create_config().expect("config");
    // Control: the same builder and config build a network that has an output.
    let ok = builder
        .create_network(NetworkFlags::STRONGLY_TYPED)
        .expect("network");
    let x = ok
        .add_input("x", DataType::Float, &Dims::new(&[4]))
        .expect("input");
    let y = ok
        .add_identity(&x)
        .expect("identity")
        .output(0)
        .expect("out");
    y.set_name("y").expect("name");
    ok.mark_output(&y).expect("mark");
    assert!(
        builder.build_serialized(&ok, &config).is_ok(),
        "control build"
    );

    let bad = builder
        .create_network(NetworkFlags::STRONGLY_TYPED)
        .expect("network");
    bad.add_input("x", DataType::Float, &Dims::new(&[4]))
        .expect("input");
    assert!(
        builder.build_serialized(&bad, &config).is_err(),
        "a network with no outputs must not build"
    );
}

#[test]
fn convolution_with_bias_matches_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x: Vec<f32> = (0..9).map(|i| i as f32).collect(); // [1,1,3,3]
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[1, 1, 3, 3]))?;
            let conv = net.add_convolution(
                &tx,
                1,
                &Dims::new(&[2, 2]),
                &[1.0, 2.0, 3.0, 4.0],
                Some(&[0.5]),
            )?;
            let out = conv.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        4,
    );
    assert_close(&got, &[27.5, 37.5, 57.5, 67.5], 1e-4);
}

#[test]
fn convolution_padding_gives_box_sums() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x: Vec<f32> = (0..9).map(|i| i as f32).collect();
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[1, 1, 3, 3]))?;
            let conv = net.add_convolution(&tx, 1, &Dims::new(&[3, 3]), &[1.0; 9], None)?;
            conv.set_conv_padding(&Dims::new(&[1, 1]))?;
            let out = conv.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        9,
    );
    let want = [8.0, 15.0, 12.0, 21.0, 36.0, 27.0, 20.0, 33.0, 24.0];
    assert_close(&got, &want, 1e-4);
}

#[test]
fn pooling_max_and_average_match_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x: Vec<f32> = (0..9).map(|i| i as f32).collect();
    let max = build_and_run(
        Arc::clone(&logger),
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[1, 1, 3, 3]))?;
            let out = net
                .add_pooling(&tx, PoolingType::Max, &Dims::new(&[2, 2]))?
                .output(0)?; // [1,1,2,2]
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        4,
    );
    assert_close(&max, &[4.0, 5.0, 7.0, 8.0], 1e-5);
    let avg = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[1, 1, 3, 3]))?;
            let pool = net.add_pooling(&tx, PoolingType::Average, &Dims::new(&[2, 2]))?;
            pool.set_pool_stride(&Dims::new(&[1, 1]))?;
            let out = pool.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        4,
    );
    assert_close(&avg, &[2.0, 3.0, 5.0, 6.0], 1e-5);
}

#[test]
fn deconvolution_stride_two_replicates_blocks() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x = [1.0f32, 2.0, 3.0, 4.0]; // [1,1,2,2]
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[1, 1, 2, 2]))?;
            let de = net.add_deconvolution(&tx, 1, &Dims::new(&[2, 2]), &[1.0; 4], None)?;
            de.set_deconv_stride(&Dims::new(&[2, 2]))?;
            let out = de.output(0)?; // [1,1,4,4]
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        16,
    );
    let want = [
        1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0,
    ];
    assert_close(&got, &want, 1e-5);
}

#[test]
fn deconvolution_with_bias_matches_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[1, 1, 2, 2]))?;
            let de = net.add_deconvolution(
                &tx,
                1,
                &Dims::new(&[2, 2]),
                &[1.0, 2.0, 3.0, 4.0],
                Some(&[0.5]),
            )?;
            let out = de.output(0)?; // [1,1,3,3]
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        9,
    );
    let want = [1.5, 4.5, 4.5, 6.5, 20.5, 16.5, 9.5, 24.5, 16.5];
    assert_close(&got, &want, 1e-4);
}

/// Runs a `[4,4]` slice with the given `start`/`size`/`stride` and returns its 4 outputs.
fn slice_4x4(
    logger: Arc<Logger>,
    x: &[f32],
    start: [i64; 2],
    size: [i64; 2],
    stride: [i64; 2],
) -> Vec<f32> {
    build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[4, 4]))?;
            let s = net.add_slice(
                &tx,
                &Dims::new(&start),
                &Dims::new(&size),
                &Dims::new(&stride),
            )?;
            let out = s.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", x)],
        "out",
        4,
    )
}

#[test]
fn slice_window_and_stride_match_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x: Vec<f32> = (0..16).map(|i| i as f32).collect(); // [4,4]
    let window = slice_4x4(Arc::clone(&logger), &x, [1, 1], [2, 2], [1, 1]);
    assert_close(&window, &[5.0, 6.0, 9.0, 10.0], 1e-6);
    let strided = slice_4x4(logger, &x, [0, 0], [2, 2], [2, 2]);
    assert_close(&strided, &[0.0, 2.0, 8.0, 10.0], 1e-6);
}

/// Gathers `idx` along `axis` of a `[4,3]` input holding `0..12`; returns the `out_len` outputs.
fn gather_4x3(logger: Arc<Logger>, idx: &[i32], axis: i32, out_len: usize) -> Vec<f32> {
    let x: Vec<f32> = (0..12).map(|i| i as f32).collect();
    build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[4, 3]))?;
            let ti = net.add_constant_i32(&Dims::new(&[idx.len() as i64]), idx)?;
            let g = net.add_gather(&tx, &ti.output(0)?, axis)?;
            let out = g.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        out_len,
    )
}

#[test]
fn gather_rows_and_columns_match_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let rows = gather_4x3(Arc::clone(&logger), &[3, 1], 0, 6);
    assert_close(&rows, &[9.0, 10.0, 11.0, 3.0, 4.0, 5.0], 1e-6);
    let cols = gather_4x3(logger, &[2, 0], 1, 8);
    assert_close(&cols, &[2.0, 0.0, 5.0, 3.0, 8.0, 6.0, 11.0, 9.0], 1e-6);
}

/// Top 2 of each row of a `[2,4]` input; returns output 0 (values) or output 1
/// (positions, cast to `Float`).
fn top_2_of_rows(logger: Arc<Logger>, op: TopKOp, output: i32) -> Vec<f32> {
    let x = [3.0f32, 9.0, 1.0, 7.0, 8.0, 2.0, 6.0, 4.0];
    build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[2, 4]))?;
            let top = net.add_top_k(&tx, op, 2, 1 << 1)?;
            let mut out = top.output(output)?;
            if output == 1 {
                out = net.add_cast(&out, DataType::Float)?.output(0)?;
            }
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        4,
    )
}

#[test]
fn top_k_values_and_positions_match_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let run = |op, output| top_2_of_rows(Arc::clone(&logger), op, output);
    assert_close(&run(TopKOp::Max, 0), &[9.0, 7.0, 8.0, 6.0], 1e-6);
    assert_close(&run(TopKOp::Max, 1), &[1.0, 3.0, 0.0, 2.0], 1e-6);
    assert_close(&run(TopKOp::Min, 0), &[1.0, 3.0, 2.0, 4.0], 1e-6);
    assert_close(&run(TopKOp::Min, 1), &[2.0, 0.0, 1.0, 3.0], 1e-6);
}

#[test]
fn cumulative_sum_matches_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let run = |exclusive, reverse| {
        build_and_run(
            Arc::clone(&logger),
            |net| {
                let tx = net.add_input("x", DataType::Float, &Dims::new(&[2, 3]))?;
                let out = net
                    .add_cumulative_sum(&tx, -1, exclusive, reverse)?
                    .output(0)?;
                out.set_name("out")?;
                net.mark_output(&out)
            },
            &[("x", &x)],
            "out",
            6,
        )
    };
    assert_close(&run(false, false), &[1.0, 3.0, 6.0, 4.0, 9.0, 15.0], 1e-6);
    assert_close(&run(true, false), &[0.0, 1.0, 3.0, 0.0, 4.0, 9.0], 1e-6);
    assert_close(&run(false, true), &[6.0, 5.0, 3.0, 15.0, 11.0, 6.0], 1e-6);
}

#[test]
fn scatter_nd_writes_listed_positions() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let updates = [20.0f32, 50.0];
    let got = build_and_run(
        logger,
        |net| {
            let td = net.add_input("data", DataType::Float, &Dims::new(&[6]))?;
            let tu = net.add_input("updates", DataType::Float, &Dims::new(&[2]))?;
            let indices = net
                .add_constant_i32(&Dims::new(&[2, 1]), &[1, 4])?
                .output(0)?;
            let out = net
                .add_scatter(&td, &indices, &tu, ScatterMode::Nd)?
                .output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("data", &data), ("updates", &updates)],
        "out",
        6,
    );
    assert_close(&got, &[1.0, 20.0, 3.0, 4.0, 50.0, 6.0], 1e-6);
}

#[test]
fn normalization_over_last_axis_matches_cpu() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x = [1.0f32, 2.0, 3.0, 4.0, 10.0, 10.0, 14.0, 14.0];
    let epsilon = 1e-5f32;
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[2, 4]))?;
            let one = Dims::new(&[1, 1]);
            let scale = net.add_constant_f32(&one, &[2.0])?.output(0)?;
            let bias = net.add_constant_f32(&one, &[0.5])?.output(0)?;
            let out = net
                .add_normalization(&tx, &scale, &bias, 1 << 1, epsilon)?
                .output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        8,
    );
    let want: Vec<f32> = x
        .chunks(4)
        .flat_map(|row| {
            let mean = row.iter().sum::<f32>() / 4.0;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 4.0;
            row.iter()
                .map(move |v| (v - mean) / (var + epsilon).sqrt() * 2.0 + 0.5)
        })
        .collect();
    assert_close(&got, &want, 1e-4);
}

#[test]
fn one_hot_places_on_and_off_values() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let values = [-1.0f32, 5.0];
    let got = build_and_run(
        logger,
        |net| {
            let tv = net.add_input("values", DataType::Float, &Dims::new(&[2]))?;
            let indices = net.add_constant_i32(&Dims::new(&[2]), &[2, 0])?.output(0)?;
            let out = net.add_one_hot(&indices, &tv, 3, 1)?.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("values", &values)],
        "out",
        6,
    );
    assert_close(&got, &[-1.0, -1.0, 5.0, 5.0, -1.0, -1.0], 1e-6);
}

#[test]
fn reverse_sequence_reverses_each_prefix() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[2, 4]))?;
            let lengths = net.add_constant_i32(&Dims::new(&[2]), &[3, 2])?.output(0)?;
            let out = net.add_reverse_sequence(&tx, &lengths, 0, 1)?.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        8,
    );
    assert_close(&got, &[3.0, 2.0, 1.0, 4.0, 6.0, 5.0, 7.0, 8.0], 1e-6);
}

#[test]
fn grid_sample_reads_corners_and_fills_outside() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let x = [1.0f32, 2.0, 3.0, 4.0];
    // (x, y): bottom-right corner, top-right corner, the center, outside.
    let grid = [1.0f32, 1.0, 1.0, -1.0, 0.0, 0.0, 3.0, 3.0];
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[1, 1, 2, 2]))?;
            let tg = net.add_input("grid", DataType::Float, &Dims::new(&[1, 1, 4, 2]))?;
            let out = net
                .add_grid_sample(&tx, &tg, InterpolationMode::Linear, true, SampleMode::Fill)?
                .output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x), ("grid", &grid)],
        "out",
        4,
    );
    assert_close(&got, &[4.0, 2.0, 2.5, 0.0], 1e-4);
}

/// Build a network whose output `out` has a data-dependent size, run it with
/// `capacity` `i32`s of room, and return the reported dims and the values.
fn run_bounded(
    logger: Arc<Logger>,
    define: impl for<'n> Fn(&'n Network<'_>) -> baracuda_tensorrt::Result<()>,
    inputs: &[(&str, &[f32])],
    capacity: usize,
) -> baracuda_tensorrt::Result<(Vec<i32>, Vec<i32>)> {
    let builder = Builder::new(Arc::clone(&logger))?;
    let network = builder.create_network(NetworkFlags::STRONGLY_TYPED)?;
    define(&network)?;
    let config = builder.create_config()?;
    config.set_memory_pool_limit(MemoryPool::Workspace, 64 << 20);
    let plan = builder.build_serialized(&network, &config)?;

    baracuda_driver::init().expect("cuInit");
    let device = Device::get(0).expect("device");
    let ctx = Context::new(&device).expect("context");
    let stream = Stream::new(&ctx).expect("stream");
    let runtime = Runtime::with_logger(logger)?;
    let engine = runtime.deserialize_engine(plan.as_slice()?)?;
    let exec = engine.create_execution_context()?;

    let mut bufs = Vec::new();
    for (name, data) in inputs {
        let buf = DeviceBuffer::from_slice(&ctx, data).expect("upload");
        unsafe { exec.set_tensor_address(name, buf.as_raw().0 as usize as *mut _) }?;
        bufs.push(buf);
    }
    let out = DeviceBuffer::from_slice(&ctx, &vec![-1i32; capacity]).expect("out");
    let bytes = capacity * std::mem::size_of::<i32>();
    unsafe { exec.set_bounded_output("out", out.as_raw().0 as usize as *mut _, bytes) }?;
    assert!(exec.bounded_output_shape("out")?.is_none());
    let run = unsafe { exec.enqueue_v3(&stream) };
    stream.synchronize().expect("sync");
    run?;
    let dims = exec.bounded_output_shape("out")?.expect("a reported shape");
    let mut values = vec![0i32; capacity];
    out.copy_to_host(&mut values).expect("download");
    values.truncate(dims.as_slice().iter().product::<i64>() as usize);
    Ok((dims.as_slice().iter().map(|&d| d as i32).collect(), values))
}

fn non_zero_positions(
    logger: Arc<Logger>,
    capacity: usize,
) -> baracuda_tensorrt::Result<(Vec<i32>, Vec<i32>)> {
    let x = [0.0f32, 1.0, 0.0, 2.0, 0.0, 3.0];
    run_bounded(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[2, 3]))?;
            let out = net.add_non_zero(&tx)?.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        capacity,
    )
}

#[test]
fn non_zero_reports_its_positions_and_shape() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let got = non_zero_positions(logger, 128);
    let (dims, values) = got.expect("run");
    assert_eq!(dims, [2, 3]);
    assert_eq!(values, [0, 1, 1, 1, 0, 2]);
}

#[test]
fn a_bounded_output_that_is_too_small_fails_the_enqueue() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let got = non_zero_positions(logger, 4);
    assert!(got.is_err(), "{got:?}");
}

#[test]
fn nms_drops_the_overlapping_box() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    #[rustfmt::skip]
    let boxes = [
        0.0f32, 0.0, 1.0, 1.0,
        0.0, 0.0, 1.0, 0.9,
        2.0, 2.0, 3.0, 3.0,
    ];
    let scores = [0.9f32, 0.8, 0.7];
    let (dims, values) = run_bounded(
        logger,
        |net| {
            let tb = net.add_input("boxes", DataType::Float, &Dims::new(&[1, 3, 4]))?;
            let ts = net.add_input("scores", DataType::Float, &Dims::new(&[1, 3, 1]))?;
            let out = net
                .add_nms(&tb, &ts, 3, 0.5, 0.0, BoxFormat::CornerPairs)?
                .output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("boxes", &boxes), ("scores", &scores)],
        128,
    )
    .expect("run");
    assert_eq!(dims, [2, 3]);
    assert_eq!(values, [0, 0, 0, 0, 0, 2]);
}

/// Output 0 copies the input; output 1 has the input's sizes swapped and is
/// filled with the `f32` carried in the plugin's state.
struct CopyAndFill(f32);

impl CustomPlugin for CopyAndFill {
    fn output_count(&self) -> usize {
        2
    }

    fn output_shape(&self, output: usize, input_ranks: &[usize]) -> Option<Vec<DimSource>> {
        let axis = |axis| DimSource::Input { input: 0, axis };
        (input_ranks == [2]).then(|| match output {
            0 => vec![axis(0), axis(1)],
            _ => vec![axis(1), DimSource::Const(2)],
        })
    }

    fn state(&self) -> Vec<u8> {
        self.0.to_le_bytes().to_vec()
    }

    fn enqueue(
        &self,
        inputs: &[PluginTensor],
        outputs: &[PluginTensor],
        stream: *mut std::ffi::c_void,
    ) -> bool {
        let driver = baracuda_cuda_sys::driver().expect("driver");
        let copy = driver.cu_memcpy_dtod_async().expect("cuMemcpyDtoDAsync");
        let fill = driver.cu_memset_d32_async().expect("cuMemsetD32Async");
        let len = |t: &PluginTensor| t.dims.as_slice().iter().product::<i64>() as usize;
        let ptr = |t: &PluginTensor| baracuda_cuda_sys::CUdeviceptr(t.data as usize as u64);
        let stream = stream.cast();
        // SAFETY: the pointers hold the stated number of `f32`s, on this stream's context.
        unsafe {
            copy(
                ptr(&outputs[0]),
                ptr(&inputs[0]),
                len(&inputs[0]) * 4,
                stream,
            )
            .is_success()
                && fill(ptr(&outputs[1]), self.0.to_bits(), len(&outputs[1]), stream).is_success()
        }
    }
}

#[test]
fn a_rust_plugin_runs_from_a_serialized_engine() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let factory = |state: &[u8]| -> Option<Box<dyn CustomPlugin>> {
        let value = f32::from_le_bytes(state.try_into().ok()?);
        Some(Box::new(CopyAndFill(value)))
    };
    register_plugin("BaracudaCopyAndFill", "1", factory).expect("register");
    assert!(register_plugin("BaracudaCopyAndFill", "1", factory).is_err());

    let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let run = |output: usize| {
        build_and_run(
            Arc::clone(&logger),
            |net| {
                let tx = net.add_input("x", DataType::Float, &Dims::new(&[2, 3]))?;
                let layer =
                    net.add_plugin("BaracudaCopyAndFill", "1", &[&tx], &7.5f32.to_le_bytes())?;
                let out = layer.output(output as i32)?;
                out.set_name("out")?;
                net.mark_output(&out)
            },
            &[("x", &x)],
            "out",
            6,
        )
    };
    assert_close(&run(0), &x, 0.0);
    assert_close(&run(1), &[7.5; 6], 0.0);
}

/// Copies the input to the output through the scratch memory it asked for, so the
/// result is right only if TensorRT gave it a buffer of the declared size.
struct ThroughWorkspace;

impl CustomPlugin for ThroughWorkspace {
    fn output_count(&self) -> usize {
        1
    }

    fn output_shape(&self, _output: usize, input_ranks: &[usize]) -> Option<Vec<DimSource>> {
        (input_ranks == [2]).then(|| {
            vec![
                DimSource::Input { input: 0, axis: 0 },
                DimSource::Input { input: 0, axis: 1 },
            ]
        })
    }

    fn workspace_bytes(&self, inputs: &[PluginTensor], _outputs: &[PluginTensor]) -> usize {
        inputs[0].dims.as_slice().iter().product::<i64>() as usize * 4
    }

    fn enqueue(&self, _: &[PluginTensor], _: &[PluginTensor], _: *mut std::ffi::c_void) -> bool {
        false
    }

    fn enqueue_with_workspace(
        &self,
        inputs: &[PluginTensor],
        outputs: &[PluginTensor],
        workspace: *mut std::ffi::c_void,
        stream: *mut std::ffi::c_void,
    ) -> bool {
        let driver = baracuda_cuda_sys::driver().expect("driver");
        let copy = driver.cu_memcpy_dtod_async().expect("cuMemcpyDtoDAsync");
        let bytes = inputs[0].dims.as_slice().iter().product::<i64>() as usize * 4;
        let ptr = |p: *mut std::ffi::c_void| baracuda_cuda_sys::CUdeviceptr(p as usize as u64);
        if workspace.is_null() {
            return false;
        }
        let stream = stream.cast();
        // SAFETY: the pointers hold `bytes` bytes, on this stream's context.
        unsafe {
            copy(ptr(workspace), ptr(inputs[0].data), bytes, stream).is_success()
                && copy(ptr(outputs[0].data), ptr(workspace), bytes, stream).is_success()
        }
    }
}

#[test]
fn a_rust_plugin_gets_the_workspace_it_asked_for() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    register_plugin("BaracudaThroughWorkspace", "1", |_| {
        Some(Box::new(ThroughWorkspace))
    })
    .expect("register");
    let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[2, 3]))?;
            let layer = net.add_plugin("BaracudaThroughWorkspace", "1", &[&tx], &[])?;
            let out = layer.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        6,
    );
    assert_close(&got, &x, 0.0);
}

/// Reinterprets the bits of its input as the other of `Float` and `Int32`: state byte 0
/// is `Float` in, `Int32` out; 1 is the reverse.
struct Retype(bool);

impl Retype {
    fn types(&self) -> (DataType, DataType) {
        if self.0 {
            (DataType::Int32, DataType::Float)
        } else {
            (DataType::Float, DataType::Int32)
        }
    }
}

impl CustomPlugin for Retype {
    fn output_count(&self) -> usize {
        1
    }

    fn output_shape(&self, _output: usize, input_ranks: &[usize]) -> Option<Vec<DimSource>> {
        (input_ranks == [2]).then(|| {
            vec![
                DimSource::Input { input: 0, axis: 0 },
                DimSource::Input { input: 0, axis: 1 },
            ]
        })
    }

    fn state(&self) -> Vec<u8> {
        vec![u8::from(self.0)]
    }

    fn output_type(&self, _output: usize, input_types: &[DataType]) -> Option<DataType> {
        (input_types == [self.types().0]).then_some(self.types().1)
    }

    fn supports_types(&self, types: &[DataType]) -> bool {
        let (from, to) = self.types();
        types
            .iter()
            .enumerate()
            .all(|(i, &t)| t == if i == 0 { from } else { to })
    }

    fn enqueue(
        &self,
        inputs: &[PluginTensor],
        outputs: &[PluginTensor],
        stream: *mut std::ffi::c_void,
    ) -> bool {
        let (from, to) = self.types();
        if inputs[0].dtype != from || outputs[0].dtype != to {
            return false;
        }
        let driver = baracuda_cuda_sys::driver().expect("driver");
        let copy = driver.cu_memcpy_dtod_async().expect("cuMemcpyDtoDAsync");
        let bytes = inputs[0].dims.as_slice().iter().product::<i64>() as usize * 4;
        let ptr = |t: &PluginTensor| baracuda_cuda_sys::CUdeviceptr(t.data as usize as u64);
        // SAFETY: both tensors hold `bytes` bytes, on this stream's context.
        unsafe { copy(ptr(&outputs[0]), ptr(&inputs[0]), bytes, stream.cast()).is_success() }
    }
}

#[test]
fn a_rust_plugin_can_change_the_element_type_and_back() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    register_plugin("BaracudaRetype", "1", |state| {
        Some(Box::new(Retype(*state.first()? == 1)))
    })
    .expect("register");
    let x = [1.0f32, -2.5, 3.0, 4.0, 5.5, 6.0];
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[2, 3]))?;
            let as_int = net
                .add_plugin("BaracudaRetype", "1", &[&tx], &[0])?
                .output(0)?;
            let back = net
                .add_plugin("BaracudaRetype", "1", &[&as_int], &[1])?
                .output(0)?;
            back.set_name("out")?;
            net.mark_output(&back)
        },
        &[("x", &x)],
        "out",
        6,
    );
    assert_close(&got, &x, 0.0);
}

/// Copies a `[2, 3]` input into an output whose two sizes are the values of a shape input.
struct ShapedByInput;

impl CustomPlugin for ShapedByInput {
    fn output_count(&self) -> usize {
        1
    }

    fn output_shape(&self, _output: usize, _input_ranks: &[usize]) -> Option<Vec<DimSource>> {
        None
    }

    fn output_shape_with_shapes(
        &self,
        _output: usize,
        input_ranks: &[usize],
        shape_lens: &[usize],
    ) -> Option<Vec<DimSource>> {
        (input_ranks == [2] && shape_lens == [2]).then(|| {
            vec![
                DimSource::ShapeInput { input: 0, index: 0 },
                DimSource::ShapeInput { input: 0, index: 1 },
            ]
        })
    }

    fn enqueue(
        &self,
        inputs: &[PluginTensor],
        outputs: &[PluginTensor],
        stream: *mut std::ffi::c_void,
    ) -> bool {
        if outputs[0].dims.as_slice() != [3, 2] {
            return false;
        }
        let driver = baracuda_cuda_sys::driver().expect("driver");
        let copy = driver.cu_memcpy_dtod_async().expect("cuMemcpyDtoDAsync");
        let ptr = |t: &PluginTensor| baracuda_cuda_sys::CUdeviceptr(t.data as usize as u64);
        // SAFETY: both tensors hold six `f32`s, on this stream's context.
        unsafe { copy(ptr(&outputs[0]), ptr(&inputs[0]), 24, stream.cast()).is_success() }
    }
}

#[test]
fn a_rust_plugin_sizes_its_output_from_a_shape_input() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    register_plugin("BaracudaShapedByInput", "1", |_| {
        Some(Box::new(ShapedByInput))
    })
    .expect("register");
    let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[2, 3]))?;
            let shape = net.add_constant_i32(&Dims::new(&[2]), &[3, 2])?.output(0)?;
            let out = net
                .add_plugin_with_shape_inputs("BaracudaShapedByInput", "1", &[&tx], &[&shape], &[])?
                .output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        6,
    );
    assert_close(&got, &x, 0.0);
}

/// Overwrites its input in place with `7.5`: the output is the same memory as the input.
struct FillInPlace;

impl CustomPlugin for FillInPlace {
    fn output_count(&self) -> usize {
        1
    }

    fn output_shape(&self, _output: usize, input_ranks: &[usize]) -> Option<Vec<DimSource>> {
        (input_ranks == [2]).then(|| {
            vec![
                DimSource::Input { input: 0, axis: 0 },
                DimSource::Input { input: 0, axis: 1 },
            ]
        })
    }

    fn aliased_input(&self, output: usize) -> Option<usize> {
        (output == 0).then_some(0)
    }

    fn enqueue(
        &self,
        inputs: &[PluginTensor],
        outputs: &[PluginTensor],
        stream: *mut std::ffi::c_void,
    ) -> bool {
        if inputs[0].data != outputs[0].data {
            return false;
        }
        let driver = baracuda_cuda_sys::driver().expect("driver");
        let fill = driver.cu_memset_d32_async().expect("cuMemsetD32Async");
        let len = outputs[0].dims.as_slice().iter().product::<i64>() as usize;
        let ptr = baracuda_cuda_sys::CUdeviceptr(outputs[0].data as usize as u64);
        // SAFETY: the output holds `len` `f32`s, on this stream's context.
        unsafe { fill(ptr, 7.5f32.to_bits(), len, stream.cast()).is_success() }
    }
}

#[test]
fn a_rust_plugin_can_write_its_input_in_place() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    register_plugin("BaracudaFillInPlace", "1", |_| Some(Box::new(FillInPlace))).expect("register");
    let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let got = build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[2, 3]))?;
            // The plugin sits between two layers, so its input and output are
            // network-internal tensors TensorRT can place in one buffer.
            let doubled = net
                .add_element_wise(&tx, &tx, ElementWiseOp::Sum)?
                .output(0)?;
            let filled = net
                .add_plugin("BaracudaFillInPlace", "1", &[&doubled], &[])?
                .output(0)?;
            let out = net
                .add_element_wise(&filled, &tx, ElementWiseOp::Sum)?
                .output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        6,
    );
    let want: Vec<f32> = x.iter().map(|v| 7.5 + v).collect();
    assert_close(&got, &want, 0.0);
}

#[test]
fn select_on_greater_is_elementwise_max() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let a = [1.0f32, 5.0, 3.0, 8.0];
    let b = [4.0f32, 2.0, 3.5, 7.0];
    let got = build_and_run(
        logger,
        |net| {
            let d = Dims::new(&[4]);
            let ta = net.add_input("a", DataType::Float, &d)?;
            let tb = net.add_input("b", DataType::Float, &d)?;
            let gt = net
                .add_element_wise(&ta, &tb, ElementWiseOp::Greater)?
                .output(0)?;
            let out = net.add_select(&gt, &ta, &tb)?.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("a", &a), ("b", &b)],
        "out",
        4,
    );
    assert_close(&got, &[4.0, 5.0, 3.5, 8.0], 0.0);
}

/// Resizes a `[1,1,2,2]` input `0..4` to `[1,1,4,4]` with `mode`; returns the 16 outputs.
fn resize_2x2_to_4x4(logger: Arc<Logger>, mode: InterpolationMode) -> Vec<f32> {
    let x = [0.0f32, 1.0, 2.0, 3.0];
    build_and_run(
        logger,
        |net| {
            let tx = net.add_input("x", DataType::Float, &Dims::new(&[1, 1, 2, 2]))?;
            let r = net.add_resize(&tx)?;
            r.set_resize_output_dims(&Dims::new(&[1, 1, 4, 4]))?;
            r.set_resize_mode(mode)?;
            let out = r.output(0)?;
            out.set_name("out")?;
            net.mark_output(&out)
        },
        &[("x", &x)],
        "out",
        16,
    )
}

#[test]
fn resize_nearest_replicates_and_linear_interpolates() {
    let logger = require_optional!(logger(), "C-ABI shim (Logger::new)");
    let nearest = resize_2x2_to_4x4(Arc::clone(&logger), InterpolationMode::Nearest);
    let want = [
        0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 2.0, 2.0, 3.0, 3.0,
    ];
    assert_close(&nearest, &want, 1e-6);
    // The default coordinate transform is asymmetric: corner (0,0) stays 0, values stay in [0,3].
    let linear = resize_2x2_to_4x4(logger, InterpolationMode::Linear);
    assert!(linear[0].abs() < 1e-5, "corner {}", linear[0]);
    assert!(linear.iter().all(|v| (-1e-5..=3.0 + 1e-5).contains(v)));
    assert_ne!(linear, nearest.to_vec(), "linear must differ from nearest");
}
