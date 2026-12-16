// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP S4: the tensor-map copies. `CopyTensor` (the tile load) with the `mbarrier` transaction count (`MbarArrive` with `tx`)
//! it completes against, `CopyTensorStore` (store and reduce) with the bulk groups it completes in, `PrefetchTensor`, and the
//! four-row `GatherTensor` and `ScatterTensor`; and the device-side map changes and their fences.
//!
//! RUNTIME UNVERIFIED on hardware (no sm_90 device on the lane's box): what is checked is the emitted text, and that NVRTC and
//! `ptxas -arch=sm_90a` (`sm_100a` for gather and scatter) accept the source.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, L2Eviction, Param, Place, Stmt, TensorMapField,
    check_kernel,
};
use unpopped_vocab::ElementKind;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), ElementKind::U32)
}
fn alloc(a: u32) -> Place {
    Place::Alloc {
        alloc: a,
        index: u(0),
    }
}
fn buffer(b: u32) -> Place {
    Place::Logical {
        buffer: b,
        coords: vec![u(0)],
    }
}

/// Buffers: 0 the tensor, 1 its map (16 `U64`). Allocations: 0 the tile, 1 the barrier. Thread 0 arrives with the byte count,
/// loads the tile and waits.
fn kernel(dims: usize, l2: Option<L2Eviction>) -> KernelFn {
    KernelFn::new(
        "tm",
        ElementKind::F32,
        vec![
            Param::buffer("t", ElementKind::F32, BufferRole::Read, Some(1)),
            Param::buffer("map", ElementKind::U64, BufferRole::Read, Some(1)),
        ],
        vec![],
        Block(vec![Stmt::If {
            cond: ScalarExpr::Binary(
                BinaryOp::CmpEq,
                Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
                Box::new(u(0)),
            ),
            then: Block(vec![
                Stmt::MbarInit {
                    bar: alloc(1),
                    count: u(1),
                },
                Stmt::MbarArrive {
                    bar: alloc(1),
                    tx: Some(u(256)),
                },
                Stmt::CopyTensor {
                    dst: alloc(0),
                    src: 0,
                    map: buffer(1),
                    coords: (0..dims).map(|d| u(d as i64)).collect(),
                    bar: alloc(1),
                    im2col_offsets: vec![],
                    l2,
                },
                Stmt::MbarWait {
                    bar: alloc(1),
                    parity: u(0),
                },
            ]),
            els: Block(vec![]),
        }]),
    )
    .with_allocs(vec![
        AllocDecl::new(
            "tile",
            MemorySpace::Shared,
            ElementKind::F32,
            Extent::Static(64),
        ),
        AllocDecl::new(
            "bar",
            MemorySpace::Shared,
            ElementKind::U64,
            Extent::Static(1),
        ),
    ])
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]))
}

#[test]
fn a_tile_load_lowers_for_every_rank_and_aligns_its_destination() {
    for dims in 1..=5usize {
        let k = kernel(dims, None);
        check_kernel(&k).expect("well-formed");
        let g = Cuda.lower_kernel(&k).expect("lowers");
        let src = &g.source;
        let coords = (0..dims)
            .map(|d| format!("%{}", d + 2))
            .collect::<Vec<_>>()
            .join(", ");
        for want in [
            format!(
                "cp.async.bulk.tensor.{dims}d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {{{coords}}}], [%{}];",
                dims + 2
            ),
            "mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;".to_string(),
            "__shared__ __align__(128) float sh0[64];".to_string(),
            "#error \"tensor-map copies and expect_tx need sm_90 or newer\"".to_string(),
        ] {
            assert!(src.contains(&want), "{dims}d: missing `{want}`:\n{src}");
        }
    }
}

#[test]
fn a_cache_policy_is_refused_by_name() {
    match Cuda.lower_kernel(&kernel(2, Some(L2Eviction::Last))) {
        Err(LowerError::UnsupportedKernel { detail }) => {
            assert!(detail.contains("CopyTensor"), "{detail}");
        }
        other => panic!("must be refused: {:?}", other.map(|g| g.source)),
    }
}

/// Thread 0 prefetches the tile into L2.
fn prefetch(dims: usize, l2: Option<L2Eviction>) -> KernelFn {
    let mut k = store(dims, ElementKind::F32, None).with_allocs(vec![]);
    k.body = Block(vec![Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
            Box::new(u(0)),
        ),
        then: Block(vec![Stmt::PrefetchTensor {
            src: 0,
            map: buffer(1),
            coords: (0..dims).map(|d| u(d as i64)).collect(),
            l2,
        }]),
        els: Block(vec![]),
    }]);
    k
}

#[test]
fn a_tile_prefetch_lowers_for_every_rank_and_waits_on_nothing() {
    for dims in 1..=5usize {
        let k = prefetch(dims, None);
        check_kernel(&k).expect("well-formed");
        let src = Cuda.lower_kernel(&k).expect("lowers").source;
        let coords = (0..dims)
            .map(|d| format!("%{}", d + 1))
            .collect::<Vec<_>>()
            .join(", ");
        for want in [
            format!("cp.async.bulk.prefetch.tensor.{dims}d.L2.global [%0, {{{coords}}}];"),
            "#error \"tensor-map copies and expect_tx need sm_90 or newer\"".to_string(),
        ] {
            assert!(src.contains(&want), "{dims}d: missing `{want}`:\n{src}");
        }
        assert!(!src.contains("wait_group"), "{dims}d:\n{src}");
    }
}

#[test]
fn a_prefetch_with_a_cache_policy_is_refused_by_name() {
    match Cuda.lower_kernel(&prefetch(2, Some(L2Eviction::Last))) {
        Err(LowerError::UnsupportedKernel { detail }) => {
            assert!(detail.contains("PrefetchTensor"), "{detail}");
        }
        other => panic!("must be refused: {:?}", other.map(|g| g.source)),
    }
}

/// Thread 0 gathers four rows into `Shared` and waits for them.
fn gather() -> KernelFn {
    let mut k = kernel(2, None);
    let body = [
        Stmt::MbarInit {
            bar: alloc(1),
            count: u(1),
        },
        Stmt::MbarArrive {
            bar: alloc(1),
            tx: Some(u(256)),
        },
        Stmt::GatherTensor {
            dst: alloc(0),
            src: 0,
            map: buffer(1),
            col: u(0),
            rows: [u(0), u(3), u(1), u(7)],
            bar: alloc(1),
        },
        Stmt::MbarWait {
            bar: alloc(1),
            parity: u(0),
        },
    ];
    k.body = on_thread0(body.to_vec());
    k
}

/// Thread 0 scatters four rows from `Shared` and waits for the bulk group.
fn scatter() -> KernelFn {
    let mut k = store(2, ElementKind::F32, None);
    k.body = on_thread0(vec![
        Stmt::ScatterTensor {
            dst: 0,
            map: buffer(1),
            col: u(0),
            rows: [u(0), u(3), u(1), u(7)],
            src: alloc(0),
        },
        Stmt::BulkCommit,
        Stmt::BulkWait {
            pending: 0,
            read: false,
        },
    ]);
    k
}

fn on_thread0(body: Vec<Stmt>) -> Block {
    Block(vec![Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
            Box::new(u(0)),
        ),
        then: Block(body),
        els: Block(vec![]),
    }])
}

#[test]
fn a_gather_and_a_scatter_of_four_rows_lower_with_their_targets() {
    for (k, wants) in [
        (
            gather(),
            [
                "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];",
                "#error \"tile::gather4 needs sm_100 or newer\"",
                "if ((_c0 | _c1 | _c2 | _c3 | _c4) < 0) __trap();",
            ],
        ),
        (
            scatter(),
            [
                "cp.async.bulk.tensor.2d.global.shared::cta.tile::scatter4.bulk_group [%0, {%1, %2, %3, %4, %5}], [%6];",
                "#error \"tile::scatter4 needs sm_100a\"",
                "if ((_c0 | _c1 | _c2 | _c3 | _c4) < 0) __trap();",
            ],
        ),
    ] {
        check_kernel(&k).expect("well-formed");
        let src = Cuda.lower_kernel(&k).expect("lowers").source;
        for want in wants {
            assert!(src.contains(want), "missing `{want}`:\n{src}");
        }
    }
}

/// Every field of a tensor map, once.
fn every_field() -> [TensorMapField; 11] {
    let v = || u(1);
    let long = || ScalarExpr::ConstInt(64, ElementKind::I64);
    [
        TensorMapField::Rank(v()),
        TensorMapField::BoxDim { ord: 0, value: v() },
        TensorMapField::GlobalDim { ord: 1, value: v() },
        TensorMapField::GlobalStride {
            ord: 0,
            value: long(),
        },
        TensorMapField::ElementStride { ord: 2, value: v() },
        TensorMapField::GlobalAddress {
            buffer: 0,
            offset: u(0),
        },
        TensorMapField::ElemType(9),
        TensorMapField::InterleaveLayout(0),
        TensorMapField::SwizzleMode(0),
        TensorMapField::SwizzleAtomicity(0),
        TensorMapField::FillMode(0),
    ]
}

/// Thread 0 changes one field of the map in `Shared` or in the global buffer, then releases and acquires it.
fn replace(field: TensorMapField, shared: bool) -> KernelFn {
    let mut k = store(2, ElementKind::F32, None).with_allocs(vec![AllocDecl::new(
        "map",
        MemorySpace::Shared,
        ElementKind::U64,
        Extent::Static(16),
    )]);
    k.params[1] = Param::buffer("map", ElementKind::U64, BufferRole::ReadWrite, Some(1));
    k.body = on_thread0(vec![
        Stmt::TensorMapReplace {
            map: if shared { alloc(0) } else { buffer(1) },
            field,
        },
        Stmt::TensorMapFence {
            scope: Scope::Device,
            acquire: None,
        },
        Stmt::TensorMapFence {
            scope: Scope::Device,
            acquire: Some(buffer(1)),
        },
    ]);
    k
}

/// The whole block copies a map from `Shared` to the global buffer and releases it.
fn copy_fence() -> KernelFn {
    let mut k = replace(TensorMapField::FillMode(0), true);
    k.body = Block(vec![Stmt::TensorMapCopyFence {
        dst: buffer(1),
        src: alloc(0),
        scope: Scope::Device,
    }]);
    k
}

#[test]
fn swizzle_atomicity_requires_sm_100() {
    let k = replace(TensorMapField::SwizzleAtomicity(0), false);
    let src = Cuda.lower_kernel(&k).expect("lowers").source;
    assert!(
        src.contains("swizzle_atomicity needs sm_100 or newer"),
        "{src}"
    );
}

#[test]
fn a_map_change_and_its_fences_lower() {
    for (field, shared) in every_field()
        .into_iter()
        .flat_map(|f| [(f.clone(), true), (f, false)])
    {
        let k = replace(field.clone(), shared);
        check_kernel(&k).unwrap_or_else(|e| panic!("{field:?}: {e:?}"));
        let src = Cuda.lower_kernel(&k).expect("lowers").source;
        let space = if shared { "shared::cta" } else { "global" };
        for want in [
            format!(".{space}.b1024.b"),
            "fence.proxy.tensormap::generic.release.gpu;".to_string(),
            "fence.proxy.tensormap::generic.acquire.gpu [%0], 128;".to_string(),
        ] {
            assert!(src.contains(&want), "{field:?}: missing `{want}`:\n{src}");
        }
    }
    let k = copy_fence();
    check_kernel(&k).expect("well-formed");
    let src = Cuda.lower_kernel(&k).expect("lowers").source;
    assert!(
        src.contains(
            "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%0], [%1], 128;"
        ),
        "{src}"
    );
}

/// Thread 0 stores the tile through the map, commits the bulk group and waits for it.
fn store(dims: usize, elem: ElementKind, reduce: Option<AtomicOp>) -> KernelFn {
    KernelFn::new(
        "tm",
        elem,
        vec![
            Param::buffer("t", elem, BufferRole::ReadWrite, Some(1)),
            Param::buffer("map", ElementKind::U64, BufferRole::Read, Some(1)),
        ],
        vec![],
        Block(vec![Stmt::If {
            cond: ScalarExpr::Binary(
                BinaryOp::CmpEq,
                Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
                Box::new(u(0)),
            ),
            then: Block(vec![
                Stmt::CopyTensorStore {
                    dst: 0,
                    map: buffer(1),
                    coords: (0..dims).map(|d| u(d as i64)).collect(),
                    src: alloc(0),
                    reduce,
                    im2col: false,
                    l2: None,
                },
                Stmt::BulkCommit,
                Stmt::BulkWait {
                    pending: 0,
                    read: false,
                },
            ]),
            els: Block(vec![]),
        }]),
    )
    .with_allocs(vec![AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        elem,
        Extent::Static(64),
    )])
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]))
}

/// Every reduction this emitter spells, with an element type it spells it for.
const REDUCTIONS: [(Option<AtomicOp>, ElementKind, &str); 9] = [
    (None, ElementKind::F32, "cp.async.bulk.tensor"),
    (Some(AtomicOp::Add), ElementKind::F32, ".add"),
    (Some(AtomicOp::Min), ElementKind::I32, ".min"),
    (Some(AtomicOp::Max), ElementKind::U32, ".max"),
    (Some(AtomicOp::And), ElementKind::U32, ".and"),
    (Some(AtomicOp::Or), ElementKind::U32, ".or"),
    (Some(AtomicOp::Xor), ElementKind::I32, ".xor"),
    (Some(AtomicOp::Inc), ElementKind::U32, ".inc"),
    (Some(AtomicOp::Dec), ElementKind::U32, ".dec"),
];

#[test]
fn a_tile_store_and_each_reduction_lower_and_complete_in_a_bulk_group() {
    for dims in 1..=5usize {
        for (op, elem, tag) in REDUCTIONS {
            let k = store(dims, elem, op);
            check_kernel(&k).expect("well-formed");
            let src = Cuda.lower_kernel(&k).expect("lowers").source;
            let coords = (0..dims)
                .map(|d| format!("%{}", d + 1))
                .collect::<Vec<_>>()
                .join(", ");
            let head = match op {
                None => format!("cp.async.bulk.tensor.{dims}d.global.shared::cta.bulk_group"),
                Some(_) => format!(
                    "cp.reduce.async.bulk.tensor.{dims}d.global.shared::cta{tag}.bulk_group"
                ),
            };
            for want in [
                format!("{head} [%0, {{{coords}}}], [%{}];", dims + 1),
                "cp.async.bulk.commit_group;".to_string(),
                "cp.async.bulk.wait_group %0;".to_string(),
                "__shared__ __align__(128) ".to_string(),
            ] {
                assert!(
                    src.contains(&want),
                    "{dims}d {op:?}: missing `{want}`:\n{src}"
                );
            }
        }
    }
}

#[test]
fn a_float_min_or_max_reduction_is_refused_by_name() {
    for op in [AtomicOp::Min, AtomicOp::Max] {
        match Cuda.lower_kernel(&store(2, ElementKind::F32, Some(op))) {
            Err(LowerError::UnsupportedKernel { detail }) => {
                assert!(detail.contains("CopyTensorStore"), "{detail}");
            }
            other => panic!("must be refused: {:?}", other.map(|g| g.source)),
        }
    }
}

#[cfg(all(feature = "nvrtc", feature = "device-tests"))]
mod nvrtc {
    use super::*;
    use baracuda_cuda_emit::NvrtcCompiler;
    use baracuda_driver::require_optional;
    use unpopped::jit::Compiler;
    use unpopped_vocab::TargetId;

    fn ptxas() -> Option<std::path::PathBuf> {
        let exe = if cfg!(windows) { "ptxas.exe" } else { "ptxas" };
        let mut cands: Vec<std::path::PathBuf> = Vec::new();
        if let Some(p) = std::env::var_os("CUDA_PATH") {
            cands.push(std::path::PathBuf::from(p).join("bin").join(exe));
        }
        if let Some(path) = std::env::var_os("PATH") {
            cands.extend(std::env::split_paths(&path).map(|d| d.join(exe)));
        }
        cands.into_iter().find(|c| c.is_file())
    }

    /// The kernels are accepted by NVRTC and `ptxas -arch=sm_90a`. Nothing runs.
    #[test]
    fn gather_and_scatter_are_accepted_by_nvrtc_and_ptxas_for_sm_100a() {
        let exe = require_optional!(ptxas(), "ptxas from the CUDA toolkit (CUDA_PATH or PATH)");
        let c = NvrtcCompiler::new(TargetId::parse("cuda:sm100a").expect("token"))
            .expect("nvrtc target sm_100a");
        for (tag, k) in [("gather", gather()), ("scatter", scatter())] {
            assemble(&c, &exe, "sm_100a", tag, &k);
        }
    }

    #[test]
    fn map_changes_and_fences_are_accepted_by_nvrtc_and_ptxas_for_sm_90a() {
        let exe = require_optional!(ptxas(), "ptxas from the CUDA toolkit (CUDA_PATH or PATH)");
        let c = NvrtcCompiler::new(TargetId::parse("cuda:sm90a").expect("token"))
            .expect("nvrtc target sm_90a");
        for (i, field) in every_field().into_iter().enumerate() {
            // `swizzle_atomicity` is an sm_100 field.
            if matches!(field, TensorMapField::SwizzleAtomicity(_)) {
                continue;
            }
            for shared in [true, false] {
                let tag = format!("replace{i}-{shared}");
                assemble(&c, &exe, "sm_90a", &tag, &replace(field.clone(), shared));
            }
        }
        assemble(&c, &exe, "sm_90a", "copyfence", &copy_fence());
    }

    #[test]
    fn the_swizzle_atomicity_change_is_accepted_by_nvrtc_and_ptxas_for_sm_100a() {
        let exe = require_optional!(ptxas(), "ptxas from the CUDA toolkit (CUDA_PATH or PATH)");
        let c = NvrtcCompiler::new(TargetId::parse("cuda:sm100a").expect("token"))
            .expect("nvrtc target sm_100a");
        for shared in [true, false] {
            let k = replace(TensorMapField::SwizzleAtomicity(0), shared);
            assemble(&c, &exe, "sm_100a", &format!("atomicity-{shared}"), &k);
        }
    }

    fn assemble(c: &NvrtcCompiler, exe: &std::path::Path, arch: &str, tag: &str, k: &KernelFn) {
        let g = Cuda.lower_kernel(k).expect("lowers");
        let ptx = c
            .compile(&g.source, &g.name, 10_000)
            .unwrap_or_else(|e| panic!("{tag}: nvrtc: {e:?}\n{}", g.source));
        let dir = std::env::temp_dir().join(format!("baracuda-tm-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let (src, out) = (dir.join("k.ptx"), dir.join("k.cubin"));
        std::fs::write(&src, &ptx).expect("write ptx");
        let r = std::process::Command::new(exe)
            .arg(format!("-arch={arch}"))
            .arg("-o")
            .arg(&out)
            .arg(&src)
            .output()
            .expect("ptxas runs");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            r.status.success(),
            "{tag}: ptxas: {}{}",
            String::from_utf8_lossy(&r.stdout),
            String::from_utf8_lossy(&r.stderr)
        );
    }

    #[test]
    fn the_tile_copies_are_accepted_by_nvrtc_and_ptxas_for_sm_90a() {
        let exe = require_optional!(ptxas(), "ptxas from the CUDA toolkit (CUDA_PATH or PATH)");
        let c = NvrtcCompiler::new(TargetId::parse("cuda:sm90a").expect("token"))
            .expect("nvrtc target sm_90a");
        let loads = (1..=5).map(|d| (format!("load{d}"), kernel(d, None)));
        let stores = (1..=5).flat_map(|d| {
            REDUCTIONS
                .iter()
                .enumerate()
                .map(move |(i, &(op, elem, _))| (format!("store{d}-{i}"), store(d, elem, op)))
        });
        let prefetches = (1..=5).map(|d| (format!("prefetch{d}"), prefetch(d, None)));
        for (tag, k) in loads.chain(stores).chain(prefetches) {
            assemble(&c, &exe, "sm_90a", &tag, &k);
        }
    }
}
