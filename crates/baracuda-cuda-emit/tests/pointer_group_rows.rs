// SPDX-License-Identifier: MIT OR Apache-2.0
//! The statements and pointer forms of Unpopped 0.143: arrive-and-drop, the bulk wait on reads, the 1-D prefetch into L2, a pointer
//! array in `Shared` memory and a pointer into another block's `Shared` memory. Each is checked by the IR checker, then lowered, and the
//! emitted source is read; the declines named here are the ones that must stay declines.

use baracuda_cuda_emit::Cuda;
use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelFn, LocalDecl, Param, Place, PtrBase, PtrExpr, Stmt,
    check_kernel,
};
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn bar() -> Place {
    Place::Alloc {
        alloc: 0,
        index: u(0),
    }
}

fn kernel(name: &str, locals: Vec<LocalDecl>, body: Vec<Stmt>) -> KernelFn {
    KernelFn::new(
        name,
        U32,
        vec![Param::buffer("data", U32, BufferRole::ReadWrite, Some(1))],
        locals,
        Block(body),
    )
    .with_allocs(vec![AllocDecl::new(
        "bar",
        MemorySpace::Shared,
        ElementKind::I64,
        Extent::Static(1),
    )])
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]))
}

fn lowered(k: &KernelFn) -> String {
    check_kernel(k).expect("the IR checker accepts it");
    Cuda.lower_kernel(k).expect("lowers").source
}

/// Why lowering refuses `k`: the lowering's own decline by name, or the IR checker's refusal, which lowering reports first.
fn declined(k: &KernelFn) -> String {
    match Cuda.lower_kernel(k) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        Err(other) => other.to_string(),
        Ok(g) => panic!("expected a decline, it lowered:\n{}", g.source),
    }
}

fn init() -> Stmt {
    Stmt::MbarInit {
        bar: bar(),
        count: u(32),
    }
}

#[test]
fn arrive_and_drop_lowers_to_the_plain_spelling() {
    let src = lowered(&kernel(
        "drop_plain",
        vec![],
        vec![init(), Stmt::MbarArriveDrop { bar: bar() }],
    ));
    assert!(
        src.contains("mbarrier.arrive_drop.shared::cta.b64"),
        "{src}"
    );
}

#[test]
fn arrive_and_drop_is_declined_where_the_barrier_counts_a_copy() {
    // `MbarExpectTx` and `MbarCompleteTx` are themselves not lowered yet, so the kernel is declined before the drop is reached: only the
    // arrival that adds a transaction count gets this far.
    let counting = Stmt::MbarArrive {
        bar: bar(),
        tx: Some(u(16)),
    };
    let k = kernel(
        "drop_counting",
        vec![],
        vec![init(), counting, Stmt::MbarArriveDrop { bar: bar() }],
    );
    let why = declined(&k);
    assert!(why.contains("MbarArriveDrop"), "{why}");
}

#[test]
fn bulk_wait_on_reads_adds_the_read_qualifier_and_only_then() {
    let wait = |read| {
        lowered(&kernel(
            "bulk_wait",
            vec![],
            vec![Stmt::BulkCommit, Stmt::BulkWait { pending: 0, read }],
        ))
    };
    assert!(wait(true).contains("cp.async.bulk.wait_group.read %0"));
    let plain = wait(false);
    assert!(plain.contains("cp.async.bulk.wait_group %0"), "{plain}");
    assert!(!plain.contains("wait_group.read"));
}

#[test]
fn the_one_dimensional_prefetch_has_no_destination_map_or_coordinate() {
    let prefetch = |elems| {
        kernel(
            "prefetch",
            vec![],
            vec![Stmt::PrefetchBulk {
                src: Place::Logical {
                    buffer: 0,
                    coords: vec![u(0)],
                },
                elems,
            }],
        )
    };
    let src = lowered(&prefetch(4));
    assert!(
        src.contains("cp.async.bulk.prefetch.L2.global [%0], %1;"),
        "{src}"
    );
    assert!(!src.contains("prefetch.tensor"), "{src}");
    // 2 x 4 bytes is not a multiple of 16.
    declined(&prefetch(2));
}

fn shared_array_kernel(shared: bool) -> KernelFn {
    let k = kernel(
        "ptr_array",
        vec![
            LocalDecl::pointer_array(U32, MemorySpace::Global, 4),
            LocalDecl::pointer(U32, MemorySpace::Global),
            LocalDecl::pointer(U32, MemorySpace::Global),
        ],
        vec![
            Stmt::SetPtr {
                local: 1,
                value: PtrExpr::Base {
                    base: PtrBase::Buffer(0),
                    index: tid(),
                },
            },
            Stmt::StorePtr {
                array: 0,
                index: u(0),
                from: 1,
            },
            Stmt::Barrier {
                scope: Scope::Block,
                kind: BarrierKind::Full,
            },
            Stmt::SetPtr {
                local: 2,
                value: PtrExpr::Element {
                    array: 0,
                    index: u(0),
                },
            },
        ],
    );
    if shared {
        k.with_shared_pointer_array(0)
    } else {
        k
    }
}

#[test]
fn a_shared_pointer_array_is_declared_in_shared_memory_not_per_thread() {
    let line_of = |src: &str| {
        src.lines()
            .find(|l| l.contains("l0[4]"))
            .unwrap_or_else(|| panic!("no declaration of local 0 in\n{src}"))
            .to_string()
    };
    let shared = line_of(&lowered(&shared_array_kernel(true)));
    assert!(shared.trim_start().starts_with("__shared__ "), "{shared}");
    assert!(!shared.contains("= {}"), "{shared}");
    let private = line_of(&lowered(&shared_array_kernel(false)));
    assert!(!private.contains("__shared__"), "{private}");
    assert!(private.contains("= {}"), "{private}");
}

fn peer_kernel(from_space: MemorySpace, into: MemorySpace) -> KernelFn {
    let mut launch = LaunchShape::new([32, 1, 1], [2, 1, 1]);
    launch.cluster = Some([2, 1, 1]);
    KernelFn::new(
        "peer",
        U32,
        vec![Param::buffer("data", U32, BufferRole::ReadWrite, Some(1))],
        vec![
            LocalDecl::pointer(U32, from_space),
            LocalDecl::pointer(U32, into),
        ],
        Block(vec![
            Stmt::SetPtr {
                local: 0,
                value: PtrExpr::Base {
                    base: PtrBase::Alloc(0),
                    index: u(0),
                },
            },
            Stmt::SetPtr {
                local: 1,
                value: PtrExpr::Peer {
                    from: 0,
                    rank: u(1),
                },
            },
        ]),
    )
    .with_allocs(vec![AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        U32,
        Extent::Static(4),
    )])
    .with_launch(launch)
}

#[test]
fn a_cluster_peer_pointer_is_mapped_from_a_stated_shared_pointer_with_a_checked_rank() {
    let src = lowered(&peer_kernel(
        MemorySpace::Shared,
        MemorySpace::ClusterShared,
    ));
    assert!(src.contains("mapa.u64"), "{src}");
    assert!(src.contains("%cluster_nctarank"), "{src}");
    assert!(src.contains("__trap()"), "{src}");
}

#[test]
fn a_pointer_that_may_name_any_space_is_never_mapped() {
    // A `Generic` source, and a destination that is not the cluster space, are both declined by lowering (the checker refuses them
    // too, so the checker is not asked here).
    for (from, into) in [
        (MemorySpace::Generic, MemorySpace::ClusterShared),
        (MemorySpace::Shared, MemorySpace::Shared),
        (MemorySpace::Shared, MemorySpace::Generic),
    ] {
        let k = peer_kernel(from, into);
        let why = declined(&k);
        assert!(!why.is_empty(), "{from:?} -> {into:?}");
    }
}

/// NVRTC accepts the emitted spellings for the architecture they need (sm_90): no device is touched, nothing runs.
#[cfg(feature = "nvrtc")]
#[test]
fn the_emitted_spellings_compile_for_sm90() {
    use baracuda_cuda_emit::NvrtcCompiler;
    use unpopped::jit::Compiler as _;
    use unpopped_vocab::ArchSku;
    let cc = NvrtcCompiler::new(ArchSku::Sm90.into()).expect("Sm90 is a well-formed cuda: target");
    let kernels = [
        kernel(
            "drop_plain",
            vec![],
            vec![init(), Stmt::MbarArriveDrop { bar: bar() }],
        ),
        kernel(
            "bulk_wait",
            vec![],
            vec![
                Stmt::BulkCommit,
                Stmt::BulkWait {
                    pending: 0,
                    read: true,
                },
            ],
        ),
        kernel(
            "prefetch",
            vec![],
            vec![Stmt::PrefetchBulk {
                src: Place::Logical {
                    buffer: 0,
                    coords: vec![u(0)],
                },
                elems: 4,
            }],
        ),
        shared_array_kernel(true),
        peer_kernel(MemorySpace::Shared, MemorySpace::ClusterShared),
    ];
    for k in &kernels {
        let l = Cuda.lower_kernel(k).expect("lowers");
        cc.compile(&l.source, &l.name, 10_000)
            .unwrap_or_else(|e| panic!("{}: {e}\n{}", k.name, l.source));
    }
}

/// `peer_kernel` with a store and a load through the cluster pointer (local 1).
fn peer_access_kernel(value: ScalarExpr) -> KernelFn {
    let mut k = peer_kernel(MemorySpace::Shared, MemorySpace::ClusterShared);
    k.locals.push(LocalDecl::scalar(U32));
    k.body.0.push(Stmt::Store {
        place: Place::Ptr {
            local: 1,
            offset: u(0),
        },
        value,
    });
    k.body.0.push(Stmt::Load {
        local: 2,
        place: Place::Ptr {
            local: 1,
            offset: u(0),
        },
    });
    k
}

#[test]
fn accesses_through_a_cluster_pointer_print_the_cluster_state_space() {
    let src = lowered(&peer_access_kernel(u(7)));
    assert!(src.contains("cvta.to.shared::cluster.u64 %0, %1;"), "{src}");
    assert!(src.contains("st.shared::cluster.b32 [%0], %1;"), "{src}");
    assert!(src.contains("ld.shared::cluster.b32 %0, [%1];"), "{src}");
    assert!(
        src.contains(".shared::cluster loads and stores need sm_90"),
        "{src}"
    );
    // The mapping itself keeps the generic form: the pointer local is a generic pointer.
    assert!(src.contains("mapa.u64"), "{src}");
}

#[test]
fn a_packed_store_through_a_cluster_pointer_prints_one_vector_store() {
    for (n, spelled) in [
        (2, "st.shared::cluster.v2.b32 [%0], {%1, %2};"),
        (4, "st.shared::cluster.v4.b32 [%0], {%1, %2, %3, %4};"),
    ] {
        let src = lowered(&peer_access_kernel(ScalarExpr::Pack(
            (0..n).map(u).collect(),
        )));
        assert!(src.contains(spelled), "{src}");
        assert!(src.contains(&format!("% {}u) __trap();", n * 4)), "{src}");
    }
}

#[test]
fn a_lane_count_without_a_shared_vector_form_is_declined_by_name() {
    let why = declined(&peer_access_kernel(ScalarExpr::Pack(
        (0..8).map(u).collect(),
    )));
    assert!(why.contains("8-lane store"), "{why}");
}
