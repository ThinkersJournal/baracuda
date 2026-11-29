// SPDX-License-Identifier: MIT OR Apache-2.0
//! A tiny registry of "this CUDA context was destroyed" hooks. NOT a promise to consumers: `#[doc(hidden)]` plumbing between
//! `baracuda-driver` (which destroys the contexts it owns) and `baracuda-kernels-sys` (whose dense-GEMM handle pool keys its slots by
//! context id and must give a destroyed context's slot back).
//!
//! The registry holds at most [`MAX_HOOKS`] plain `fn(u64)` pointers, stored in atomics: registering and notifying take no lock and
//! never block. A hook runs inside `Drop`, so [`notify_context_destroyed`] calls each one under `catch_unwind`: a hook that panics is
//! ignored, never propagated out of the destructor.

use core::sync::atomic::{AtomicUsize, Ordering};

/// Hook signature: the driver-assigned id (`cuCtxGetId`) of the context that was just destroyed.
pub type ContextDestroyHook = fn(u64);

/// Capacity of the registry; a further registration is refused (it returns `false`).
pub const MAX_HOOKS: usize = 4;

static HOOKS: [AtomicUsize; MAX_HOOKS] = [const { AtomicUsize::new(0) }; MAX_HOOKS];

/// Register `hook` (idempotent: registering the same function again is a no-op that returns `true`). Returns `false` when the registry is
/// full.
#[doc(hidden)]
pub fn register_context_destroy_hook(hook: ContextDestroyHook) -> bool {
    let addr = hook as usize;
    for slot in HOOKS.iter() {
        let cur = slot.load(Ordering::Acquire);
        if cur == addr {
            return true;
        }
        if cur == 0 {
            match slot.compare_exchange(0, addr, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return true,
                Err(now) if now == addr => return true,
                Err(_) => {}
            }
        }
    }
    false
}

/// Tell every registered hook that the context with driver id `id` was destroyed. Never panics, never blocks (see the module docs).
#[doc(hidden)]
pub fn notify_context_destroyed(id: u64) {
    for slot in HOOKS.iter() {
        let addr = slot.load(Ordering::Acquire);
        if addr == 0 {
            continue;
        }
        // SAFETY: a non-zero value in `HOOKS` was stored by `register_context_destroy_hook` from a `fn(u64)` pointer.
        let hook: ContextDestroyHook =
            unsafe { core::mem::transmute::<usize, ContextDestroyHook>(addr) };
        let _ = std::panic::catch_unwind(|| hook(id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicU64;

    static SEEN: AtomicU64 = AtomicU64::new(0);
    fn note(id: u64) {
        SEEN.fetch_add(id, Ordering::SeqCst);
    }
    fn boom(_id: u64) {
        panic!("a hook that panics");
    }

    #[test]
    fn registration_is_idempotent_and_a_panicking_hook_is_contained() {
        assert!(register_context_destroy_hook(note));
        assert!(
            register_context_destroy_hook(note),
            "same function twice: still true"
        );
        assert!(register_context_destroy_hook(boom));
        notify_context_destroyed(5);
        // `note` ran exactly once for the one notification, `boom` panicked and was swallowed.
        assert_eq!(SEEN.load(Ordering::SeqCst), 5);
    }
}
