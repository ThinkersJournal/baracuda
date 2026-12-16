# The CUDA targets Baracuda emits, and the capability set of each (ROADMAP S10)

Answers Unpopped `docs/ir-union-asks.md` section 1c, ThunderKittens 58 and CUTLASS 96.

**Sources.** `baracuda-cuda-emit` `src/kernel.rs` (the requirement each lowering records in `KernelInterface`, and its
`#error` guards) and `src/nvrtc.rs` (`cuda:` token to `-arch`); `unpopped-vocab` `src/target.rs` and `unpopped`
`src/capability.rs`, `src/capset.rs` at Unpopped `880075fe`.

## Where the entries can go

The row names `unpopped-vocab`'s `target.rs`. That module holds no per-target entries: `TargetId` interns any
well-formed token, and its docs leave the capability vocabulary to the namespace owner. Two places in `unpopped` do
hold per-target facts:

- `capability.rs` `TargetCapabilities`: resource limits, already carried for these targets (`sm90a` and `sm100a`
  resolve to the `sm90` and `sm100` rows). **No ask.**
- `capset.rs` `CapabilitySet`: keyed facts with provenance, including `CapKey::Feature(FeatureToken)`. **This is the
  ask:** a way to get, for a `cuda:` target, a set holding the features below as `CapSource::Declared`. Where the
  function lives is Unpopped's choice.

## Feature facts

The token names are a proposal; `cuda:` is Baracuda's namespace, and these are feature names inside it, not target
tokens.

| feature token | emitter's stated requirement | compile checks named in the emitter's sources |
|---|---|---|
| `dp4a` | sm_61 or newer | |
| `cp-async` | sm_80 or newer | |
| `mbarrier` (plain forms) | sm_80 or newer | |
| `mma-sync` | sm_80 or newer | |
| `tensormap-copy` (with `mbarrier` transaction counts) | sm_90 or newer | `ptxas` sm_90a |
| `wgmma` | sm_90a only | `ptxas` sm_90a |
| `tile-gather4` | sm_100 or newer | `ptxas` sm_100a |
| `tensormap-swizzle-atomicity` | sm_100 or newer | `ptxas` sm_100a |
| `tile-scatter4` | sm_100a | `ptxas` sm_100a |
| `tcgen05` | sm_100a | `ptxas` sm_100a |

Blank means this document makes no per-arch compile claim: the requirement is the emitter's statement. The only GPU
here is sm_89, so nothing above sm_89 has been run.

## Sets per target

An `a` target is architecture-exclusive (`cuda:` namespace annex, section 3): its features are not inherited by a later
target, so these sets are listed one by one, not derived by comparing numbers.

| target | features |
|---|---|
| `cuda:sm61` | `dp4a` |
| `cuda:sm80`, `cuda:sm89` | `dp4a`, `cp-async`, `mbarrier`, `mma-sync` |
| `cuda:sm90` | the `sm89` set, `tensormap-copy` |
| `cuda:sm90a` | the `sm90` set, `wgmma` |
| `cuda:sm100` | the `sm90` set, `tile-gather4`, `tensormap-swizzle-atomicity` |
| `cuda:sm100a` | the `sm100` set, `tile-scatter4`, `tcgen05` |

Any other `cuda:` token: **unknown**, not empty. `CapabilitySet` already reads an unrecorded key that way.

**Vera Rubin:** the emitter has no target for it and states nothing about it.

## Not asked

- A `CapKey` or `CapValue` variant: the existing ones are enough.
- Any change to IR statements.
