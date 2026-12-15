# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.0] - 2026-12-15

### Added

- Allocation-free `#![no_std]` memoized trace evaluators: `Gate::evaluate_trace_memoized_with_scratch`, `Policy::select_first_trace_memoized_with_scratch`, and `Policy::select_all_trace_memoized_with_scratch`.
- Fallible trace evaluators: `Gate::try_evaluate_trace_with_scratch` and `Policy::try_select_first_trace_with_scratch` for short-circuiting typed leaf errors with trace capture.
- Arena and node introspection helpers: `const fn GateNode::as_leaf`, `const fn GateNode::children`, `Gate::has_shared_nodes`, and `OwnedGate::try_map_leaves` (under `alloc`, available on any `Gate` storage).
- Fallback-aware and truncation-safe leaf blame helpers: `Policy::blame_leaf` (returns `None` on `SelectionSource::Fallback`), `SliceTraceSink::blame_leaf`, and `FixedTraceSink::blame_leaf` (return `None` when truncated).

## [1.2.0] - 2026-12-12

- Added allocation-free memoized gate evaluation and ordered first-match, first-match with source, and all-match selection. Each has a fallible callback variant.
- Added `GateError::CacheCapacityExceeded` for undersized caller caches. Both buffers are checked before any callback runs.
- Routed `Gate::evaluate_memoized` through the same evaluator. Existing ordinary, traced and const evaluation retain their callback behavior.

## [1.1.0] - 2026-12-12

- Added `Gate::evaluate_memoized` under `alloc` to bound evaluation work on shared subexpressions.
- Added `const fn required_scratch_len() -> usize` to gates and policies for exact frame arrays on stable Rust.

## [1.0.0] - 2026-12-12

### Changed

- Froze the stable `1.0.0` SemVer API surface with zero breaking changes from `0.3.0`, proven across 4 production Rust codebases.

## [0.3.0] - 2026-12-12

### Added

- Declarative compile-time macros `const_gate!` and `const_policy!` supporting all 11 boolean operators, n-ary `all(...)` / `any(...)`, empty-rule policies, and outer doc attributes without manual node indexing.
- Panicking compile-time checked constructors and `const` reference views: `GateRef::from_slice_const[_with_limits]_checked`, `ConstGate::from_array_const[_with_limits]_checked`, `PolicyRef::from_slices_const[_with_limits]_checked`, `ConstPolicy::from_arrays_const[_with_limits]_checked`, `ConstGate::as_gate_ref_const`, and `ConstPolicy::as_policy_ref_const`.
- `define_const_gate_evaluator!` and `define_const_policy_selector!` support for outer attributes (including doc comments) and `ConstGate` / `ConstPolicy` inputs.
- Fixed-capacity `#![no_std]` trace sink `FixedTraceSink<CAP>` (`new`, `Default`, `clear`, `len`, `is_empty`, `capacity`, `is_truncated`, `dropped`, `last_leaf_index`), `TraceEvent::EMPTY` / `TraceEvent::new`, `TraceEventKind::RuleEvaluated`, and `Policy::select_all_trace`.
- Typed two-phase compact deserialization helpers `decode_compact_gate_with_limits` and `decode_compact_policy_with_limits` returning `CompactDecodeError<E>` (`Deserialize(E)` vs `Validation(GateError)`).
- Limits-aware nested deserialization entry points `deserialize_nested_gate_with_limits` and `deserialize_nested_policy_with_limits`.
- `CodegenConfig` (`DEFAULT`, `new`, `with_max_bytes`, `with_visibility`, `with_eager_hoisting`) with `emit_gate_expr_with_config` and `emit_policy_fn_with_config`.
- `Policy` parity methods: `Policy::normalize`, `Policy::normalize_with_limits`, `Policy::simplify_with_limits`, `Policy::simplify_eq_with_limits`, `Policy::try_select_first_with_scratch`, and `Policy::try_select_all_with_scratch`.
- Fluent `ValidationLimits::with_max_depth` and `ValidationLimits::with_max_nodes` builders.
- `GateError::ValidationTableCapacityExceeded` for fixed-capacity `#![no_std]` (`NO_ALLOC_VALIDATION_CAP`) and `const` (`CONST_VALIDATION_CAP`) bottom-up validation tables.

### Changed

- Sealed internal module paths (`arena`, `builder`, `codegen`, `const_eval`, `eval`, `macros`, `models`, `policy`, `serde_compact`, `serde_nested`, `simplify`, `trace`) as private; all public types and functions are now exported flat at the crate root `gate_policy::*`.
- Unified `Policy::simplify(&self)` and `Policy::simplify_eq(&self)` to zero-argument default-limits signatures matching `Gate::simplify(&self)` (explicit limits moved to `*_with_limits`).
- Marked `ValidationLimits`, `TraceEvent`, `TraceEventKind`, `CompactDecodeError`, and `CodegenConfig` as `#[non_exhaustive]`.
- `codegen` now preserves strict left-to-right short-circuiting and policy rule ordering by default (hoisting only unconditional entry-spine shared nodes unless `CodegenConfig::with_eager_hoisting(true)` is set) and emits warning-free negations (`!ctx.flag`, `!(a && b)`).
- `GateRef<'_, P>` and `PolicyRef<'_, P, O>` now implement `Copy`, `Clone`, and `Hash` even when `P` is non-`Copy` (`O: Copy` for `PolicyRef`).

### Fixed

- Prefixed unused context parameter names with `_` in `emit_policy_fn` when a policy contains only constant (`True`/`False`) rules with no leaf references.
- Fixed nested `serde` list deserialization (`{"all": []}` / `{"all": [leaf]}`) at `max_depth` and rejected trailing elements exceeding depth or node limits.

## [0.2.0] - 2026-12-11

### Added

- `ValidationLimits::max_rules` (`DEFAULT_MAX_RULES = 1024`), `ValidationLimits::with_max_rules`, and `GateError::RuleLimitExceeded` enforced across `Policy::from_parts`, `const_eval` policy validation, `serde_compact`, and `serde_nested`.
- `ValidationLimits` limits-aware deserialization helpers `deserialize_compact_gate_with_limits` and `deserialize_compact_policy_with_limits` in `serde_compact`.
- `Policy` parity methods: `select_first_with_scratch`, `select_first_with_source_scratch`, `select_all_with_scratch`, `try_select_first`, `try_select_first_with_source`, `try_select_all`, `as_ref_policy`, `Policy::simplify_eq`, and `Copy` for `Policy<P, O, NodeStorage, RuleStorage>` when type parameters are `Copy`.
- Compile-time `const` policy constructors and selectors: `PolicyRef::from_slices_const`, `ConstPolicy::from_arrays_const`, `PolicyRef::as_const_nodes`, `PolicyRef::as_const_rules`, `select_first_const`, `select_first_with_source_const`, and `define_const_policy_selector!`.
- Explicit-limits gate simplification/lowering methods: `Gate::simplify_with_limits`, `Gate::simplify_eq_with_limits`, and `Gate::normalize_with_limits` (supporting validated depth `> 64`).
- `GateError::ExpansionLimitExceeded` (`DEFAULT_MAX_SERIALIZED_NODES = 8192`, `DEFAULT_MAX_CODEGEN_BYTES = 262_144`).
- Runnable crate-root doctests in `src/lib.rs`.

### Changed

- Marked `GateError` as `#[non_exhaustive]`.
- Added `pub max_rules: u32` field to `ValidationLimits`.
- `emit_policy_fn` strips one outer parenthesis pair from rule `if` conditions and prefixes unused parameter names with `_` when a policy has zero rules.

### Fixed

- Replaced exponential DAG depth traversal with linear-time bottom-up dynamic programming in `arena`, `policy`, and `const_eval` so shared diamond DAGs validate without hanging.
- Added bounded iterative expansion counting (`count_expanded_nodes`) before nested `serde` serialization so exponential diamond DAGs fail fast with `GateError::ExpansionLimitExceeded`.
- Emitted linear `let gate_node_K: bool = ...;` bindings for shared compound DAG nodes in `codegen` and parenthesized operator-containing leaf expressions inside binary operators (`Xor`, `Xnor`, and peers).
- Enforced arena topology and node limits in `Policy::from_parts` and `const_eval` even when `rules` is empty, rejecting cyclic or forward-referencing `nodes` with `GateError::InvalidChildIndex`.
- Clarified `README.md` to distinguish generic `GateNode<P>` predicates from `LeafId` `const` indexed evaluation and documented `const` `Policy` APIs.

## [0.1.1] - 2026-12-11

### Fixed

- Relaxed optional `serde` dependency from exact pin `"=1.0.228"` to semver range `"1.0.228"` so downstream consumers pinned to `1.0.228`, `1.0.229`, or newer `1.0.x` releases unify without Cargo version conflicts.

## [0.1.0] - 2026-12-11

### Added

- Core `#![no_std]` crate with `#![forbid(unsafe_code)]` and strictly iterative algorithms (zero recursion).
- Core modules (available with `--no-default-features`):
  - `arena`: 11-op flat topological arena types (`Gate`, `GateRef`, `ConstGate`).
  - `const_eval`: `const` evaluation for gates and policies.
  - `eval`: runtime gate and policy evaluation.
  - `macros`: compile-time `const` assertion macros.
  - `models`: node, index, frame, trace, limit, and error types (`GateNode`, `NodeIndex`, `LeafId`, `EvalFrame`, `SelectionSource`, `TraceEvent`, `TraceEventKind`, `ValidationLimits`, `GateError`, `DEFAULT_MAX_DEPTH`, `DEFAULT_MAX_NODES`, `HARD_STACK_CAP`).
  - `policy`: ordered `(Gate, Outcome)` rule policies with mandatory explicit fallback (`Policy`, `PolicyRef`, `ConstPolicy`, `PolicyRule`).
  - `trace`: evaluation trace sink abstraction (`TraceSink`, `SliceTraceSink`).
- Optional feature flags:
  - `alloc` (enabled in `default`): adds `builder` (`GateBuilder`), `PolicyBuilder`, `simplify`, and `VecTraceSink`.
  - `serde`: adds `serde_compact` (`CompactGate`, `CompactPolicy`), and `serde_nested` when combined with `alloc`.
  - `codegen` (implies `alloc`): adds `codegen` (`emit_gate_expr`, `emit_policy_fn`, `GateCodegenLeaf`, `PolicyCodegenOutcome`).
- MSRV set to Rust `1.95.0` (edition `2024`) under dual `MIT OR Apache-2.0` licensing.
