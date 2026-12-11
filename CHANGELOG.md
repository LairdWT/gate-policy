# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
