# gate-policy

Composable `#![no_std]` boolean gate arenas and deterministic selection policies.

`gate-policy` separates leaf predicates over domain enums from boolean composition (`Gate`) and ordered rule selection (`Policy`).
All validation, evaluation, simplification, serialization, and code generation paths are iterative with zero recursion and `#![forbid(unsafe_code)]`.

## Core Concepts

### Gate

`Gate` stores a boolean expression in an 11-op flat topological arena of `GateNode` entries.
Nodes reference children by `NodeIndex`, and leaf nodes reference domain predicates by `LeafId`.
Validation enforces depth and node bounds through `ValidationLimits` (`DEFAULT_MAX_DEPTH`, `DEFAULT_MAX_NODES`, `HARD_STACK_CAP`) and returns `GateError` on invalid input.

- Core arena forms: `Gate`, `GateRef`, and `ConstGate` (available without `alloc`).
- Builder form: `GateBuilder` (requires `alloc`).
- Simplification: `simplify` reduces `Gate` arenas (requires `alloc`).

### Policy

`Policy` holds an ordered list of `(Gate, Outcome)` pairs (`PolicyRule`) plus a mandatory explicit fallback outcome.
Evaluation checks rules in order and returns the outcome of the first matching gate, or the fallback outcome when no rule matches.
`SelectionSource` records whether the result came from a rule match or the fallback.

- Core policy forms: `Policy`, `PolicyRef`, `ConstPolicy`, and `PolicyRule` (available without `alloc`).
- Builder form: `PolicyBuilder` (requires `alloc`).

## Evaluation Modes

1. **Runtime fast and traced evaluation (`eval`, `trace`)**: Evaluate gates and policies at runtime, optionally recording `TraceEvent` entries to a `TraceSink` (`SliceTraceSink` in core `no_std`, or `VecTraceSink` with `alloc`).
2. **Compile-time evaluation (`const_eval`)**: Evaluate `ConstGate` and `ConstPolicy` values inside `const` contexts.
3. **Compile-time assertions (`macros`)**: Verify structural and evaluation invariants at compile time.
4. **Source code generation (`codegen`)**: Emit Rust expressions and functions from gates and policies using `emit_gate_expr`, `emit_policy_fn`, `GateCodegenLeaf`, and `PolicyCodegenOutcome`.

## Feature Matrix

Disable default features (`default-features = false`) for core `#![no_std]` usage without an allocator.

| Feature | Default | Implies | Modules and Types Enabled |
| --- | --- | --- | --- |
| *(core)* | Always | - | `arena`, `const_eval`, `eval`, `macros`, `models`, `policy`, `trace` (`SliceTraceSink`) |
| `alloc` | Yes | `serde?/alloc` | `builder` (`GateBuilder`), `PolicyBuilder`, `simplify`, `trace::VecTraceSink` |
| `serde` | No | - | `serde_compact` (`CompactGate`, `CompactPolicy`); enables `serde_nested` with `alloc` |
| `codegen` | No | `alloc` | `codegen` (`emit_gate_expr`, `emit_policy_fn`, `GateCodegenLeaf`, `PolicyCodegenOutcome`) |

## MSRV

The minimum supported Rust version is `1.95.0` (Rust edition `2024`).

## License

Dual-licensed under `MIT` or `Apache-2.0` (`MIT OR Apache-2.0`).
