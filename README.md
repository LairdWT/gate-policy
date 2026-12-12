# gate-policy

Composable `#![no_std]` boolean gate arenas and deterministic selection policies.

`gate-policy` separates leaf predicates over domain enums from boolean composition (`Gate`) and ordered rule selection (`Policy`).
Every public type and entry point is re-exported flat at the crate root, `unsafe` is forbidden crate-wide (`#![forbid(unsafe_code)]`), and validation, evaluation, simplification, compact serialization, and code generation are strictly iterative (zero recursion).

## Quick Start (`#![no_std]`)

Declare compile-time validated policies with `const_policy!` and capture allocation-free evaluation traces with `FixedTraceSink`:

```rust
use gate_policy::{const_policy, FixedTraceSink, GateError, SelectionSource};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Feature {
    SignedIn,
    Suspended,
    Admin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Access {
    Allow,
    Deny,
}

const_policy! {
    pub const ACCESS_POLICY: Feature => Access {
        leaf(Feature::Admin) => Access::Allow,
        all(leaf(Feature::SignedIn), not(leaf(Feature::Suspended))) => Access::Allow,
        fallback: Access::Deny,
    }
}

fn check_access(signed_in: bool, suspended: bool, admin: bool) -> Result<Access, GateError> {
    let mut trace: FixedTraceSink<16> = FixedTraceSink::new();
    let (decision, source): (&Access, SelectionSource) = ACCESS_POLICY.select_first_trace(
        |feature: &Feature| match *feature {
            Feature::SignedIn => signed_in,
            Feature::Suspended => suspended,
            Feature::Admin => admin,
        },
        &mut trace,
    )?;
    let _ = (source, trace.len());
    Ok(*decision)
}
```

## Core Concepts

### Gate

`Gate` stores a boolean expression in an 11-op flat topological arena of `GateNode` entries (`True`, `False`, `Leaf`, `Not`, `And`, `Or`, `Xor`, `Nand`, `Nor`, `Implies`, `Xnor`).
Nodes reference children by `NodeIndex`, and leaf nodes store consumer predicate values of generic type `P` (`GateNode<P>`), or `LeafId` for `const` indexed evaluation.
Validation enforces depth, node, and rule bounds through `ValidationLimits` (`DEFAULT_MAX_DEPTH`, `DEFAULT_MAX_NODES`, `DEFAULT_MAX_RULES`, `HARD_STACK_CAP`) with fluent setters (`with_max_depth`, `with_max_nodes`, `with_max_rules`) and returns `GateError` on invalid input.

- Core arena forms: `Gate`, `GateRef`, and `ConstGate` (available without `alloc`).
- Declarative `const` macro: `const_gate!` (available without `alloc`).
- Builder form: `GateBuilder` (requires `alloc`).
- Simplification: `simplify`, `simplify_eq`, and `normalize` (and `*_with_limits`) reduce `Gate` arenas (requires `alloc`).

### Policy

`Policy` holds an ordered list of `(Gate, Outcome)` pairs (`PolicyRule`) plus a mandatory explicit fallback outcome.
Evaluation checks rules in order (`select_first`, `select_first_with_scratch`, `try_select_first`, `try_select_first_with_scratch`, `select_all`, `select_all_with_scratch`, `try_select_all`, `try_select_all_with_scratch`, `select_first_trace`, `select_all_trace`) and returns the outcome of the first matching gate, or the fallback outcome when no rule matches.
`SelectionSource` records whether the result came from `Rule(index)` or `Fallback`.

- Core policy forms: `Policy`, `PolicyRef`, `ConstPolicy`, and `PolicyRule` (available without `alloc`).
- Declarative `const` macro and constructors: `const_policy!`, `PolicyRef::from_slices_const[_checked]`, `ConstPolicy::from_arrays_const[_checked]`, `select_first_const`, and `select_first_with_source_const` (available without `alloc`).
- Builder and simplification forms: `PolicyBuilder`, `Policy::simplify`, `Policy::simplify_eq`, `Policy::normalize`, and `*_with_limits` (requires `alloc`).

## Evaluation Modes

1. **Runtime fast and traced evaluation**: Evaluate gates and policies at runtime, optionally recording `TraceEvent` entries (including `TraceEventKind::RuleEvaluated`) to a `TraceSink` (`FixedTraceSink<CAP>` or `SliceTraceSink` in core `#![no_std]`, or `VecTraceSink` with `alloc`).
2. **Compile-time evaluation**: Validate and evaluate `GateRef`, `ConstGate`, `PolicyRef`, and `ConstPolicy` values inside `const` contexts (`from_slice_const[_checked]`, `from_array_const[_checked]`, `from_slices_const[_checked]`, `from_arrays_const[_checked]`, `as_gate_ref_const`, `as_policy_ref_const`, `evaluate_const`, `select_first_const`, `select_first_with_source_const`).
3. **Compile-time macros**: Declare gates and policies without manual indexing (`const_gate!`, `const_policy!`), generate typed `const fn` evaluators and selectors (`define_const_gate_evaluator!`, `define_const_policy_selector!`), and assert invariants at compile time (`const_assert_gate!`, `const_assert_policy!`).
4. **Source code generation (`codegen`)**: Emit short-circuiting, warning-free Rust expressions and functions from gates and policies using `emit_gate_expr[_with_config]`, `emit_policy_fn[_with_config]`, `CodegenConfig`, `GateCodegenLeaf`, and `PolicyCodegenOutcome`.

## Feature Matrix

Disable default features (`default-features = false`) for core `#![no_std]` usage without an allocator. All public items are exported at the crate root `gate_policy::*`.

| Feature | Default | Implies | Items Enabled |
| --- | --- | --- | --- |
| *(core)* | Always | - | `Gate`, `GateRef`, `ConstGate`, `Policy`, `PolicyRef`, `ConstPolicy`, `PolicyRule`, `GateNode`, `NodeIndex`, `LeafId`, `ValidationLimits`, `GateError`, `FixedTraceSink`, `SliceTraceSink`, `TraceEvent`, `const_gate!`, `const_policy!`, `define_const_*!`, `const_assert_*!` |
| `alloc` | Yes | `serde?/alloc` | `OwnedGate`, `OwnedPolicy`, `GateBuilder`, `PolicyBuilder`, `simplify` / `simplify_eq` / `normalize` methods, `VecTraceSink` |
| `serde` | No | - | `CompactGate`, `CompactPolicy`, `CompactDecodeError`, `serialize_compact_*`; with `alloc`, adds `decode_compact_*_with_limits`, `deserialize_compact_*_with_limits`, `deserialize_nested_*_with_limits`, and nested `Serialize`/`Deserialize` |
| `codegen` | No | `alloc` | `CodegenConfig`, `emit_gate_expr[_with_config]`, `emit_policy_fn[_with_config]`, `GateCodegenLeaf`, `PolicyCodegenOutcome` |

## MSRV

The minimum supported Rust version is `1.95.0` (Rust edition `2024`).

## License

Dual-licensed under `MIT` or `Apache-2.0` (`MIT OR Apache-2.0`).
