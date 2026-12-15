# gate-policy

Composable `#![no_std]` boolean gate arenas and deterministic selection policies.

`gate-policy` separates leaf predicates over domain enums from boolean composition (`Gate`) and ordered rule selection (`Policy`).
Every public type and entry point is re-exported flat at the crate root, `unsafe` is forbidden crate-wide (`#![forbid(unsafe_code)]`), and validation, evaluation, simplification, compact serialization, and code generation are strictly iterative (zero recursion).

## Quick Start (`#![no_std]`)

Declare compile-time validated policies with `const_policy!` and capture allocation-free evaluation traces with `FixedTraceSink`:

```rust fragment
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
    const ACCESS_POLICY: Feature => Access {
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
`select_first` checks rules in order and returns the first matching outcome or the fallback.
`select_all` calls the visitor for every matching rule and returns the match count. It skips the fallback.
`SelectionSource` records whether the result came from `Rule(index)` or `Fallback`.

- Core policy forms: `Policy`, `PolicyRef`, `ConstPolicy`, and `PolicyRule` (available without `alloc`).
- Declarative `const` macro and constructors: `const_policy!`, `PolicyRef::from_slices_const[_checked]`, `ConstPolicy::from_arrays_const[_checked]`, `select_first_const`, and `select_first_with_source_const` (available without `alloc`).
- Builder and simplification forms: `PolicyBuilder`, `Policy::simplify`, `Policy::simplify_eq`, `Policy::normalize`, and `*_with_limits` (requires `alloc`).

## Evaluation Modes

For a constant gate or policy, size the stack directly with
`let mut scratch = [gate_policy::EvalFrame::EMPTY; POLICY.required_scratch_len()];`
and pass `&mut scratch` to `select_first_with_scratch` or `evaluate_with_scratch`.
The length is a compile-time `usize`, including zero for a fallback-only policy.

### Reuse shared results

Use memoization when several edges point to the same node and the predicate
stays stable for one decision. A cache hit skips the entire subtree. Separate
nodes with equal leaf values still call the predicate independently.
For trees without sharing, ordinary evaluation avoids clearing a cache.

| Decision | Allocation-free method | Memoized trace method |
| --- | --- | --- |
| Gate value | `evaluate_memoized_with_scratch` | `evaluate_trace_memoized_with_scratch` |
| First outcome | `select_first_memoized_with_scratch` | - |
| First outcome and source | `select_first_memoized_with_source_scratch` | `select_first_trace_memoized_with_scratch` |
| Visit every match | `select_all_memoized_with_scratch` | `select_all_trace_memoized_with_scratch` |

For the constant policy above, the compiler can size both arrays.

```rust fragment
let mut frames = [gate_policy::EvalFrame::EMPTY; ACCESS_POLICY.required_scratch_len()];
let mut cache = [None; ACCESS_POLICY.as_const_nodes().len()];
let (decision, source) = ACCESS_POLICY.select_first_memoized_with_source_scratch(
    &mut frames,
    &mut cache,
    |feature: &Feature| match *feature {
        Feature::SignedIn => signed_in,
        Feature::Suspended => suspended,
        Feature::Admin => admin,
    },
)?;
```

For a constant gate use `as_const_slice().len()` for the cache. For dynamic
arenas use `nodes().len()`. Each call checks both capacities before running
callbacks, clears the active cache prefix once, and leaves extra slots alone.
An undersized buffer returns `StackCapacityExceeded` or `CacheCapacityExceeded`.
With `alloc`, `gate.evaluate_memoized(predicate)` supplies both buffers.

Prefix a method in the table with `try_` for a fallible predicate. The outer
error carries the predicate failure. The inner error carries a `GateError`.
An all-match visitor may already have received earlier matches when a later
predicate fails. Use the ordinary or traced methods for per-occurrence effects.

### Other evaluation modes

1. **Runtime fast and traced evaluation**: Evaluate gates and policies at runtime, optionally recording `TraceEvent` entries (including `TraceEventKind::RuleEvaluated`) to a `TraceSink` (`FixedTraceSink<CAP>` or `SliceTraceSink` in core `#![no_std]`, or `VecTraceSink` with `alloc`). Use `try_evaluate_trace_with_scratch` and `try_select_first_trace_with_scratch` for fallible leaf predicates with tracing, and `Policy::blame_leaf`, `SliceTraceSink::blame_leaf`, or `FixedTraceSink::blame_leaf` for fallback-aware and truncation-safe leaf attribution.
2. **Arena introspection and leaf mapping**: Inspect nodes and sharing without allocation using `GateNode::as_leaf`, `GateNode::children`, and `Gate::has_shared_nodes`, or transform leaf predicates while preserving topology and validated depth with `Gate::try_map_leaves` (`alloc`).
3. **Compile-time evaluation**: Validate and evaluate `GateRef`, `ConstGate`, `PolicyRef`, and `ConstPolicy` values inside `const` contexts (`from_slice_const[_checked]`, `from_array_const[_checked]`, `from_slices_const[_checked]`, `from_arrays_const[_checked]`, `as_gate_ref_const`, `as_policy_ref_const`, `evaluate_const`, `select_first_const`, `select_first_with_source_const`).
4. **Compile-time macros**: Declare gates and policies without manual indexing (`const_gate!`, `const_policy!`), generate typed `const fn` evaluators and selectors (`define_const_gate_evaluator!`, `define_const_policy_selector!`), and assert invariants at compile time (`const_assert_gate!`, `const_assert_policy!`).
5. **Source code generation (`codegen`)**: Emit short-circuiting, warning-free Rust expressions and functions from gates and policies using `emit_gate_expr[_with_config]`, `emit_policy_fn[_with_config]`, `CodegenConfig`, `GateCodegenLeaf`, and `PolicyCodegenOutcome`.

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
