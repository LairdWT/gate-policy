//! Composable `#![no_std]` boolean gate arenas and deterministic typed selection policies.
//!
//! `gate-policy` separates domain leaf predicates (`match` over consumer enums) from
//! boolean gate composition ([`Gate`]) and ordered outcome selection ([`Policy`]) with a
//! mandatory explicit fallback. Every public type and entry point is re-exported flat at
//! the crate root, and `unsafe` is forbidden crate-wide.
//!
//! ## Execution Model and Safety Bounds
//!
//! - Validation, evaluation, simplification, compact `serde` encoding, and Rust source
//!   generation are strictly iterative (zero recursion).
//! - Human-readable nested `serde` serialization and deserialization (`serde` feature)
//!   use depth-bounded recursion enforced by [`ValidationLimits`] and [`HARD_STACK_CAP`].
//! - Runtime `#![no_std]` (no-`alloc`) depth validation uses a fixed stack table capped at
//!   [`NO_ALLOC_VALIDATION_CAP`] nodes; compile-time `const fn` validation is capped at
//!   [`CONST_VALIDATION_CAP`] nodes. Exceeding either cap returns
//!   [`GateError::ValidationTableCapacityExceeded`].
//! - Customize structural bounds fluently with [`ValidationLimits::DEFAULT`],
//!   [`ValidationLimits::with_max_depth`], [`ValidationLimits::with_max_nodes`], and
//!   [`ValidationLimits::with_max_rules`]. Capture `#![no_std]` evaluation traces without
//!   heap allocation via [`FixedTraceSink`] or [`SliceTraceSink`].
//!
//! ## Reusing evaluation storage
//!
//! Size the frame slice with [`Gate::required_scratch_len`] or [`Policy::required_scratch_len`].
//! For shared subexpressions with stable inputs, supply one additional `Option<bool>`
//! per arena node to [`Gate::evaluate_memoized_with_scratch`],
//! [`Policy::select_first_memoized_with_source_scratch`] or
//! [`Policy::select_all_memoized_with_scratch`]. The cache lasts for one call,
//! including every rule visited in that call. Different nodes containing equal
//! leaf values still invoke the predicate separately. Use the ordinary evaluator
//! for callbacks that must observe every occurrence.
//!
//! ## Core `no_std` Example
//!
//! ```
//! # fn main() -> Result<(), gate_policy::GateError> {
//! use gate_policy::{
//!     ConstGate, Gate, GateNode, LeafId, NodeIndex, PolicyRef, PolicyRule, SelectionSource,
//!     ValidationLimits,
//! };
//!
//! let gate: ConstGate<LeafId, 3> = Gate::from_nodes([
//!     GateNode::Leaf(LeafId::new(0)),
//!     GateNode::Leaf(LeafId::new(1)),
//!     GateNode::And(NodeIndex::new(0), NodeIndex::new(1)),
//! ])?;
//! let allowed: bool = gate.evaluate(|leaf: &LeafId| leaf.get() < 2)?;
//! assert!(allowed);
//!
//! let nodes: [GateNode<LeafId>; 2] = [
//!     GateNode::Leaf(LeafId::new(0)),
//!     GateNode::Not(NodeIndex::new(0)),
//! ];
//! let rules: [PolicyRule<&str>; 1] = [PolicyRule::new(NodeIndex::new(1), "deny")];
//! let policy: PolicyRef<'_, LeafId, &str> =
//!     PolicyRef::from_slices_const(&nodes, &rules, "allow", ValidationLimits::DEFAULT)?;
//! let selected: (&&str, SelectionSource) = policy.select_first_with_source_const(&[false])?;
//! assert_eq!(selected, (&"deny", SelectionSource::Rule(0)));
//! # Ok(())
//! # }
//! ```
//!
//! ## Builder Example (`alloc`)
//!
//! ```
//! # fn main() -> Result<(), gate_policy::GateError> {
//! # #[cfg(feature = "alloc")]
//! # {
//! use gate_policy::{
//!     GateBuilder, NodeIndex, OwnedGate, OwnedPolicy, PolicyBuilder, SelectionSource,
//! };
//!
//! #[derive(Clone, Copy, Debug, PartialEq, Eq)]
//! enum Feature {
//!     SignedIn,
//!     Suspended,
//! }
//!
//! #[derive(Clone, Copy, Debug, PartialEq, Eq)]
//! enum Access {
//!     Allow,
//!     Deny,
//! }
//!
//! let mut gate_builder: GateBuilder<Feature> = GateBuilder::new();
//! let signed_in: NodeIndex = gate_builder.leaf(Feature::SignedIn)?;
//! let suspended: NodeIndex = gate_builder.leaf(Feature::Suspended)?;
//! let not_suspended: NodeIndex = gate_builder.not(suspended)?;
//! let can_enter: NodeIndex = gate_builder.and(signed_in, not_suspended)?;
//! let gate: OwnedGate<Feature> = gate_builder.build(can_enter)?;
//! assert!(gate.evaluate(|feature: &Feature| matches!(feature, Feature::SignedIn))?);
//!
//! let mut policy_builder: PolicyBuilder<Feature, Access> = PolicyBuilder::new(Access::Deny);
//! let rule_signed_in: NodeIndex = policy_builder.gates_mut().leaf(Feature::SignedIn)?;
//! let rule_suspended: NodeIndex = policy_builder.gates_mut().leaf(Feature::Suspended)?;
//! let rule_not_suspended: NodeIndex = policy_builder.gates_mut().not(rule_suspended)?;
//! let rule_root: NodeIndex = policy_builder
//!     .gates_mut()
//!     .and(rule_signed_in, rule_not_suspended)?;
//! policy_builder.push_rule(rule_root, Access::Allow);
//! let policy: OwnedPolicy<Feature, Access> = policy_builder.build()?;
//!
//! let decision: (&Access, SelectionSource) =
//!     policy.select_first_with_source(|feature: &Feature| matches!(feature, Feature::SignedIn))?;
//! assert_eq!(decision, (&Access::Allow, SelectionSource::Rule(0)));
//! # }
//! # Ok(())
//! # }
//! ```

#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

mod arena;
#[cfg(feature = "alloc")]
mod builder;
#[cfg(feature = "codegen")]
mod codegen;
mod const_eval;
mod eval;
mod macros;
mod models;
mod policy;
#[cfg(feature = "serde")]
mod serde_compact;
#[cfg(feature = "serde")]
mod serde_nested;
#[cfg(feature = "alloc")]
mod simplify;
mod trace;

/// Internal macro support re-exports; not part of the public API.
#[doc(hidden)]
pub mod __private {
    pub use crate::const_eval::evaluate_const_nodes;
    pub use crate::macros::{MacroEvalFrame, const_init_eval, const_next_leaf};
}

#[cfg(feature = "alloc")]
pub use crate::arena::OwnedGate;
pub use crate::arena::{ConstGate, Gate, GateRef, validate_nodes, validate_nodes_with_limits};
#[cfg(feature = "alloc")]
pub use crate::builder::GateBuilder;
#[cfg(feature = "codegen")]
pub use crate::codegen::{
    CodegenConfig, GateCodegenLeaf, PolicyCodegenOutcome, emit_gate_expr,
    emit_gate_expr_with_config, emit_policy_fn, emit_policy_fn_with_config,
};
pub use crate::const_eval::{
    evaluate_const_nodes, validate_nodes_const, validate_nodes_const_with_limits,
};
#[cfg(feature = "codegen")]
pub use crate::models::DEFAULT_MAX_CODEGEN_BYTES;
pub use crate::models::{
    CONST_VALIDATION_CAP, DEFAULT_MAX_DEPTH, DEFAULT_MAX_NODES, DEFAULT_MAX_RULES,
    DEFAULT_MAX_SERIALIZED_NODES, EvalFrame, GateError, GateNode, HARD_STACK_CAP, LeafId,
    NO_ALLOC_VALIDATION_CAP, NodeIndex, PolicyRule, SelectionSource, TraceEvent, TraceEventKind,
    ValidationLimits,
};
pub use crate::policy::{ConstPolicy, Policy, PolicyRef};
#[cfg(feature = "alloc")]
pub use crate::policy::{OwnedPolicy, PolicyBuilder};
#[cfg(feature = "serde")]
pub use crate::serde_compact::{
    CompactDecodeError, CompactGate, CompactPolicy, serialize_compact_gate,
    serialize_compact_policy,
};
#[cfg(all(feature = "serde", feature = "alloc"))]
pub use crate::serde_compact::{
    decode_compact_gate_with_limits, decode_compact_policy_with_limits,
    deserialize_compact_gate_with_limits, deserialize_compact_policy_with_limits,
};
#[cfg(all(feature = "serde", feature = "alloc"))]
pub use crate::serde_nested::{
    deserialize_nested_gate_with_limits, deserialize_nested_policy_with_limits,
};
#[cfg(feature = "alloc")]
pub use crate::trace::VecTraceSink;
pub use crate::trace::{FixedTraceSink, SliceTraceSink, TraceSink};

#[cfg(test)]
use serde as _;
#[cfg(test)]
use serde_json as _;
