//! Composable `#![no_std]` boolean gate arenas and deterministic typed selection policies.
//!
//! `gate-policy` separates domain leaf predicates (`match` over consumer enums) from
//! boolean gate composition ([`Gate`]) and ordered outcome selection ([`Policy`]) with a
//! mandatory explicit fallback. All validation, evaluation, simplification, serialization,
//! and source generation paths are strictly iterative (zero recursion) and forbid `unsafe`.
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

pub mod arena;
#[cfg(feature = "alloc")]
pub mod builder;
#[cfg(feature = "codegen")]
pub mod codegen;
pub mod const_eval;
pub mod eval;
pub mod macros;
pub mod models;
pub mod policy;
#[cfg(feature = "serde")]
pub mod serde_compact;
#[cfg(feature = "serde")]
pub mod serde_nested;
#[cfg(feature = "alloc")]
pub mod simplify;
pub mod trace;

#[cfg(feature = "alloc")]
pub use crate::arena::OwnedGate;
pub use crate::arena::{ConstGate, Gate, GateRef};
#[cfg(feature = "alloc")]
pub use crate::builder::GateBuilder;
#[cfg(feature = "codegen")]
pub use crate::codegen::{GateCodegenLeaf, PolicyCodegenOutcome, emit_gate_expr, emit_policy_fn};
pub use crate::models::{
    DEFAULT_MAX_CODEGEN_BYTES, DEFAULT_MAX_DEPTH, DEFAULT_MAX_NODES, DEFAULT_MAX_RULES,
    DEFAULT_MAX_SERIALIZED_NODES, EvalFrame, GateError, GateNode, HARD_STACK_CAP, LeafId,
    NodeIndex, SelectionSource, TraceEvent, TraceEventKind, ValidationLimits,
};
pub use crate::policy::{ConstPolicy, Policy, PolicyRef, PolicyRule};
#[cfg(feature = "alloc")]
pub use crate::policy::{OwnedPolicy, PolicyBuilder};
#[cfg(feature = "serde")]
pub use crate::serde_compact::{CompactGate, CompactPolicy};
#[cfg(all(feature = "serde", feature = "alloc"))]
pub use crate::serde_compact::{
    deserialize_compact_gate_with_limits, deserialize_compact_policy_with_limits,
};
#[cfg(feature = "alloc")]
pub use crate::trace::VecTraceSink;
pub use crate::trace::{SliceTraceSink, TraceSink};

#[cfg(test)]
use serde as _;
#[cfg(test)]
use serde_json as _;
