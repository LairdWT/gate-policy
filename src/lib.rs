//! Composable `#![no_std]` boolean gate arenas and deterministic typed selection policies.
//!
//! `gate-policy` separates domain leaf predicates (`match` over consumer enums) from
//! boolean gate composition ([`Gate`]) and ordered outcome selection ([`Policy`]) with a
//! mandatory explicit fallback. All validation, evaluation, simplification, serialization,
//! and source generation paths are strictly iterative (zero recursion) and forbid `unsafe`.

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
#[cfg(all(feature = "serde", feature = "alloc"))]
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
    DEFAULT_MAX_DEPTH, DEFAULT_MAX_NODES, EvalFrame, GateError, GateNode, HARD_STACK_CAP, LeafId,
    NodeIndex, SelectionSource, TraceEvent, TraceEventKind, ValidationLimits,
};
pub use crate::policy::{ConstPolicy, Policy, PolicyRef, PolicyRule};
#[cfg(feature = "alloc")]
pub use crate::policy::{OwnedPolicy, PolicyBuilder};
#[cfg(feature = "serde")]
pub use crate::serde_compact::{CompactGate, CompactPolicy};
#[cfg(feature = "alloc")]
pub use crate::trace::VecTraceSink;
pub use crate::trace::{SliceTraceSink, TraceSink};

#[cfg(test)]
use serde as _;
#[cfg(test)]
use serde_json as _;
