//! Core value types, 11-operator gate AST nodes, error variants, and bounded evaluation state.

use core::error::Error;
use core::fmt;

/// Default maximum validated tree depth for arenas and deserialization.
pub const DEFAULT_MAX_DEPTH: u16 = 64;

/// Default maximum validated node count for arenas and deserialization.
pub const DEFAULT_MAX_NODES: u32 = 4096;

/// Default maximum validated rule count for policies and deserialization.
pub const DEFAULT_MAX_RULES: u32 = 1024;

/// Default maximum expanded node count permitted during nested serialization.
pub const DEFAULT_MAX_SERIALIZED_NODES: u32 = 8192;

/// Default maximum emitted byte length permitted during Rust source code generation.
pub const DEFAULT_MAX_CODEGEN_BYTES: usize = 262_144;

/// Fixed call-stack frame capacity used by the zero-allocation fast evaluator.
pub const HARD_STACK_CAP: usize = 64;

/// Zero-based topological index into a flat [`GateNode`] arena.
///
/// Every validated arena enforces that every child [`NodeIndex`] is strictly less than
/// its parent node's index, guaranteeing acyclicity without recursion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeIndex(u32);

impl NodeIndex {
    /// Creates a new node index from a raw `u32` offset.
    ///
    /// # Parameters
    ///
    /// - `raw`: zero-based offset inside the flat node slice.
    ///
    /// # Returns
    ///
    /// A typed [`NodeIndex`] wrapping `raw`.
    #[inline]
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw zero-based `u32` offset.
    ///
    /// # Returns
    ///
    /// The underlying `u32` offset.
    #[inline]
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Compact leaf identifier used by zero-macro `const fn` indexed evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeafId(u16);

impl LeafId {
    /// Creates a new leaf identifier from a raw `u16` index.
    ///
    /// # Parameters
    ///
    /// - `raw`: zero-based index into a compile-time `&[bool]` leaf table.
    ///
    /// # Returns
    ///
    /// A typed [`LeafId`] wrapping `raw`.
    #[inline]
    #[must_use]
    pub const fn new(raw: u16) -> Self {
        Self(raw)
    }

    /// Returns the raw zero-based `u16` index.
    ///
    /// # Returns
    ///
    /// The underlying `u16` index.
    #[inline]
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }
}

/// One node in a flat topological boolean gate arena over symbolic leaf type `P`.
///
/// All 11 boolean operators are preserved explicitly so `serde`, `codegen`, and
/// explanation traces retain author intent losslessly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GateNode<P> {
    /// Constant boolean `true`.
    True,
    /// Constant boolean `false`.
    False,
    /// Symbolic consumer predicate leaf.
    Leaf(P),
    /// Logical negation (`!child`).
    Not(NodeIndex),
    /// Short-circuit logical conjunction (`left && right`).
    And(NodeIndex, NodeIndex),
    /// Short-circuit logical disjunction (`left || right`).
    Or(NodeIndex, NodeIndex),
    /// Exclusive disjunction (`left ^ right`); evaluates both operands.
    Xor(NodeIndex, NodeIndex),
    /// Short-circuit negated conjunction (`!(left && right)`).
    Nand(NodeIndex, NodeIndex),
    /// Short-circuit negated disjunction (`!(left || right)`).
    Nor(NodeIndex, NodeIndex),
    /// Short-circuit material implication (`!left || right`, vacuous truth on `false`).
    Implies(NodeIndex, NodeIndex),
    /// Logical biconditional (`left == right`); evaluates both operands.
    Xnor(NodeIndex, NodeIndex),
}

/// Structural safety bounds checked once during arena construction or deserialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidationLimits {
    /// Maximum permitted tree depth from root to any leaf.
    pub max_depth: u16,
    /// Maximum permitted number of nodes in one arena.
    pub max_nodes: u32,
    /// Maximum permitted number of rules in one policy.
    pub rule_limit: u32,
}

impl ValidationLimits {
    /// Default bounds (`max_depth = 64`, `max_nodes = 4096`, `rule_limit = 1024`).
    pub const DEFAULT: Self = Self {
        max_depth: DEFAULT_MAX_DEPTH,
        max_nodes: DEFAULT_MAX_NODES,
        rule_limit: DEFAULT_MAX_RULES,
    };

    /// Creates custom validation limits using [`DEFAULT_MAX_RULES`] for policy rule bounds.
    ///
    /// # Parameters
    ///
    /// - `max_depth`: maximum permitted tree depth.
    /// - `max_nodes`: maximum permitted node count.
    ///
    /// # Returns
    ///
    /// A [`ValidationLimits`] value carrying `max_depth`, `max_nodes`, and [`DEFAULT_MAX_RULES`].
    #[inline]
    #[must_use]
    pub const fn new(max_depth: u16, max_nodes: u32) -> Self {
        Self { max_depth, max_nodes, rule_limit: DEFAULT_MAX_RULES }
    }

    /// Returns a copy of these limits with an explicit policy rule count bound.
    ///
    /// # Parameters
    ///
    /// - `max_rules`: maximum permitted number of rules in one policy.
    ///
    /// # Returns
    ///
    /// A [`ValidationLimits`] value preserving `max_depth` and `max_nodes` with `max_rules`.
    #[inline]
    #[must_use]
    pub const fn with_max_rules(self, max_rules: u32) -> Self {
        Self { max_depth: self.max_depth, max_nodes: self.max_nodes, rule_limit: max_rules }
    }
}

impl Default for ValidationLimits {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Typed failures returned by arena validation, builder checks, and `const` evaluation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateError {
    /// Arena contained zero nodes.
    EmptyArena,
    /// Arena node count exceeded the configured `max_nodes` limit.
    NodeLimitExceeded {
        /// Actual node count encountered.
        count: u32,
        /// Configured maximum node count.
        max_nodes: u32,
    },
    /// Policy rule count exceeded the configured `max_rules` limit.
    RuleLimitExceeded {
        /// Actual rule count encountered.
        count: u32,
        /// Configured maximum rule count.
        max_rules: u32,
    },
    /// Arena depth exceeded the configured `max_depth` limit.
    DepthLimitExceeded {
        /// Computed depth that exceeded the bound.
        depth: u16,
        /// Configured maximum tree depth.
        max_depth: u16,
    },
    /// A node referenced a child index that is not strictly less than its own index.
    InvalidChildIndex {
        /// Index of the parent node.
        node_index: u32,
        /// Invalid child index referenced by the parent.
        child_index: u32,
    },
    /// A root or policy rule referenced a node index outside the arena bounds.
    InvalidRootIndex {
        /// Out-of-bounds root index.
        root_index: u32,
        /// Number of nodes present in the arena.
        node_count: u32,
    },
    /// Evaluation stack scratch buffer was smaller than the arena's validated depth.
    StackCapacityExceeded {
        /// Minimum stack frames required by the arena.
        required_depth: u16,
        /// Available stack frame capacity provided by the caller.
        capacity: u16,
    },
    /// A `LeafId` exceeded the length of the supplied `const` boolean slice.
    MissingLeafBit {
        /// Leaf identifier that was out of bounds.
        leaf_id: u16,
        /// Length of the supplied boolean leaf slice.
        bit_count: usize,
    },
    /// Integer overflow occurred while counting nodes or depth.
    CountOverflow,
    /// Formatting failed while emitting Rust source code for a gate or policy.
    CodegenFormat,
    /// Expanding a shared DAG exceeded the configured serialized or generated expansion limit.
    ExpansionLimitExceeded {
        /// Actual expanded element count encountered.
        count: u32,
        /// Configured maximum expanded element count.
        max_expanded: u32,
    },
    /// An internal state-machine invariant failed unexpectedly.
    InternalInvariant,
}

impl fmt::Display for GateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyArena => formatter.write_str("gate arena cannot be empty"),
            Self::NodeLimitExceeded { count, max_nodes } => {
                write!(
                    formatter,
                    "gate arena node count {count} exceeds limit {max_nodes}"
                )
            }
            Self::RuleLimitExceeded { count, max_rules } => {
                write!(
                    formatter,
                    "policy rule count {count} exceeds limit {max_rules}"
                )
            }
            Self::DepthLimitExceeded { depth, max_depth } => {
                write!(
                    formatter,
                    "gate arena depth {depth} exceeds limit {max_depth}"
                )
            }
            Self::InvalidChildIndex { node_index, child_index } => {
                write!(
                    formatter,
                    "gate node {node_index} references non-preceding child {child_index}"
                )
            }
            Self::InvalidRootIndex { root_index, node_count } => {
                write!(
                    formatter,
                    "gate root index {root_index} is out of bounds for {node_count} nodes"
                )
            }
            Self::StackCapacityExceeded { required_depth, capacity } => {
                write!(
                    formatter,
                    "evaluation stack capacity {capacity} is smaller than required depth {required_depth}"
                )
            }
            Self::MissingLeafBit { leaf_id, bit_count } => {
                write!(
                    formatter,
                    "const leaf id {leaf_id} is out of bounds for {bit_count} leaf values"
                )
            }
            Self::CountOverflow => formatter.write_str("gate arena count overflowed"),
            Self::CodegenFormat => formatter.write_str("failed to format generated gate source"),
            Self::ExpansionLimitExceeded { count, max_expanded } => {
                write!(
                    formatter,
                    "expanded gate node count {count} exceeds limit {max_expanded}"
                )
            }
            Self::InternalInvariant => {
                formatter.write_str("internal gate evaluator invariant failed")
            }
        }
    }
}

impl Error for GateError {}

/// Identifies whether a [`crate::Policy`] selection matched a rule or fell back explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionSource {
    /// Rule at the given zero-based index matched first.
    Rule(usize),
    /// No rule matched; the mandatory explicit fallback outcome was returned.
    Fallback,
}

/// Internal phase of one iterative evaluation stack frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EvalStage {
    /// Entry visit for a node before its children are evaluated.
    Enter,
    /// Unary `Not` waiting for its child result.
    ApplyNot,
    /// Binary operator waiting for its left operand result.
    AfterLeft {
        /// Right operand index to visit unless short-circuited.
        right: NodeIndex,
    },
    /// Binary operator waiting for its right operand result.
    AfterRight {
        /// Previously computed left operand value.
        left_value: bool,
    },
}

/// Caller-allocatable iterative evaluation frame for zero-heap scratch evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvalFrame {
    /// Node index owned by this stack frame.
    pub(crate) node_index: NodeIndex,
    /// Current state-machine stage of this frame.
    pub(crate) stage: EvalStage,
}

impl EvalFrame {
    /// Empty placeholder frame used to initialize fixed caller scratch arrays.
    pub const EMPTY: Self = Self { node_index: NodeIndex::new(0), stage: EvalStage::Enter };
}

/// Classification of one recorded node event in an evaluation trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceEventKind {
    /// The node was evaluated normally.
    Evaluated,
    /// The node produced a short-circuited result and skipped its right operand.
    ShortCircuited,
}

/// One node-level diagnostic record emitted to a [`crate::TraceSink`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceEvent {
    /// Arena index of the node that produced this event.
    pub node_index: NodeIndex,
    /// Boolean result produced at this node.
    pub outcome: bool,
    /// Whether this node evaluated normally or short-circuited its right child.
    pub kind: TraceEventKind,
}
