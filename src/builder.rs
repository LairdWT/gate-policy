//! Ergonomic arena builder with 11 boolean operators and balanced `all`/`any` folding.

use alloc::vec::Vec;

use crate::arena::OwnedGate;
use crate::models::{GateError, GateNode, NodeIndex, ValidationLimits};

/// Selects the binary operator and nullary identity used by balanced folding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FoldOperator {
    /// Logical conjunction (`and`) with `true` nullary identity.
    Conjunction,
    /// Logical disjunction (`or`) with `false` nullary identity.
    Disjunction,
}

/// Incremental builder for constructing validated [`OwnedGate`] arenas.
#[derive(Clone, Debug)]
pub struct GateBuilder<P> {
    /// Accumulated topological nodes.
    nodes: Vec<GateNode<P>>,
    /// Validation limits enforced at build time.
    limits: ValidationLimits,
}

impl<P> Default for GateBuilder<P> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P> GateBuilder<P> {
    /// Creates a new builder with [`ValidationLimits::DEFAULT`].
    ///
    /// # Returns
    ///
    /// An empty [`GateBuilder`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { nodes: Vec::new(), limits: ValidationLimits::DEFAULT }
    }

    /// Creates a new builder with explicit [`ValidationLimits`].
    ///
    /// # Parameters
    ///
    /// - `limits`: maximum depth and node count enforced during construction.
    ///
    /// # Returns
    ///
    /// An empty [`GateBuilder`] configured with `limits`.
    #[inline]
    #[must_use]
    pub const fn with_limits(limits: ValidationLimits) -> Self {
        Self { nodes: Vec::new(), limits }
    }

    /// Pushes a constant `true` node and returns its index.
    ///
    /// # Returns
    ///
    /// The [`NodeIndex`] of the inserted [`GateNode::True`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError::NodeLimitExceeded`] if adding the node exceeds `max_nodes`.
    pub fn constant_true(&mut self) -> Result<NodeIndex, GateError> {
        self.push_node(GateNode::True)
    }

    /// Pushes a constant `false` node and returns its index.
    ///
    /// # Returns
    ///
    /// The [`NodeIndex`] of the inserted [`GateNode::False`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError::NodeLimitExceeded`] if adding the node exceeds `max_nodes`.
    pub fn constant_false(&mut self) -> Result<NodeIndex, GateError> {
        self.push_node(GateNode::False)
    }

    /// Pushes a symbolic leaf node and returns its index.
    ///
    /// # Parameters
    ///
    /// - `leaf`: domain predicate value stored at this leaf.
    ///
    /// # Returns
    ///
    /// The [`NodeIndex`] of the inserted [`GateNode::Leaf`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError::NodeLimitExceeded`] if adding the node exceeds `max_nodes`.
    pub fn leaf(&mut self, leaf: P) -> Result<NodeIndex, GateError> {
        self.push_node(GateNode::Leaf(leaf))
    }

    /// Pushes a logical negation node (`!child`).
    ///
    /// # Parameters
    ///
    /// - `child`: existing [`NodeIndex`] inside this builder.
    ///
    /// # Returns
    ///
    /// The [`NodeIndex`] of the inserted [`GateNode::Not`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if `child` is invalid or `max_nodes` is exceeded.
    pub fn not(&mut self, child: NodeIndex) -> Result<NodeIndex, GateError> {
        self.check_child(child)?;
        self.push_node(GateNode::Not(child))
    }

    /// Pushes a binary conjunction node (`left && right`).
    ///
    /// # Parameters
    ///
    /// - `left`: left operand [`NodeIndex`].
    /// - `right`: right operand [`NodeIndex`].
    ///
    /// # Returns
    ///
    /// The [`NodeIndex`] of the inserted [`GateNode::And`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if an operand is invalid or `max_nodes` is exceeded.
    pub fn and(&mut self, left: NodeIndex, right: NodeIndex) -> Result<NodeIndex, GateError> {
        self.push_binary(left, right, GateNode::And(left, right))
    }

    /// Pushes a binary disjunction node (`left || right`).
    ///
    /// # Parameters
    ///
    /// - `left`: left operand [`NodeIndex`].
    /// - `right`: right operand [`NodeIndex`].
    ///
    /// # Returns
    ///
    /// The [`NodeIndex`] of the inserted [`GateNode::Or`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if an operand is invalid or `max_nodes` is exceeded.
    pub fn or(&mut self, left: NodeIndex, right: NodeIndex) -> Result<NodeIndex, GateError> {
        self.push_binary(left, right, GateNode::Or(left, right))
    }

    /// Pushes a binary exclusive-or node (`left ^ right`).
    ///
    /// # Parameters
    ///
    /// - `left`: left operand [`NodeIndex`].
    /// - `right`: right operand [`NodeIndex`].
    ///
    /// # Returns
    ///
    /// The [`NodeIndex`] of the inserted [`GateNode::Xor`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if an operand is invalid or `max_nodes` is exceeded.
    pub fn xor(&mut self, left: NodeIndex, right: NodeIndex) -> Result<NodeIndex, GateError> {
        self.push_binary(left, right, GateNode::Xor(left, right))
    }

    /// Pushes a binary negated-conjunction node (`!(left && right)`).
    ///
    /// # Parameters
    ///
    /// - `left`: left operand [`NodeIndex`].
    /// - `right`: right operand [`NodeIndex`].
    ///
    /// # Returns
    ///
    /// The [`NodeIndex`] of the inserted [`GateNode::Nand`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if an operand is invalid or `max_nodes` is exceeded.
    pub fn nand(&mut self, left: NodeIndex, right: NodeIndex) -> Result<NodeIndex, GateError> {
        self.push_binary(left, right, GateNode::Nand(left, right))
    }

    /// Pushes a binary negated-disjunction node (`!(left || right)`).
    ///
    /// # Parameters
    ///
    /// - `left`: left operand [`NodeIndex`].
    /// - `right`: right operand [`NodeIndex`].
    ///
    /// # Returns
    ///
    /// The [`NodeIndex`] of the inserted [`GateNode::Nor`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if an operand is invalid or `max_nodes` is exceeded.
    pub fn nor(&mut self, left: NodeIndex, right: NodeIndex) -> Result<NodeIndex, GateError> {
        self.push_binary(left, right, GateNode::Nor(left, right))
    }

    /// Pushes a binary material-implication node (`!left || right`).
    ///
    /// # Parameters
    ///
    /// - `antecedent`: left operand [`NodeIndex`].
    /// - `consequent`: right operand [`NodeIndex`].
    ///
    /// # Returns
    ///
    /// The [`NodeIndex`] of the inserted [`GateNode::Implies`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if an operand is invalid or `max_nodes` is exceeded.
    pub fn implies(
        &mut self,
        antecedent: NodeIndex,
        consequent: NodeIndex,
    ) -> Result<NodeIndex, GateError> {
        self.push_binary(
            antecedent,
            consequent,
            GateNode::Implies(antecedent, consequent),
        )
    }

    /// Pushes a binary biconditional node (`left == right`).
    ///
    /// # Parameters
    ///
    /// - `left`: left operand [`NodeIndex`].
    /// - `right`: right operand [`NodeIndex`].
    ///
    /// # Returns
    ///
    /// The [`NodeIndex`] of the inserted [`GateNode::Xnor`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if an operand is invalid or `max_nodes` is exceeded.
    pub fn xnor(&mut self, left: NodeIndex, right: NodeIndex) -> Result<NodeIndex, GateError> {
        self.push_binary(left, right, GateNode::Xnor(left, right))
    }

    /// Folds `operands` into a balanced binary conjunction tree (`O(log N)` depth).
    ///
    /// An empty `operands` slice produces [`GateNode::True`] (nullary conjunction identity).
    ///
    /// # Parameters
    ///
    /// - `operands`: slice of existing [`NodeIndex`] values to conjoin left-to-right.
    ///
    /// # Returns
    ///
    /// The root [`NodeIndex`] of the balanced conjunction tree.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if any operand is invalid or `max_nodes` is exceeded.
    pub fn all(&mut self, operands: &[NodeIndex]) -> Result<NodeIndex, GateError> {
        self.fold_balanced(operands, FoldOperator::Conjunction)
    }

    /// Folds `operands` into a balanced binary disjunction tree (`O(log N)` depth).
    ///
    /// An empty `operands` slice produces [`GateNode::False`] (nullary disjunction identity).
    ///
    /// # Parameters
    ///
    /// - `operands`: slice of existing [`NodeIndex`] values to disjoin left-to-right.
    ///
    /// # Returns
    ///
    /// The root [`NodeIndex`] of the balanced disjunction tree.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if any operand is invalid or `max_nodes` is exceeded.
    pub fn any(&mut self, operands: &[NodeIndex]) -> Result<NodeIndex, GateError> {
        self.fold_balanced(operands, FoldOperator::Disjunction)
    }

    /// Finalizes the arena rooted at `root`, validating depth and topological order.
    ///
    /// # Parameters
    ///
    /// - `root`: [`NodeIndex`] chosen as the root of the resulting [`OwnedGate`].
    ///
    /// # Returns
    ///
    /// A validated [`OwnedGate`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if validation fails.
    pub fn build(self, root: NodeIndex) -> Result<OwnedGate<P>, GateError> {
        OwnedGate::from_parts(self.nodes, root, self.limits)
    }

    /// Returns the backing node vector and validation limits for shared-arena builders.
    #[inline]
    pub(crate) fn into_parts(self) -> (Vec<GateNode<P>>, ValidationLimits) {
        (self.nodes, self.limits)
    }

    /// Converts the current node count to `u32`, failing on overflow.
    fn node_count_u32(&self) -> Result<u32, GateError> {
        match u32::try_from(self.nodes.len()) {
            Ok(length) => Ok(length),
            Err(_error) => Err(GateError::CountOverflow),
        }
    }

    /// Checks node-count bounds and appends `node`, returning its new [`NodeIndex`].
    fn push_node(&mut self, node: GateNode<P>) -> Result<NodeIndex, GateError> {
        let current_len: u32 = self.node_count_u32()?;
        if current_len >= self.limits.max_nodes {
            return Err(GateError::NodeLimitExceeded {
                count: current_len.saturating_add(1),
                max_nodes: self.limits.max_nodes,
            });
        }
        self.nodes.push(node);
        Ok(NodeIndex::new(current_len))
    }

    /// Validates that `child` refers to a previously pushed node in this builder.
    fn check_child(&self, child: NodeIndex) -> Result<(), GateError> {
        let current_len: u32 = self.node_count_u32()?;
        if child.get() >= current_len {
            return Err(GateError::InvalidChildIndex {
                node_index: current_len,
                child_index: child.get(),
            });
        }
        Ok(())
    }

    /// Validates both operands and pushes a binary operator node.
    fn push_binary(
        &mut self,
        left: NodeIndex,
        right: NodeIndex,
        node: GateNode<P>,
    ) -> Result<NodeIndex, GateError> {
        self.check_child(left)?;
        self.check_child(right)?;
        self.push_node(node)
    }

    /// Iteratively folds `operands` left-to-right into a balanced binary tree.
    fn fold_balanced(
        &mut self,
        operands: &[NodeIndex],
        operator: FoldOperator,
    ) -> Result<NodeIndex, GateError> {
        let Some(first_operand): Option<&NodeIndex> = operands.first() else {
            return match operator {
                FoldOperator::Conjunction => self.constant_true(),
                FoldOperator::Disjunction => self.constant_false(),
            };
        };
        if operands.len() == 1 {
            self.check_child(*first_operand)?;
            return Ok(*first_operand);
        }
        for operand in operands.iter().copied() {
            self.check_child(operand)?;
        }
        let mut current_round: Vec<NodeIndex> = Vec::with_capacity(operands.len());
        current_round.extend_from_slice(operands);
        while current_round.len() > 1 {
            let next_capacity: usize = current_round.len().div_ceil(2);
            let mut next_round: Vec<NodeIndex> = Vec::with_capacity(next_capacity);
            let mut pair_chunks: core::slice::ChunksExact<'_, NodeIndex> =
                current_round.chunks_exact(2);
            for pair in &mut pair_chunks {
                let Some(left_ref): Option<&NodeIndex> = pair.first() else {
                    return Err(GateError::CountOverflow);
                };
                let Some(right_ref): Option<&NodeIndex> = pair.get(1) else {
                    return Err(GateError::CountOverflow);
                };
                let combined: NodeIndex = match operator {
                    FoldOperator::Conjunction => self.and(*left_ref, *right_ref)?,
                    FoldOperator::Disjunction => self.or(*left_ref, *right_ref)?,
                };
                next_round.push(combined);
            }
            next_round.extend_from_slice(pair_chunks.remainder());
            current_round = next_round;
        }
        let Some(root_ref): Option<&NodeIndex> = current_round.first() else {
            return Err(GateError::EmptyArena);
        };
        Ok(*root_ref)
    }
}
