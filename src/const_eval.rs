//! Compile-time (`const fn`) arena validation and indexed `LeafId` evaluation on stable Rust 1.95.0.

use crate::arena::{ConstGate, GateRef};
use crate::models::{
    EvalFrame, EvalStage, GateError, GateNode, HARD_STACK_CAP, LeafId, NodeIndex, ValidationLimits,
};

/// Compile-time `u16` conversion of `HARD_STACK_CAP` without `as` casts.
const HARD_STACK_CAP_U16: u16 = hard_stack_cap_u16();

/// Converts `HARD_STACK_CAP` to `u16` in `const` context without `as` or traits.
const fn hard_stack_cap_u16() -> u16 {
    let mut remaining: usize = HARD_STACK_CAP;
    let mut result: u16 = 0;
    while remaining > 0 {
        remaining = match remaining.checked_sub(1) {
            Some(next_remaining) => next_remaining,
            None => break,
        };
        result = match result.checked_add(1) {
            Some(next_result) => next_result,
            None => return u16::MAX,
        };
    }
    result
}

/// Reads an immutable element at `target` from a slice in `const` context without indexing.
const fn get_by_u32<Item>(mut remaining: &[Item], target: u32) -> Option<&Item> {
    let mut current: u32 = 0;
    while let Some((first, tail)) = remaining.split_first() {
        if current == target {
            return Some(first);
        }
        current = match current.checked_add(1) {
            Some(next_index) => next_index,
            None => return None,
        };
        remaining = tail;
    }
    None
}

/// Reads a boolean leaf value at `target` from a slice in `const` context without indexing.
const fn get_bool_by_u16(mut remaining: &[bool], target: u16) -> Option<bool> {
    let mut current: u16 = 0;
    while let Some((first, tail)) = remaining.split_first() {
        if current == target {
            return Some(*first);
        }
        current = match current.checked_add(1) {
            Some(next_index) => next_index,
            None => return None,
        };
        remaining = tail;
    }
    None
}

/// Returns a mutable reference to `items` at `target` in `const` context without indexing.
const fn get_mut_by_usize<Item>(items: &mut [Item], target: usize) -> Option<&mut Item> {
    match items.split_at_mut_checked(target) {
        Some((_, suffix)) => match suffix.split_first_mut() {
            Some((item, _)) => Some(item),
            None => None,
        },
        None => None,
    }
}

/// Checks that `child` strictly precedes `node_index` in topological order.
const fn check_child_index(node_index: u32, child: NodeIndex) -> Result<(), GateError> {
    if child.get() >= node_index {
        return Err(GateError::InvalidChildIndex { node_index, child_index: child.get() });
    }
    Ok(())
}

/// Validates all child indices referenced by one `GateNode` at `node_index`.
const fn validate_node_children<Payload>(
    node_index: u32,
    node: &GateNode<Payload>,
) -> Result<(), GateError> {
    match node {
        GateNode::True | GateNode::False | GateNode::Leaf(_) => Ok(()),
        GateNode::Not(child) => check_child_index(node_index, *child),
        GateNode::And(left, right)
        | GateNode::Or(left, right)
        | GateNode::Xor(left, right)
        | GateNode::Nand(left, right)
        | GateNode::Nor(left, right)
        | GateNode::Implies(left, right)
        | GateNode::Xnor(left, right) => {
            if let Err(error) = check_child_index(node_index, *left) {
                return Err(error);
            }
            check_child_index(node_index, *right)
        }
    }
}

/// Validates non-emptiness, topological child ordering, node count limit, and root bounds.
const fn validate_topology<Payload>(
    nodes: &[GateNode<Payload>],
    root: NodeIndex,
    limits: ValidationLimits,
) -> Result<(), GateError> {
    if nodes.is_empty() {
        return Err(GateError::EmptyArena);
    }
    let mut node_count: u32 = 0;
    let mut remaining: &[GateNode<Payload>] = nodes;
    while let Some((node, tail)) = remaining.split_first() {
        if let Err(error) = validate_node_children(node_count, node) {
            return Err(error);
        }
        node_count = match node_count.checked_add(1) {
            Some(next_count) => next_count,
            None => return Err(GateError::CountOverflow),
        };
        remaining = tail;
    }
    if node_count > limits.max_nodes {
        return Err(GateError::NodeLimitExceeded {
            count: node_count,
            max_nodes: limits.max_nodes,
        });
    }
    if root.get() >= node_count {
        return Err(GateError::InvalidRootIndex { root_index: root.get(), node_count });
    }
    Ok(())
}

/// Checks depth against configured `max_depth` and fixed `HARD_STACK_CAP`.
const fn check_depth_bounds(depth: u16, max_depth: u16) -> Result<(), GateError> {
    if depth > max_depth {
        return Err(GateError::DepthLimitExceeded { depth, max_depth });
    }
    if depth > HARD_STACK_CAP_U16 {
        return Err(GateError::StackCapacityExceeded {
            required_depth: depth,
            capacity: HARD_STACK_CAP_U16,
        });
    }
    Ok(())
}

/// Pushes one `(node_index, depth)` frame onto the fixed depth-measurement stack.
const fn push_depth_frame(
    stack: &mut [(NodeIndex, u16)],
    stack_len: &mut usize,
    node_index: NodeIndex,
    depth: u16,
    max_depth: u16,
) -> Result<(), GateError> {
    if let Err(error) = check_depth_bounds(depth, max_depth) {
        return Err(error);
    }
    let write_index: usize = *stack_len;
    let slot: &mut (NodeIndex, u16) = match get_mut_by_usize(stack, write_index) {
        Some(slot_ref) => slot_ref,
        None => {
            return Err(GateError::StackCapacityExceeded {
                required_depth: depth,
                capacity: HARD_STACK_CAP_U16,
            });
        }
    };
    *slot = (node_index, depth);
    *stack_len = match write_index.checked_add(1) {
        Some(next_len) => next_len,
        None => return Err(GateError::CountOverflow),
    };
    Ok(())
}

/// Pushes children of `node` onto the fixed depth-measurement stack at `parent_depth + 1`.
const fn push_node_children<Payload>(
    stack: &mut [(NodeIndex, u16)],
    stack_len: &mut usize,
    node: &GateNode<Payload>,
    parent_depth: u16,
    max_depth: u16,
) -> Result<(), GateError> {
    match node {
        GateNode::True | GateNode::False | GateNode::Leaf(_) => Ok(()),
        GateNode::Not(child) => {
            let next_depth: u16 = match parent_depth.checked_add(1) {
                Some(value) => value,
                None => return Err(GateError::CountOverflow),
            };
            push_depth_frame(stack, stack_len, *child, next_depth, max_depth)
        }
        GateNode::And(left, right)
        | GateNode::Or(left, right)
        | GateNode::Xor(left, right)
        | GateNode::Nand(left, right)
        | GateNode::Nor(left, right)
        | GateNode::Implies(left, right)
        | GateNode::Xnor(left, right) => {
            let next_depth: u16 = match parent_depth.checked_add(1) {
                Some(value) => value,
                None => return Err(GateError::CountOverflow),
            };
            if let Err(error) = push_depth_frame(stack, stack_len, *right, next_depth, max_depth) {
                return Err(error);
            }
            if left.get() != right.get() {
                return push_depth_frame(stack, stack_len, *left, next_depth, max_depth);
            }
            Ok(())
        }
    }
}

/// Computes exact tree depth from `root` iteratively on a fixed-capacity stack.
const fn measure_depth_from_root<Payload>(
    nodes: &[GateNode<Payload>],
    root: NodeIndex,
    limits: ValidationLimits,
) -> Result<u16, GateError> {
    let mut stack: [(NodeIndex, u16); HARD_STACK_CAP] = [(NodeIndex::new(0), 0); HARD_STACK_CAP];
    let mut stack_len: usize = 0;
    if let Err(error) = push_depth_frame(&mut stack, &mut stack_len, root, 1, limits.max_depth) {
        return Err(error);
    }
    let mut max_seen: u16 = 1;
    while stack_len > 0 {
        let pop_index: usize = match stack_len.checked_sub(1) {
            Some(index) => index,
            None => break,
        };
        stack_len = pop_index;
        let frame: (NodeIndex, u16) = match get_mut_by_usize(&mut stack, pop_index) {
            Some(slot_ref) => *slot_ref,
            None => return Err(GateError::CountOverflow),
        };
        let node_index: NodeIndex = frame.0;
        let depth: u16 = frame.1;
        if depth > max_seen {
            max_seen = depth;
        }
        let node: &GateNode<Payload> = match get_by_u32(nodes, node_index.get()) {
            Some(found) => found,
            None => return Err(GateError::CountOverflow),
        };
        if let Err(error) =
            push_node_children(&mut stack, &mut stack_len, node, depth, limits.max_depth)
        {
            return Err(error);
        }
    }
    Ok(max_seen)
}

/// Returns the short-circuited boolean outcome for a binary node given `left_value`, if any.
const fn short_circuit_left(node: &GateNode<LeafId>, left_value: bool) -> Option<bool> {
    match (node, left_value) {
        (GateNode::And(_, _), false) | (GateNode::Nor(_, _), true) => Some(false),
        (GateNode::Or(_, _), true) | (GateNode::Nand(_, _) | GateNode::Implies(_, _), false) => {
            Some(true)
        }
        (
            GateNode::And(_, _)
            | GateNode::Or(_, _)
            | GateNode::Nand(_, _)
            | GateNode::Nor(_, _)
            | GateNode::Implies(_, _)
            | GateNode::True
            | GateNode::False
            | GateNode::Leaf(_)
            | GateNode::Not(_)
            | GateNode::Xor(_, _)
            | GateNode::Xnor(_, _),
            true | false,
        ) => None,
    }
}

/// Evaluates a binary gate node from both operand boolean values.
const fn eval_binary_op(
    node: &GateNode<LeafId>,
    left_value: bool,
    right_value: bool,
) -> Result<bool, GateError> {
    match node {
        GateNode::And(_, _) => Ok(left_value && right_value),
        GateNode::Or(_, _) => Ok(left_value || right_value),
        GateNode::Xor(_, _) => Ok(left_value != right_value),
        GateNode::Nand(_, _) => Ok(!(left_value && right_value)),
        GateNode::Nor(_, _) => Ok(!(left_value || right_value)),
        GateNode::Implies(_, _) => Ok(!left_value || right_value),
        GateNode::Xnor(_, _) => Ok(left_value == right_value),
        GateNode::True | GateNode::False | GateNode::Leaf(_) | GateNode::Not(_) => {
            Err(GateError::CountOverflow)
        }
    }
}

/// Fixed-stack state machine for `const` short-circuit evaluation over `LeafId` nodes.
struct ConstEvalMachine {
    /// Fixed scratch frame buffer bounded by `HARD_STACK_CAP`.
    scratch: [EvalFrame; HARD_STACK_CAP],
    /// Current number of active stack frames.
    stack_len: usize,
    /// Boolean result produced by the most recently popped child frame.
    last_result: Option<bool>,
    /// Validated depth of the gate arena being evaluated.
    validated_depth: u16,
}

impl ConstEvalMachine {
    /// Creates an initialized evaluation machine starting at `root`.
    const fn new(root: NodeIndex, validated_depth: u16) -> Result<Self, GateError> {
        let mut machine: Self = Self {
            scratch: [EvalFrame::EMPTY; HARD_STACK_CAP],
            stack_len: 0,
            last_result: None,
            validated_depth,
        };
        if let Err(error) = machine.push(root) {
            return Err(error);
        }
        Ok(machine)
    }

    /// Pushes a new frame in `EvalStage::Enter` onto the scratch stack.
    const fn push(&mut self, node_index: NodeIndex) -> Result<(), GateError> {
        let write_index: usize = self.stack_len;
        let slot: &mut EvalFrame = match get_mut_by_usize(&mut self.scratch, write_index) {
            Some(slot_ref) => slot_ref,
            None => {
                return Err(GateError::StackCapacityExceeded {
                    required_depth: self.validated_depth,
                    capacity: HARD_STACK_CAP_U16,
                });
            }
        };
        *slot = EvalFrame { node_index, stage: EvalStage::Enter };
        self.stack_len = match write_index.checked_add(1) {
            Some(next_len) => next_len,
            None => return Err(GateError::CountOverflow),
        };
        Ok(())
    }

    /// Records `outcome` and shrinks the stack to `top_index`.
    const fn pop_with_result(&mut self, top_index: usize, outcome: bool) {
        self.last_result = Some(outcome);
        self.stack_len = top_index;
    }

    /// Updates the stage of the frame at `target`.
    const fn set_stage(&mut self, target: usize, stage: EvalStage) -> Result<(), GateError> {
        let slot: &mut EvalFrame = match get_mut_by_usize(&mut self.scratch, target) {
            Some(slot_ref) => slot_ref,
            None => return Err(GateError::CountOverflow),
        };
        slot.stage = stage;
        Ok(())
    }

    /// Advances an `EvalStage::Enter` frame by resolving leaves or pushing its first child.
    const fn step_enter(
        &mut self,
        nodes: &[GateNode<LeafId>],
        leaf_values: &[bool],
        top_index: usize,
        node_index: NodeIndex,
    ) -> Result<(), GateError> {
        let node: &GateNode<LeafId> = match get_by_u32(nodes, node_index.get()) {
            Some(found) => found,
            None => return Err(GateError::CountOverflow),
        };
        match *node {
            GateNode::True => {
                self.pop_with_result(top_index, true);
                Ok(())
            }
            GateNode::False => {
                self.pop_with_result(top_index, false);
                Ok(())
            }
            GateNode::Leaf(leaf) => match get_bool_by_u16(leaf_values, leaf.get()) {
                Some(bit) => {
                    self.pop_with_result(top_index, bit);
                    Ok(())
                }
                None => Err(GateError::MissingLeafBit {
                    leaf_id: leaf.get(),
                    bit_count: leaf_values.len(),
                }),
            },
            GateNode::Not(child) => {
                if let Err(error) = self.set_stage(top_index, EvalStage::ApplyNot) {
                    return Err(error);
                }
                self.push(child)
            }
            GateNode::And(left, right)
            | GateNode::Or(left, right)
            | GateNode::Xor(left, right)
            | GateNode::Nand(left, right)
            | GateNode::Nor(left, right)
            | GateNode::Implies(left, right)
            | GateNode::Xnor(left, right) => {
                if let Err(error) = self.set_stage(top_index, EvalStage::AfterLeft { right }) {
                    return Err(error);
                }
                self.push(left)
            }
        }
    }

    /// Advances an `EvalStage::AfterLeft` frame, short-circuiting or pushing `right`.
    const fn step_after_left(
        &mut self,
        nodes: &[GateNode<LeafId>],
        top_index: usize,
        node_index: NodeIndex,
        right: NodeIndex,
    ) -> Result<(), GateError> {
        let left_value: bool = match self.last_result {
            Some(value) => value,
            None => return Err(GateError::CountOverflow),
        };
        let node: &GateNode<LeafId> = match get_by_u32(nodes, node_index.get()) {
            Some(found) => found,
            None => return Err(GateError::CountOverflow),
        };
        match short_circuit_left(node, left_value) {
            Some(outcome) => {
                self.pop_with_result(top_index, outcome);
                Ok(())
            }
            None => {
                self.last_result = None;
                if let Err(error) = self.set_stage(top_index, EvalStage::AfterRight { left_value })
                {
                    return Err(error);
                }
                self.push(right)
            }
        }
    }

    /// Advances an `EvalStage::AfterRight` frame by combining `left_value` and `last_result`.
    const fn step_after_right(
        &mut self,
        nodes: &[GateNode<LeafId>],
        top_index: usize,
        node_index: NodeIndex,
        left_value: bool,
    ) -> Result<(), GateError> {
        let right_value: bool = match self.last_result {
            Some(value) => value,
            None => return Err(GateError::CountOverflow),
        };
        let node: &GateNode<LeafId> = match get_by_u32(nodes, node_index.get()) {
            Some(found) => found,
            None => return Err(GateError::CountOverflow),
        };
        let outcome: bool = match eval_binary_op(node, left_value, right_value) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        self.pop_with_result(top_index, outcome);
        Ok(())
    }

    /// Runs the iterative state machine until the root node completes or an error occurs.
    const fn run(
        &mut self,
        nodes: &[GateNode<LeafId>],
        leaf_values: &[bool],
    ) -> Result<bool, GateError> {
        while self.stack_len > 0 {
            let top_index: usize = match self.stack_len.checked_sub(1) {
                Some(index) => index,
                None => break,
            };
            let frame: EvalFrame = match get_mut_by_usize(&mut self.scratch, top_index) {
                Some(slot_ref) => *slot_ref,
                None => return Err(GateError::CountOverflow),
            };
            let step_result: Result<(), GateError> = match frame.stage {
                EvalStage::Enter => {
                    self.step_enter(nodes, leaf_values, top_index, frame.node_index)
                }
                EvalStage::ApplyNot => match self.last_result {
                    Some(child_value) => {
                        self.pop_with_result(top_index, !child_value);
                        Ok(())
                    }
                    None => Err(GateError::CountOverflow),
                },
                EvalStage::AfterLeft { right } => {
                    self.step_after_left(nodes, top_index, frame.node_index, right)
                }
                EvalStage::AfterRight { left_value } => {
                    self.step_after_right(nodes, top_index, frame.node_index, left_value)
                }
            };
            if let Err(error) = step_result {
                return Err(error);
            }
        }
        match self.last_result {
            Some(outcome) => Ok(outcome),
            None => Err(GateError::CountOverflow),
        }
    }
}

/// Validates a node slice in a `const` context without recursion, indexing, or `unsafe`.
///
/// # Parameters
///
/// - `nodes`: contiguous slice of topological [`GateNode`] entries.
/// - `root`: index of the root node inside `nodes`.
/// - `limits`: structural depth and node-count bounds.
///
/// # Returns
///
/// The validated tree depth (`>= 1`) when all topological and bound invariants hold.
///
/// # Errors
///
/// Returns [`GateError`] if `nodes` is empty, exceeds `limits`, has a non-preceding
/// child index, or has an out-of-bounds `root`.
pub const fn validate_nodes_const<P>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
    limits: ValidationLimits,
) -> Result<u16, GateError> {
    if let Err(error) = validate_topology(nodes, root, limits) {
        return Err(error);
    }
    measure_depth_from_root(nodes, root, limits)
}

/// Evaluates a validated `LeafId` node slice in a `const` context against `leaf_values`.
///
/// # Parameters
///
/// - `nodes`: validated topological slice of [`GateNode<LeafId>`].
/// - `root`: index of the root node inside `nodes`.
/// - `leaf_values`: boolean truth table indexed by [`LeafId`].
///
/// # Returns
///
/// `Ok(bool)` with the short-circuited boolean result.
///
/// # Errors
///
/// Returns [`GateError`] if any `LeafId` exceeds `leaf_values.len()` or validation fails.
pub const fn evaluate_const_nodes(
    nodes: &[GateNode<LeafId>],
    root: NodeIndex,
    leaf_values: &[bool],
) -> Result<bool, GateError> {
    let validated_depth: u16 = match validate_nodes_const(nodes, root, ValidationLimits::DEFAULT) {
        Ok(depth) => depth,
        Err(error) => return Err(error),
    };
    let mut machine: ConstEvalMachine = match ConstEvalMachine::new(root, validated_depth) {
        Ok(initialized) => initialized,
        Err(error) => return Err(error),
    };
    machine.run(nodes, leaf_values)
}

impl<'nodes, P> GateRef<'nodes, P> {
    /// Validates `nodes` at compile time and returns a [`GateRef`].
    ///
    /// # Parameters
    ///
    /// - `nodes`: borrowed topological slice of [`GateNode`] entries.
    /// - `root`: index of the root node inside `nodes`.
    /// - `limits`: structural depth and node-count bounds.
    ///
    /// # Returns
    ///
    /// A validated [`GateRef`] usable in `const` and `static` items.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if validation fails.
    pub const fn from_slice_const(
        nodes: &'nodes [GateNode<P>],
        root: NodeIndex,
        limits: ValidationLimits,
    ) -> Result<Self, GateError> {
        match validate_nodes_const(nodes, root, limits) {
            Ok(depth) => Ok(Self::from_validated_unchecked(nodes, root, depth)),
            Err(error) => Err(error),
        }
    }

    /// Returns the underlying validated node slice in a `const` context.
    ///
    /// # Returns
    ///
    /// Borrowed slice of all [`GateNode`] entries in topological order.
    #[inline]
    #[must_use]
    pub const fn as_const_slice(&self) -> &'nodes [GateNode<P>] {
        self.nodes
    }
}

impl<P: Copy, const N: usize> ConstGate<P, N> {
    /// Validates a fixed-size node array at compile time and returns a [`ConstGate`].
    ///
    /// # Parameters
    ///
    /// - `nodes`: fixed-size topological array of [`GateNode`] entries.
    /// - `root`: index of the root node inside `nodes`.
    /// - `limits`: structural depth and node-count bounds.
    ///
    /// # Returns
    ///
    /// A validated [`ConstGate`] usable in `const` and `static` items.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if validation fails.
    pub const fn from_array_const(
        nodes: [GateNode<P>; N],
        root: NodeIndex,
        limits: ValidationLimits,
    ) -> Result<Self, GateError> {
        match validate_nodes_const(&nodes, root, limits) {
            Ok(depth) => Ok(Self::from_validated_unchecked(nodes, root, depth)),
            Err(error) => Err(error),
        }
    }
}

impl GateRef<'_, LeafId> {
    /// Evaluates this `LeafId` gate in a `const` context against `leaf_values`.
    ///
    /// # Parameters
    ///
    /// - `leaf_values`: boolean slice indexed by [`LeafId`].
    ///
    /// # Returns
    ///
    /// `Ok(bool)` with the evaluated boolean result.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::MissingLeafBit`] if a referenced [`LeafId`] is out of bounds.
    pub const fn evaluate_const(&self, leaf_values: &[bool]) -> Result<bool, GateError> {
        evaluate_const_nodes(self.nodes, self.root, leaf_values)
    }
}

impl<const N: usize> ConstGate<LeafId, N> {
    /// Evaluates this fixed-array `LeafId` gate in a `const` context against `leaf_values`.
    ///
    /// # Parameters
    ///
    /// - `leaf_values`: boolean slice indexed by [`LeafId`].
    ///
    /// # Returns
    ///
    /// `Ok(bool)` with the evaluated boolean result.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::MissingLeafBit`] if a referenced [`LeafId`] is out of bounds.
    pub const fn evaluate_const(&self, leaf_values: &[bool]) -> Result<bool, GateError> {
        evaluate_const_nodes(&self.nodes, self.root, leaf_values)
    }
}
