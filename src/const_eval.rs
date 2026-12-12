//! Compile-time (`const fn`) arena validation and indexed `LeafId` evaluation on stable Rust 1.95.0.

use crate::arena::{ConstGate, GateRef};
use crate::models::{
    CONST_VALIDATION_CAP, EvalFrame, EvalStage, GateError, GateNode, HARD_STACK_CAP, LeafId,
    NodeIndex, PolicyRule, SelectionSource, ValidationLimits,
};
use crate::policy::{ConstPolicy, PolicyRef};

/// Compile-time `u32` conversion of [`CONST_VALIDATION_CAP`] without `as` casts.
const CONST_VALIDATION_CAP_U32: u32 = match usize_to_u32_const(CONST_VALIDATION_CAP) {
    Some(capacity) => capacity,
    None => u32::MAX,
};

/// Compile-time `u16` conversion of `HARD_STACK_CAP` without `as` casts.
const HARD_STACK_CAP_U16: u16 = usize_to_u16_saturating_const(HARD_STACK_CAP);

/// Converts `usize` to `u16` in `const` context, saturating at `u16::MAX` without `as` casts.
const fn usize_to_u16_saturating_const(mut remaining: usize) -> u16 {
    let mut result: u16 = 0;
    let mut bit: u32 = 0;
    while remaining > 0 {
        if bit >= 16 {
            return u16::MAX;
        }
        if (remaining & 1) != 0 {
            let bit_power: u16 = match 1_u16.checked_shl(bit) {
                Some(power) => power,
                None => return u16::MAX,
            };
            result = match result.checked_add(bit_power) {
                Some(next_result) => next_result,
                None => return u16::MAX,
            };
        }
        remaining = match remaining.checked_shr(1) {
            Some(shifted) => shifted,
            None => return u16::MAX,
        };
        if remaining > 0 {
            bit = match bit.checked_add(1) {
                Some(next_bit) => next_bit,
                None => return u16::MAX,
            };
        }
    }
    result
}

/// Converts `usize` to `u32` in `const` context without `as` casts.
const fn usize_to_u32_const(mut remaining: usize) -> Option<u32> {
    let mut result: u32 = 0;
    let mut bit: u32 = 0;
    while remaining > 0 {
        if bit >= 32 {
            return None;
        }
        if (remaining & 1) != 0 {
            let bit_power: u32 = match 1_u32.checked_shl(bit) {
                Some(power) => power,
                None => return None,
            };
            result = match result.checked_add(bit_power) {
                Some(next_result) => next_result,
                None => return None,
            };
        }
        remaining = match remaining.checked_shr(1) {
            Some(shifted) => shifted,
            None => return None,
        };
        if remaining > 0 {
            bit = match bit.checked_add(1) {
                Some(next_bit) => next_bit,
                None => return None,
            };
        }
    }
    Some(result)
}

/// Converts `u32` to `usize` in `const` context without `as` casts.
const fn u32_to_usize_const(mut remaining: u32) -> Option<usize> {
    let mut result: usize = 0;
    let mut bit: u32 = 0;
    while remaining > 0 {
        if (remaining & 1) != 0 {
            let bit_power: usize = match 1_usize.checked_shl(bit) {
                Some(power) => power,
                None => return None,
            };
            result = match result.checked_add(bit_power) {
                Some(next_result) => next_result,
                None => return None,
            };
        }
        remaining = match remaining.checked_shr(1) {
            Some(shifted) => shifted,
            None => return None,
        };
        if remaining > 0 {
            bit = match bit.checked_add(1) {
                Some(next_bit) => next_bit,
                None => return None,
            };
        }
    }
    Some(result)
}

/// Reads an immutable element at `target` from a slice in `const` context without indexing.
const fn get_by_usize<Item>(items: &[Item], target: usize) -> Option<&Item> {
    match items.split_at_checked(target) {
        Some((_, suffix)) => match suffix.split_first() {
            Some((item, _)) => Some(item),
            None => None,
        },
        None => None,
    }
}

/// Reads an immutable element at `target` from a slice in `const` context without indexing.
const fn get_by_u32<Item>(items: &[Item], target: u32) -> Option<&Item> {
    let target_usize: usize = match u32_to_usize_const(target) {
        Some(index) => index,
        None => return None,
    };
    get_by_usize(items, target_usize)
}

/// Reads a boolean leaf value at `target` from a slice in `const` context without indexing.
const fn get_bool_by_u16(items: &[bool], target: u16) -> Option<bool> {
    let [low_byte, high_byte]: [u8; 2] = target.to_le_bytes();
    let target_u32: u32 = u32::from_le_bytes([low_byte, high_byte, 0, 0]);
    match get_by_u32(items, target_u32) {
        Some(value) => Some(*value),
        None => None,
    }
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

/// Validates topological child ordering and `max_nodes` in `const` context, allowing empty arenas.
const fn validate_topology_only_const<Payload>(
    nodes: &[GateNode<Payload>],
    limits: ValidationLimits,
) -> Result<u32, GateError> {
    let total_nodes: u32 = match usize_to_u32_const(nodes.len()) {
        Some(count) => count,
        None => return Err(GateError::CountOverflow),
    };
    if total_nodes > limits.max_nodes {
        return Err(GateError::NodeLimitExceeded {
            count: total_nodes,
            max_nodes: limits.max_nodes,
        });
    }
    let mut node_index: u32 = 0;
    let mut remaining: &[GateNode<Payload>] = nodes;
    while let Some((node, tail)) = remaining.split_first() {
        if let Err(error) = validate_node_children(node_index, node) {
            return Err(error);
        }
        node_index = match node_index.checked_add(1) {
            Some(next_index) => next_index,
            None => return Err(GateError::CountOverflow),
        };
        remaining = tail;
    }
    Ok(total_nodes)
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
    let node_count: u32 = match validate_topology_only_const(nodes, limits) {
        Ok(count) => count,
        Err(error) => return Err(error),
    };
    if root.get() >= node_count {
        return Err(GateError::InvalidRootIndex { root_index: root.get(), node_count });
    }
    Ok(())
}

/// Computes the depth of one node in `const` context from already-computed child depths.
const fn compute_const_node_depth<Payload>(
    node: &GateNode<Payload>,
    depths: &[u16],
) -> Result<u16, GateError> {
    match node {
        GateNode::True | GateNode::False | GateNode::Leaf(_) => Ok(1),
        GateNode::Not(child) => {
            let child_depth: u16 = match get_by_u32(depths, child.get()) {
                Some(value) => *value,
                None => return Err(GateError::InternalInvariant),
            };
            match child_depth.checked_add(1) {
                Some(depth) => Ok(depth),
                None => Err(GateError::CountOverflow),
            }
        }
        GateNode::And(left, right)
        | GateNode::Or(left, right)
        | GateNode::Xor(left, right)
        | GateNode::Nand(left, right)
        | GateNode::Nor(left, right)
        | GateNode::Implies(left, right)
        | GateNode::Xnor(left, right) => {
            let left_depth: u16 = match get_by_u32(depths, left.get()) {
                Some(value) => *value,
                None => return Err(GateError::InternalInvariant),
            };
            let right_depth: u16 = match get_by_u32(depths, right.get()) {
                Some(value) => *value,
                None => return Err(GateError::InternalInvariant),
            };
            let deepest_child: u16 = if left_depth >= right_depth {
                left_depth
            } else {
                right_depth
            };
            match deepest_child.checked_add(1) {
                Some(depth) => Ok(depth),
                None => Err(GateError::CountOverflow),
            }
        }
    }
}

/// Computes bottom-up node depths for indices `0..=max_root` into `depths`.
const fn compute_depths_prefix<Payload>(
    nodes: &[GateNode<Payload>],
    max_root: NodeIndex,
    depths: &mut [u16; CONST_VALIDATION_CAP],
) -> Result<(), GateError> {
    let max_root_usize: usize = match u32_to_usize_const(max_root.get()) {
        Some(index) => index,
        None => return Err(GateError::CountOverflow),
    };
    let required_len: usize = match max_root_usize.checked_add(1) {
        Some(len) => len,
        None => return Err(GateError::CountOverflow),
    };
    if required_len > CONST_VALIDATION_CAP {
        let required_nodes: u32 = match usize_to_u32_const(required_len) {
            Some(count) => count,
            None => u32::MAX,
        };
        return Err(GateError::ValidationTableCapacityExceeded {
            required_nodes,
            capacity: CONST_VALIDATION_CAP_U32,
        });
    }
    let mut current_index: usize = 0;
    while current_index < required_len {
        let node: &GateNode<Payload> = match get_by_usize(nodes, current_index) {
            Some(found) => found,
            None => return Err(GateError::InternalInvariant),
        };
        let node_depth: u16 = match compute_const_node_depth(node, depths) {
            Ok(depth) => depth,
            Err(error) => return Err(error),
        };
        let slot: &mut u16 = match get_mut_by_usize(depths, current_index) {
            Some(slot_ref) => slot_ref,
            None => return Err(GateError::InternalInvariant),
        };
        *slot = node_depth;
        current_index = match current_index.checked_add(1) {
            Some(next_index) => next_index,
            None => return Err(GateError::CountOverflow),
        };
    }
    Ok(())
}

/// Computes exact tree depth from `root` in one linear bottom-up DP pass over `0..=root`.
const fn measure_depth_from_root<Payload>(
    nodes: &[GateNode<Payload>],
    root: NodeIndex,
    limits: ValidationLimits,
) -> Result<u16, GateError> {
    if limits.max_depth == 0 {
        return Err(GateError::DepthLimitExceeded { depth: 1, max_depth: 0 });
    }
    let mut depths: [u16; CONST_VALIDATION_CAP] = [0_u16; CONST_VALIDATION_CAP];
    if let Err(error) = compute_depths_prefix(nodes, root, &mut depths) {
        return Err(error);
    }
    let root_depth: u16 = match get_by_u32(&depths, root.get()) {
        Some(depth) => *depth,
        None => return Err(GateError::InternalInvariant),
    };
    if root_depth > limits.max_depth {
        return Err(GateError::DepthLimitExceeded {
            depth: root_depth,
            max_depth: limits.max_depth,
        });
    }
    Ok(root_depth)
}

/// Validates rule bounds and computes the maximum rule depth from `nodes`.
const fn validate_policy_rules_and_depth<Predicate, Outcome>(
    nodes: &[GateNode<Predicate>],
    node_count: u32,
    rules: &[PolicyRule<Outcome>],
    max_depth_limit: u16,
) -> Result<u16, GateError> {
    if rules.is_empty() {
        return Ok(0);
    }
    if nodes.is_empty() {
        return Err(GateError::EmptyArena);
    }
    if max_depth_limit == 0 {
        return Err(GateError::DepthLimitExceeded { depth: 1, max_depth: 0 });
    }
    let mut max_root: NodeIndex = NodeIndex::new(0);
    let mut remaining_scan: &[PolicyRule<Outcome>] = rules;
    while let Some((rule, tail)) = remaining_scan.split_first() {
        if rule.gate_root.get() >= node_count {
            return Err(GateError::InvalidRootIndex {
                root_index: rule.gate_root.get(),
                node_count,
            });
        }
        if rule.gate_root.get() > max_root.get() {
            max_root = rule.gate_root;
        }
        remaining_scan = tail;
    }
    let mut depths: [u16; CONST_VALIDATION_CAP] = [0_u16; CONST_VALIDATION_CAP];
    if let Err(error) = compute_depths_prefix(nodes, max_root, &mut depths) {
        return Err(error);
    }
    let mut max_rule_depth: u16 = 0;
    let mut remaining_rules: &[PolicyRule<Outcome>] = rules;
    while let Some((rule, tail)) = remaining_rules.split_first() {
        let rule_depth: u16 = match get_by_u32(&depths, rule.gate_root.get()) {
            Some(depth) => *depth,
            None => return Err(GateError::InternalInvariant),
        };
        if rule_depth > max_depth_limit {
            return Err(GateError::DepthLimitExceeded {
                depth: rule_depth,
                max_depth: max_depth_limit,
            });
        }
        if rule_depth > max_rule_depth {
            max_rule_depth = rule_depth;
        }
        remaining_rules = tail;
    }
    Ok(max_rule_depth)
}

/// Validates shared `nodes` topology, rule bounds, and rule depths in `const` context.
const fn validate_policy_const<Predicate, Outcome>(
    nodes: &[GateNode<Predicate>],
    rules: &[PolicyRule<Outcome>],
    limits: ValidationLimits,
) -> Result<u16, GateError> {
    let rule_count: u32 = match usize_to_u32_const(rules.len()) {
        Some(count) => count,
        None => return Err(GateError::CountOverflow),
    };
    if rule_count > limits.max_rules {
        return Err(GateError::RuleLimitExceeded {
            count: rule_count,
            max_rules: limits.max_rules,
        });
    }
    let node_count: u32 = match validate_topology_only_const(nodes, limits) {
        Ok(count) => count,
        Err(error) => return Err(error),
    };
    validate_policy_rules_and_depth(nodes, node_count, rules, limits.max_depth)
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
            Err(GateError::InternalInvariant)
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
            None => return Err(GateError::InternalInvariant),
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
            None => return Err(GateError::InternalInvariant),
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
            None => return Err(GateError::InternalInvariant),
        };
        let node: &GateNode<LeafId> = match get_by_u32(nodes, node_index.get()) {
            Some(found) => found,
            None => return Err(GateError::InternalInvariant),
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
            None => return Err(GateError::InternalInvariant),
        };
        let node: &GateNode<LeafId> = match get_by_u32(nodes, node_index.get()) {
            Some(found) => found,
            None => return Err(GateError::InternalInvariant),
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
                None => return Err(GateError::InternalInvariant),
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
                    None => Err(GateError::InternalInvariant),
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
            None => Err(GateError::InternalInvariant),
        }
    }
}

/// Panics at compile time when a checked `const` gate constructor fails validation.
// Compile-time validation panic in const constructor.
#[expect(
    clippy::panic,
    reason = "Compile-time validation panic in const constructor."
)]
const fn panic_invalid_const_gate() -> ! {
    panic!("invalid const gate")
}

/// Panics at compile time when a checked `const` policy constructor fails validation.
// Compile-time validation panic in const constructor.
#[expect(
    clippy::panic,
    reason = "Compile-time validation panic in const constructor."
)]
const fn panic_invalid_const_policy() -> ! {
    panic!("invalid const policy")
}

/// Validates a node slice in a `const` context under [`ValidationLimits::DEFAULT`].
///
/// # Parameters
///
/// - `nodes`: contiguous slice of topological [`GateNode`] entries.
/// - `root`: index of the root node inside `nodes`.
///
/// # Returns
///
/// The validated tree depth (`>= 1`) when all topological and bound invariants hold.
///
/// # Errors
///
/// Returns [`GateError`] if `nodes` is empty, exceeds [`ValidationLimits::DEFAULT`],
/// has a non-preceding child index, or has an out-of-bounds `root`.
pub const fn validate_nodes_const<P>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
) -> Result<u16, GateError> {
    validate_nodes_const_with_limits(nodes, root, ValidationLimits::DEFAULT)
}

/// Validates a node slice in a `const` context under explicit `limits` without recursion, indexing, or `unsafe`.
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
pub const fn validate_nodes_const_with_limits<P>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
    limits: ValidationLimits,
) -> Result<u16, GateError> {
    if let Err(error) = validate_topology(nodes, root, limits) {
        return Err(error);
    }
    measure_depth_from_root(nodes, root, limits)
}

/// Evaluates an already-validated `LeafId` node slice in `const` context without re-validating.
const fn evaluate_validated_const_nodes(
    nodes: &[GateNode<LeafId>],
    root: NodeIndex,
    depth: u16,
    leaf_values: &[bool],
) -> Result<bool, GateError> {
    if depth > HARD_STACK_CAP_U16 {
        return Err(GateError::StackCapacityExceeded {
            required_depth: depth,
            capacity: HARD_STACK_CAP_U16,
        });
    }
    let mut machine: ConstEvalMachine = match ConstEvalMachine::new(root, depth) {
        Ok(initialized) => initialized,
        Err(error) => return Err(error),
    };
    machine.run(nodes, leaf_values)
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
    let validated_depth: u16 = match validate_nodes_const(nodes, root) {
        Ok(depth) => depth,
        Err(error) => return Err(error),
    };
    evaluate_validated_const_nodes(nodes, root, validated_depth, leaf_values)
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
        match validate_nodes_const_with_limits(nodes, root, limits) {
            Ok(depth) => Ok(Self::from_validated_unchecked(nodes, root, depth)),
            Err(error) => Err(error),
        }
    }

    /// Validates `nodes` at compile time under [`ValidationLimits::DEFAULT`] and panics on failure.
    ///
    /// # Parameters
    ///
    /// - `nodes`: borrowed topological slice of [`GateNode`] entries.
    /// - `root`: index of the root node inside `nodes`.
    ///
    /// # Returns
    ///
    /// A validated [`GateRef`] usable directly in `const` and `static` items.
    ///
    /// # Panics
    ///
    /// Panics at compile time (or runtime if called dynamically) when `nodes` or `root` fails validation.
    #[must_use]
    pub const fn from_slice_const_checked(nodes: &'nodes [GateNode<P>], root: NodeIndex) -> Self {
        Self::from_slice_const_with_limits_checked(nodes, root, ValidationLimits::DEFAULT)
    }

    /// Validates `nodes` at compile time under explicit `limits` and panics on failure.
    ///
    /// # Parameters
    ///
    /// - `nodes`: borrowed topological slice of [`GateNode`] entries.
    /// - `root`: index of the root node inside `nodes`.
    /// - `limits`: structural depth and node-count bounds.
    ///
    /// # Returns
    ///
    /// A validated [`GateRef`] usable directly in `const` and `static` items.
    ///
    /// # Panics
    ///
    /// Panics at compile time (or runtime if called dynamically) when `nodes` or `root` fails validation.
    #[must_use]
    pub const fn from_slice_const_with_limits_checked(
        nodes: &'nodes [GateNode<P>],
        root: NodeIndex,
        limits: ValidationLimits,
    ) -> Self {
        match Self::from_slice_const(nodes, root, limits) {
            Ok(gate) => gate,
            Err(_error) => panic_invalid_const_gate(),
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
        match validate_nodes_const_with_limits(&nodes, root, limits) {
            Ok(depth) => Ok(Self::from_validated_unchecked(nodes, root, depth)),
            Err(error) => Err(error),
        }
    }

    /// Validates a fixed-size node array at compile time under [`ValidationLimits::DEFAULT`] and panics on failure.
    ///
    /// # Parameters
    ///
    /// - `nodes`: fixed-size topological array of [`GateNode`] entries.
    /// - `root`: index of the root node inside `nodes`.
    ///
    /// # Returns
    ///
    /// A validated [`ConstGate`] usable directly in `const` and `static` items.
    ///
    /// # Panics
    ///
    /// Panics at compile time (or runtime if called dynamically) when `nodes` or `root` fails validation.
    #[must_use]
    pub const fn from_array_const_checked(nodes: [GateNode<P>; N], root: NodeIndex) -> Self {
        Self::from_array_const_with_limits_checked(nodes, root, ValidationLimits::DEFAULT)
    }

    /// Validates a fixed-size node array at compile time under explicit `limits` and panics on failure.
    ///
    /// # Parameters
    ///
    /// - `nodes`: fixed-size topological array of [`GateNode`] entries.
    /// - `root`: index of the root node inside `nodes`.
    /// - `limits`: structural depth and node-count bounds.
    ///
    /// # Returns
    ///
    /// A validated [`ConstGate`] usable directly in `const` and `static` items.
    ///
    /// # Panics
    ///
    /// Panics at compile time (or runtime if called dynamically) when `nodes` or `root` fails validation.
    #[must_use]
    pub const fn from_array_const_with_limits_checked(
        nodes: [GateNode<P>; N],
        root: NodeIndex,
        limits: ValidationLimits,
    ) -> Self {
        match Self::from_array_const(nodes, root, limits) {
            Ok(gate) => gate,
            Err(_error) => panic_invalid_const_gate(),
        }
    }
}

impl<P, const N: usize> ConstGate<P, N> {
    /// Returns a borrowed [`GateRef`] view over this fixed-array gate in a `const` context.
    ///
    /// # Returns
    ///
    /// A borrowed [`GateRef`] sharing the same validated nodes, root, and depth.
    #[inline]
    #[must_use]
    pub const fn as_gate_ref_const(&self) -> GateRef<'_, P> {
        GateRef::from_validated_unchecked(&self.nodes, self.root, self.depth)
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
        evaluate_validated_const_nodes(self.nodes, self.root, self.depth, leaf_values)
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
    /// Returns [`GateError::MissingLeafBit`] if a referenced [`LeafId`] is out of bounds,
    /// or [`GateError::StackCapacityExceeded`] if `self.depth() > HARD_STACK_CAP`.
    pub const fn evaluate_const(&self, leaf_values: &[bool]) -> Result<bool, GateError> {
        evaluate_validated_const_nodes(&self.nodes, self.root, self.depth, leaf_values)
    }
}

/// Evaluates ordered `rules` against `nodes` and `leaf_values` in `const` context with fallback.
const fn select_first_const_slices<'rule, Outcome>(
    nodes: &[GateNode<LeafId>],
    rules: &'rule [PolicyRule<Outcome>],
    fallback: &'rule Outcome,
    max_depth: u16,
    leaf_values: &[bool],
) -> Result<(&'rule Outcome, SelectionSource), GateError> {
    if max_depth > HARD_STACK_CAP_U16 {
        return Err(GateError::StackCapacityExceeded {
            required_depth: max_depth,
            capacity: HARD_STACK_CAP_U16,
        });
    }
    let mut rule_index: usize = 0;
    let mut remaining: &'rule [PolicyRule<Outcome>] = rules;
    while let Some((rule, tail)) = remaining.split_first() {
        let matched: bool =
            match evaluate_validated_const_nodes(nodes, rule.gate_root, max_depth, leaf_values) {
                Ok(outcome) => outcome,
                Err(error) => return Err(error),
            };
        if matched {
            return Ok((&rule.outcome, SelectionSource::Rule(rule_index)));
        }
        rule_index = match rule_index.checked_add(1) {
            Some(next_index) => next_index,
            None => return Err(GateError::CountOverflow),
        };
        remaining = tail;
    }
    Ok((fallback, SelectionSource::Fallback))
}

impl<'arena, P, O: Copy> PolicyRef<'arena, P, O> {
    /// Validates `nodes` and `rules` at compile time and returns a [`PolicyRef`].
    ///
    /// `O: Copy` is required on stable Rust 1.95.0 because returning `Err` inside a `const fn`
    /// drops `fallback` (`E0493`).
    ///
    /// # Parameters
    ///
    /// - `nodes`: borrowed topological slice of [`GateNode`] entries.
    /// - `rules`: ordered slice of [`PolicyRule`] entries referencing roots inside `nodes`.
    /// - `fallback`: mandatory outcome returned when no rule matches.
    /// - `limits`: structural depth, node-count, and rule-count bounds.
    ///
    /// # Returns
    ///
    /// A validated [`PolicyRef`] usable in `const` and `static` items.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if validation fails.
    pub const fn from_slices_const(
        nodes: &'arena [GateNode<P>],
        rules: &'arena [PolicyRule<O>],
        fallback: O,
        limits: ValidationLimits,
    ) -> Result<Self, GateError> {
        let max_depth: u16 = match validate_policy_const(nodes, rules, limits) {
            Ok(depth) => depth,
            Err(error) => return Err(error),
        };
        Ok(Self::from_validated_unchecked(
            nodes, rules, fallback, max_depth,
        ))
    }

    /// Validates `nodes` and `rules` at compile time under [`ValidationLimits::DEFAULT`] and panics on failure.
    ///
    /// # Parameters
    ///
    /// - `nodes`: borrowed topological slice of [`GateNode`] entries.
    /// - `rules`: ordered slice of [`PolicyRule`] entries referencing roots inside `nodes`.
    /// - `fallback`: mandatory outcome returned when no rule matches.
    ///
    /// # Returns
    ///
    /// A validated [`PolicyRef`] usable directly in `const` and `static` items.
    ///
    /// # Panics
    ///
    /// Panics at compile time (or runtime if called dynamically) when validation fails.
    #[must_use]
    pub const fn from_slices_const_checked(
        nodes: &'arena [GateNode<P>],
        rules: &'arena [PolicyRule<O>],
        fallback: O,
    ) -> Self {
        Self::from_slices_const_with_limits_checked(
            nodes,
            rules,
            fallback,
            ValidationLimits::DEFAULT,
        )
    }

    /// Validates `nodes` and `rules` at compile time under explicit `limits` and panics on failure.
    ///
    /// # Parameters
    ///
    /// - `nodes`: borrowed topological slice of [`GateNode`] entries.
    /// - `rules`: ordered slice of [`PolicyRule`] entries referencing roots inside `nodes`.
    /// - `fallback`: mandatory outcome returned when no rule matches.
    /// - `limits`: structural depth, node-count, and rule-count bounds.
    ///
    /// # Returns
    ///
    /// A validated [`PolicyRef`] usable directly in `const` and `static` items.
    ///
    /// # Panics
    ///
    /// Panics at compile time (or runtime if called dynamically) when validation fails.
    #[must_use]
    pub const fn from_slices_const_with_limits_checked(
        nodes: &'arena [GateNode<P>],
        rules: &'arena [PolicyRule<O>],
        fallback: O,
        limits: ValidationLimits,
    ) -> Self {
        match Self::from_slices_const(nodes, rules, fallback, limits) {
            Ok(policy) => policy,
            Err(_error) => panic_invalid_const_policy(),
        }
    }
}

impl<'arena, P, O> PolicyRef<'arena, P, O> {
    /// Returns the underlying validated node slice in a `const` context.
    ///
    /// # Returns
    ///
    /// Borrowed slice of all [`GateNode`] entries in topological order.
    #[inline]
    #[must_use]
    pub const fn as_const_nodes(&self) -> &'arena [GateNode<P>] {
        self.nodes
    }

    /// Returns the underlying ordered rule slice in a `const` context.
    ///
    /// # Returns
    ///
    /// Borrowed slice of all [`PolicyRule`] entries.
    #[inline]
    #[must_use]
    pub const fn as_const_rules(&self) -> &'arena [PolicyRule<O>] {
        self.rules
    }
}

impl<P: Copy, O: Copy, const N: usize, const R: usize> ConstPolicy<P, O, N, R> {
    /// Validates fixed-size `nodes` and `rules` arrays at compile time and returns a [`ConstPolicy`].
    ///
    /// `P: Copy` and `O: Copy` are required on stable Rust 1.95.0 because returning `Err` inside
    /// a `const fn` drops owned arrays and `fallback` (`E0493`).
    ///
    /// # Parameters
    ///
    /// - `nodes`: fixed-size topological array of [`GateNode`] entries.
    /// - `rules`: fixed-size ordered array of [`PolicyRule`] entries.
    /// - `fallback`: mandatory outcome returned when no rule matches.
    /// - `limits`: structural depth, node-count, and rule-count bounds.
    ///
    /// # Returns
    ///
    /// A validated [`ConstPolicy`] usable in `const` and `static` items.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if validation fails.
    pub const fn from_arrays_const(
        nodes: [GateNode<P>; N],
        rules: [PolicyRule<O>; R],
        fallback: O,
        limits: ValidationLimits,
    ) -> Result<Self, GateError> {
        let max_depth: u16 = match validate_policy_const(&nodes, &rules, limits) {
            Ok(depth) => depth,
            Err(error) => return Err(error),
        };
        Ok(Self::from_validated_unchecked(
            nodes, rules, fallback, max_depth,
        ))
    }

    /// Validates fixed-size `nodes` and `rules` arrays at compile time under [`ValidationLimits::DEFAULT`] and panics on failure.
    ///
    /// # Parameters
    ///
    /// - `nodes`: fixed-size topological array of [`GateNode`] entries.
    /// - `rules`: fixed-size ordered array of [`PolicyRule`] entries.
    /// - `fallback`: mandatory outcome returned when no rule matches.
    ///
    /// # Returns
    ///
    /// A validated [`ConstPolicy`] usable directly in `const` and `static` items.
    ///
    /// # Panics
    ///
    /// Panics at compile time (or runtime if called dynamically) when validation fails.
    #[must_use]
    pub const fn from_arrays_const_checked(
        nodes: [GateNode<P>; N],
        rules: [PolicyRule<O>; R],
        fallback: O,
    ) -> Self {
        Self::from_arrays_const_with_limits_checked(
            nodes,
            rules,
            fallback,
            ValidationLimits::DEFAULT,
        )
    }

    /// Validates fixed-size `nodes` and `rules` arrays at compile time under explicit `limits` and panics on failure.
    ///
    /// # Parameters
    ///
    /// - `nodes`: fixed-size topological array of [`GateNode`] entries.
    /// - `rules`: fixed-size ordered array of [`PolicyRule`] entries.
    /// - `fallback`: mandatory outcome returned when no rule matches.
    /// - `limits`: structural depth, node-count, and rule-count bounds.
    ///
    /// # Returns
    ///
    /// A validated [`ConstPolicy`] usable directly in `const` and `static` items.
    ///
    /// # Panics
    ///
    /// Panics at compile time (or runtime if called dynamically) when validation fails.
    #[must_use]
    pub const fn from_arrays_const_with_limits_checked(
        nodes: [GateNode<P>; N],
        rules: [PolicyRule<O>; R],
        fallback: O,
        limits: ValidationLimits,
    ) -> Self {
        match Self::from_arrays_const(nodes, rules, fallback, limits) {
            Ok(policy) => policy,
            Err(_error) => panic_invalid_const_policy(),
        }
    }
}

impl<P, O, const N: usize, const R: usize> ConstPolicy<P, O, N, R> {
    /// Returns a borrowed [`PolicyRef`] view over this fixed-array policy in a `const` context.
    ///
    /// # Returns
    ///
    /// A borrowed [`PolicyRef`] sharing the same validated nodes, rules, fallback, and max depth.
    #[inline]
    #[must_use]
    pub const fn as_policy_ref_const(&self) -> PolicyRef<'_, P, O>
    where
        O: Copy,
    {
        PolicyRef::from_validated_unchecked(&self.nodes, &self.rules, self.fallback, self.max_depth)
    }
}

impl<O> PolicyRef<'_, LeafId, O> {
    /// Evaluates this `LeafId` policy in a `const` context and returns the first matching outcome or fallback.
    ///
    /// # Parameters
    ///
    /// - `leaf_values`: boolean slice indexed by [`LeafId`].
    ///
    /// # Returns
    ///
    /// `Ok(&O)` pointing to the winning rule's outcome or `self.fallback()`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::MissingLeafBit`] if a referenced [`LeafId`] is out of bounds,
    /// or [`GateError::StackCapacityExceeded`] if `self.max_depth() > HARD_STACK_CAP`.
    pub const fn select_first_const(&self, leaf_values: &[bool]) -> Result<&O, GateError> {
        match self.select_first_with_source_const(leaf_values) {
            Ok((outcome, _source)) => Ok(outcome),
            Err(error) => Err(error),
        }
    }

    /// Evaluates this `LeafId` policy in a `const` context and returns the outcome plus [`SelectionSource`].
    ///
    /// # Parameters
    ///
    /// - `leaf_values`: boolean slice indexed by [`LeafId`].
    ///
    /// # Returns
    ///
    /// `Ok((&O, SelectionSource))` naming either `Rule(index)` or `Fallback`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::MissingLeafBit`] if a referenced [`LeafId`] is out of bounds,
    /// or [`GateError::StackCapacityExceeded`] if `self.max_depth() > HARD_STACK_CAP`.
    pub const fn select_first_with_source_const(
        &self,
        leaf_values: &[bool],
    ) -> Result<(&O, SelectionSource), GateError> {
        select_first_const_slices(
            self.nodes,
            self.rules,
            &self.fallback,
            self.max_depth,
            leaf_values,
        )
    }
}

impl<O, const N: usize, const R: usize> ConstPolicy<LeafId, O, N, R> {
    /// Evaluates this fixed-array `LeafId` policy in a `const` context and returns the first match or fallback.
    ///
    /// # Parameters
    ///
    /// - `leaf_values`: boolean slice indexed by [`LeafId`].
    ///
    /// # Returns
    ///
    /// `Ok(&O)` pointing to the winning rule's outcome or `self.fallback()`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::MissingLeafBit`] if a referenced [`LeafId`] is out of bounds,
    /// or [`GateError::StackCapacityExceeded`] if `self.max_depth() > HARD_STACK_CAP`.
    pub const fn select_first_const(&self, leaf_values: &[bool]) -> Result<&O, GateError> {
        match self.select_first_with_source_const(leaf_values) {
            Ok((outcome, _source)) => Ok(outcome),
            Err(error) => Err(error),
        }
    }

    /// Evaluates this fixed-array `LeafId` policy in a `const` context and returns the outcome plus [`SelectionSource`].
    ///
    /// # Parameters
    ///
    /// - `leaf_values`: boolean slice indexed by [`LeafId`].
    ///
    /// # Returns
    ///
    /// `Ok((&O, SelectionSource))` naming either `Rule(index)` or `Fallback`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::MissingLeafBit`] if a referenced [`LeafId`] is out of bounds,
    /// or [`GateError::StackCapacityExceeded`] if `self.max_depth() > HARD_STACK_CAP`.
    pub const fn select_first_with_source_const(
        &self,
        leaf_values: &[bool],
    ) -> Result<(&O, SelectionSource), GateError> {
        select_first_const_slices(
            &self.nodes,
            &self.rules,
            &self.fallback,
            self.max_depth,
            leaf_values,
        )
    }
}
