//! Declarative `macro_rules!` helpers for compile-time evaluators and `const` assertions.

use crate::models::{GateError, GateNode, HARD_STACK_CAP, NodeIndex};

/// Converts [`HARD_STACK_CAP`] to `u16` at compile time without `as` casts.
const fn compute_stack_cap_u16() -> u16 {
    let mut remaining: usize = HARD_STACK_CAP;
    let mut converted: u16 = 0;
    while remaining > 0 {
        match remaining.checked_sub(1) {
            Some(next_remaining) => {
                remaining = next_remaining;
            }
            None => {
                break;
            }
        }
        match converted.checked_add(1) {
            Some(next_converted) => {
                converted = next_converted;
            }
            None => {
                return u16::MAX;
            }
        }
    }
    converted
}

const MACRO_STACK_CAP_U16: u16 = compute_stack_cap_u16();

/// Internal iterative evaluation stage used by `define_const_gate_evaluator!`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MacroEvalStage {
    Enter,
    ApplyNot,
    AfterLeft { right: NodeIndex },
    AfterRight { left_value: bool },
}

/// Internal iterative evaluation stack frame used by `define_const_gate_evaluator!`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MacroEvalFrame {
    /// Arena index of the node owned by this frame.
    node_index: NodeIndex,
    /// Current state-machine stage of this frame.
    stage: MacroEvalStage,
}

impl MacroEvalFrame {
    /// Empty placeholder frame used to initialize fixed caller stack buffers.
    pub const EMPTY: Self = Self { node_index: NodeIndex::new(0), stage: MacroEvalStage::Enter };
}

/// Internal step transition returned to `const_next_leaf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MacroStepOutcome<'node, P> {
    EvaluateLeaf(&'node P),
    Pop(bool),
    Push {
        parent_stage: MacroEvalStage,
        child_index: NodeIndex,
    },
}

/// Resolves `target_index` inside `nodes` in a `const` context without slice indexing.
const fn const_lookup_node<P>(
    nodes: &[GateNode<P>],
    target_index: NodeIndex,
) -> Result<&GateNode<P>, GateError> {
    let mut remaining_nodes: &[GateNode<P>] = nodes;
    let mut steps_left: u32 = target_index.get();
    let mut visited_count: u32 = 0;
    while let Some((head_node, tail_nodes)) = remaining_nodes.split_first() {
        if steps_left == 0 {
            return Ok(head_node);
        }
        match steps_left.checked_sub(1) {
            Some(next_steps) => {
                steps_left = next_steps;
            }
            None => {
                break;
            }
        }
        match visited_count.checked_add(1) {
            Some(next_count) => {
                visited_count = next_count;
            }
            None => {
                return Err(GateError::CountOverflow);
            }
        }
        remaining_nodes = tail_nodes;
    }
    Err(GateError::InvalidRootIndex { root_index: target_index.get(), node_count: visited_count })
}

/// Computes the next iterative step after evaluating a binary operator's left operand.
const fn const_step_after_left<P>(
    current_node: &GateNode<P>,
    left_value: bool,
    right_index: NodeIndex,
) -> Result<MacroStepOutcome<'_, P>, GateError> {
    let short_circuit: Option<bool> = match current_node {
        GateNode::And(_left_index, _right_index) => {
            if left_value {
                None
            } else {
                Some(false)
            }
        }
        GateNode::Or(_left_index, _right_index) => {
            if left_value {
                Some(true)
            } else {
                None
            }
        }
        GateNode::Nand(_left_index, _right_index)
        | GateNode::Implies(_left_index, _right_index) => {
            if left_value {
                None
            } else {
                Some(true)
            }
        }
        GateNode::Nor(_left_index, _right_index) => {
            if left_value {
                Some(false)
            } else {
                None
            }
        }
        GateNode::Xor(_left_index, _right_index) | GateNode::Xnor(_left_index, _right_index) => {
            None
        }
        GateNode::True | GateNode::False => return Err(GateError::EmptyArena),
        GateNode::Leaf(_leaf_ref) => return Err(GateError::EmptyArena),
        GateNode::Not(_child_index) => return Err(GateError::EmptyArena),
    };
    match short_circuit {
        Some(outcome) => Ok(MacroStepOutcome::Pop(outcome)),
        None => Ok(MacroStepOutcome::Push {
            parent_stage: MacroEvalStage::AfterRight { left_value },
            child_index: right_index,
        }),
    }
}

/// Computes the final boolean outcome after evaluating both operands of a binary operator.
const fn const_step_after_right<P>(
    current_node: &GateNode<P>,
    left_value: bool,
    right_value: bool,
) -> Result<MacroStepOutcome<'_, P>, GateError> {
    match current_node {
        GateNode::And(_left_index, _right_index) => {
            Ok(MacroStepOutcome::Pop(left_value && right_value))
        }
        GateNode::Or(_left_index, _right_index) => {
            Ok(MacroStepOutcome::Pop(left_value || right_value))
        }
        GateNode::Xor(_left_index, _right_index) => {
            Ok(MacroStepOutcome::Pop(left_value ^ right_value))
        }
        GateNode::Nand(_left_index, _right_index) => {
            Ok(MacroStepOutcome::Pop(!(left_value && right_value)))
        }
        GateNode::Nor(_left_index, _right_index) => {
            Ok(MacroStepOutcome::Pop(!(left_value || right_value)))
        }
        GateNode::Implies(_left_index, _right_index) => {
            Ok(MacroStepOutcome::Pop(!left_value || right_value))
        }
        GateNode::Xnor(_left_index, _right_index) => {
            Ok(MacroStepOutcome::Pop(left_value == right_value))
        }
        GateNode::True | GateNode::False => Err(GateError::EmptyArena),
        GateNode::Leaf(_leaf_ref) => Err(GateError::EmptyArena),
        GateNode::Not(_child_index) => Err(GateError::EmptyArena),
    }
}

/// Advances one stack frame inside `const_next_leaf`.
const fn const_step_frame<P>(
    nodes: &[GateNode<P>],
    frame: MacroEvalFrame,
    child_result: Option<bool>,
) -> Result<MacroStepOutcome<'_, P>, GateError> {
    match frame.stage {
        MacroEvalStage::Enter => {
            let current_node: &GateNode<P> = match const_lookup_node(nodes, frame.node_index) {
                Ok(node_ref) => node_ref,
                Err(gate_error) => return Err(gate_error),
            };
            match current_node {
                GateNode::True => Ok(MacroStepOutcome::Pop(true)),
                GateNode::False => Ok(MacroStepOutcome::Pop(false)),
                GateNode::Leaf(leaf_ref) => Ok(MacroStepOutcome::EvaluateLeaf(leaf_ref)),
                GateNode::Not(child_index) => Ok(MacroStepOutcome::Push {
                    parent_stage: MacroEvalStage::ApplyNot,
                    child_index: *child_index,
                }),
                GateNode::And(left_index, right_index)
                | GateNode::Or(left_index, right_index)
                | GateNode::Xor(left_index, right_index)
                | GateNode::Nand(left_index, right_index)
                | GateNode::Nor(left_index, right_index)
                | GateNode::Implies(left_index, right_index)
                | GateNode::Xnor(left_index, right_index) => Ok(MacroStepOutcome::Push {
                    parent_stage: MacroEvalStage::AfterLeft { right: *right_index },
                    child_index: *left_index,
                }),
            }
        }
        MacroEvalStage::ApplyNot => match child_result {
            Some(child_value) => Ok(MacroStepOutcome::Pop(!child_value)),
            None => Err(GateError::EmptyArena),
        },
        MacroEvalStage::AfterLeft { right } => {
            let left_value: bool = match child_result {
                Some(value) => value,
                None => return Err(GateError::EmptyArena),
            };
            let current_node: &GateNode<P> = match const_lookup_node(nodes, frame.node_index) {
                Ok(node_ref) => node_ref,
                Err(gate_error) => return Err(gate_error),
            };
            const_step_after_left(current_node, left_value, right)
        }
        MacroEvalStage::AfterRight { left_value } => {
            let right_value: bool = match child_result {
                Some(value) => value,
                None => return Err(GateError::EmptyArena),
            };
            let current_node: &GateNode<P> = match const_lookup_node(nodes, frame.node_index) {
                Ok(node_ref) => node_ref,
                Err(gate_error) => return Err(gate_error),
            };
            const_step_after_right(current_node, left_value, right_value)
        }
    }
}

/// Validates arena bounds against [`HARD_STACK_CAP`] and pushes the root frame.
#[doc(hidden)]
pub const fn const_init_eval<P>(
    nodes: &[GateNode<P>],
    gate_depth: u16,
    root_index: NodeIndex,
    stack: &mut [MacroEvalFrame],
) -> Result<usize, GateError> {
    if nodes.is_empty() || gate_depth == 0 {
        return Err(GateError::EmptyArena);
    }
    if gate_depth > MACRO_STACK_CAP_U16 {
        return Err(GateError::StackCapacityExceeded {
            required_depth: gate_depth,
            capacity: MACRO_STACK_CAP_U16,
        });
    }
    match stack.split_first_mut() {
        Some((first_frame, _rest_frames)) => {
            *first_frame = MacroEvalFrame { node_index: root_index, stage: MacroEvalStage::Enter };
        }
        None => {
            return Err(GateError::StackCapacityExceeded {
                required_depth: gate_depth,
                capacity: MACRO_STACK_CAP_U16,
            });
        }
    }
    Ok(1)
}

/// Pushes a child frame onto `free_frames` and advances the parent frame stage.
const fn const_push_child(
    top_frame: &mut MacroEvalFrame,
    free_frames: &mut [MacroEvalFrame],
    stack_len: &mut usize,
    gate_depth: u16,
    parent_stage: MacroEvalStage,
    child_index: NodeIndex,
) -> Result<(), GateError> {
    let Some((next_slot, _trailing_slots)) = free_frames.split_first_mut() else {
        return Err(GateError::StackCapacityExceeded {
            required_depth: gate_depth,
            capacity: MACRO_STACK_CAP_U16,
        });
    };
    top_frame.stage = parent_stage;
    *next_slot = MacroEvalFrame { node_index: child_index, stage: MacroEvalStage::Enter };
    let Some(next_len) = (*stack_len).checked_add(1) else {
        return Err(GateError::CountOverflow);
    };
    *stack_len = next_len;
    Ok(())
}

/// Advances iterative `const` gate evaluation until the next symbolic leaf or completion.
#[doc(hidden)]
pub const fn const_next_leaf<'node, P>(
    nodes: &'node [GateNode<P>],
    gate_depth: u16,
    stack: &mut [MacroEvalFrame],
    stack_len: &mut usize,
    child_result: &mut Option<bool>,
) -> Result<Option<&'node P>, GateError> {
    while *stack_len > 0 {
        let Some(top_index) = (*stack_len).checked_sub(1) else {
            break;
        };
        let Some((active_frames, free_frames)) = stack.split_at_mut_checked(*stack_len) else {
            return Err(GateError::StackCapacityExceeded {
                required_depth: gate_depth,
                capacity: MACRO_STACK_CAP_U16,
            });
        };
        let Some((top_frame, _lower_frames)) = active_frames.split_last_mut() else {
            return Err(GateError::EmptyArena);
        };
        let step_outcome: MacroStepOutcome<'node, P> =
            match const_step_frame(nodes, *top_frame, *child_result) {
                Ok(step) => step,
                Err(gate_error) => return Err(gate_error),
            };
        match step_outcome {
            MacroStepOutcome::EvaluateLeaf(leaf_ref) => {
                *stack_len = top_index;
                return Ok(Some(leaf_ref));
            }
            MacroStepOutcome::Pop(resolved_value) => {
                *child_result = Some(resolved_value);
                *stack_len = top_index;
            }
            MacroStepOutcome::Push { parent_stage, child_index } => {
                if let Err(gate_error) = const_push_child(
                    top_frame,
                    free_frames,
                    stack_len,
                    gate_depth,
                    parent_stage,
                    child_index,
                ) {
                    return Err(gate_error);
                }
            }
        }
    }
    Ok(None)
}

/// Declares a `const fn` evaluator over a consumer's typed domain leaf enum `P`.
///
/// Because stable Rust 1.95.0 does not support `const` trait methods, this macro generates
/// a concrete iterative `const fn` that evaluates a [`crate::GateRef`] using an exhaustive
/// consumer `match` expression.
#[macro_export]
macro_rules! define_const_gate_evaluator {
    (
        $vis:vis const fn $fn_name:ident(
            $gate_arg:ident : &$($gate_path:ident)::+<'_, $leaf_ty:ty>,
            $ctx_arg:ident : &$ctx_ty:ty $(,)?
        ) -> Result<bool, $($err_path:ident)::+>
        where
            |$leaf_pat:ident| $leaf_expr:expr
    ) => {
        $vis const fn $fn_name(
            $gate_arg: &$crate::GateRef<'_, $leaf_ty>,
            $ctx_arg: &$ctx_ty,
        ) -> Result<bool, $crate::GateError> {
            let nodes: &[$crate::GateNode<$leaf_ty>] = $gate_arg.as_const_slice();
            let mut stack: [$crate::macros::MacroEvalFrame; $crate::HARD_STACK_CAP] =
                [$crate::macros::MacroEvalFrame::EMPTY; $crate::HARD_STACK_CAP];
            let mut stack_len: usize = match $crate::macros::const_init_eval(
                nodes,
                $gate_arg.depth(),
                $gate_arg.root(),
                &mut stack,
            ) {
                Ok(initial_len) => initial_len,
                Err(gate_error) => return Err(gate_error),
            };
            let mut child_result: Option<bool> = None;
            while let Some(leaf_ref) = match $crate::macros::const_next_leaf(
                nodes,
                $gate_arg.depth(),
                &mut stack,
                &mut stack_len,
                &mut child_result,
            ) {
                Ok(maybe_leaf) => maybe_leaf,
                Err(gate_error) => return Err(gate_error),
            } {
                let leaf_result: bool = {
                    let $leaf_pat: &$leaf_ty = leaf_ref;
                    $leaf_expr
                };
                child_result = Some(leaf_result);
            }
            match child_result {
                Some(final_value) => Ok(final_value),
                None => Err($crate::GateError::EmptyArena),
            }
        }
    };
}

/// Emits a compile-time `const _: () = assert!(...)` regression guard for a boolean expression.
#[macro_export]
macro_rules! const_assert_gate {
    ($actual:expr, $expected:expr $(,)?) => {
        const _: () = {
            let actual_result: Result<bool, $crate::GateError> = $actual;
            let expected_value: bool = $expected;
            let is_expected: bool = match actual_result {
                Ok(evaluated_value) => evaluated_value == expected_value,
                Err(_gate_error) => false,
            };
            assert!(is_expected);
        };
    };
}

/// Emits a compile-time `const _: () = assert!(...)` guard checking a policy selection pattern.
#[macro_export]
macro_rules! const_assert_policy {
    ($actual:expr, $expected:pat $(,)?) => {
        const _: () = {
            let is_expected: bool = matches!($actual, $expected);
            assert!(is_expected);
        };
    };
}
