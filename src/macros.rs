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

/// Reconstructs a `usize` from a `u32` bit-by-bit in `const` context without `as` casts.
const fn u32_to_usize(value: u32) -> Option<usize> {
    let mut reconstructed: usize = 0;
    let mut bit_index: u32 = 0;
    while bit_index < 32 {
        let bit_mask: u32 = match 1_u32.checked_shl(bit_index) {
            Some(mask) => mask,
            None => return None,
        };
        if (value & bit_mask) != 0 {
            let target_mask: usize = match 1_usize.checked_shl(bit_index) {
                Some(mask) => mask,
                None => return None,
            };
            reconstructed |= target_mask;
        }
        bit_index = match bit_index.checked_add(1) {
            Some(next_bit) => next_bit,
            None => break,
        };
    }
    Some(reconstructed)
}

/// Reconstructs a `u32` from a `usize` bit-by-bit in `const` context without `as` casts.
const fn usize_to_u32(value: usize) -> Option<u32> {
    let mut reconstructed: u32 = 0;
    let mut bit_index: u32 = 0;
    while bit_index < usize::BITS {
        let bit_mask: usize = match 1_usize.checked_shl(bit_index) {
            Some(mask) => mask,
            None => return None,
        };
        if (value & bit_mask) != 0 {
            let target_mask: u32 = match 1_u32.checked_shl(bit_index) {
                Some(mask) => mask,
                None => return None,
            };
            reconstructed |= target_mask;
        }
        bit_index = match bit_index.checked_add(1) {
            Some(next_bit) => next_bit,
            None => break,
        };
    }
    Some(reconstructed)
}

/// Builds an out-of-bounds root index error from `nodes_len` and `target_index`.
const fn invalid_root_error(nodes_len: usize, target_index: NodeIndex) -> GateError {
    match usize_to_u32(nodes_len) {
        Some(node_count) => {
            GateError::InvalidRootIndex { root_index: target_index.get(), node_count }
        }
        None => GateError::CountOverflow,
    }
}

/// Resolves `target_index` inside `nodes` in O(1) `const` context without slice indexing.
const fn const_lookup_node<P>(
    nodes: &[GateNode<P>],
    target_index: NodeIndex,
) -> Result<&GateNode<P>, GateError> {
    let target_usize: usize = match u32_to_usize(target_index.get()) {
        Some(converted) => converted,
        None => return Err(invalid_root_error(nodes.len(), target_index)),
    };
    match nodes.split_at_checked(target_usize) {
        Some((_prefix, suffix)) => match suffix.split_first() {
            Some((node_ref, _tail)) => Ok(node_ref),
            None => Err(invalid_root_error(nodes.len(), target_index)),
        },
        None => Err(invalid_root_error(nodes.len(), target_index)),
    }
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
        GateNode::True | GateNode::False => return Err(GateError::InternalInvariant),
        GateNode::Leaf(_leaf_ref) => return Err(GateError::InternalInvariant),
        GateNode::Not(_child_index) => return Err(GateError::InternalInvariant),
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
        GateNode::True | GateNode::False => Err(GateError::InternalInvariant),
        GateNode::Leaf(_leaf_ref) => Err(GateError::InternalInvariant),
        GateNode::Not(_child_index) => Err(GateError::InternalInvariant),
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
            None => Err(GateError::InternalInvariant),
        },
        MacroEvalStage::AfterLeft { right } => {
            let left_value: bool = match child_result {
                Some(value) => value,
                None => return Err(GateError::InternalInvariant),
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
                None => return Err(GateError::InternalInvariant),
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
            return Err(GateError::InternalInvariant);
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
/// a concrete iterative `const fn` that evaluates a [`crate::GateRef`] or [`crate::ConstGate`]
/// using an exhaustive consumer `match` expression.
///
/// Optional outer attributes (including doc comments) may precede the function signature so
/// `pub const fn` evaluators satisfy `#![deny(missing_docs)]`.
#[macro_export]
macro_rules! define_const_gate_evaluator {
    (
        $(#[$meta:meta])*
        $vis:vis const fn $fn_name:ident(
            $gate_arg:ident : &$(::)? $($gate_path:ident)::+<$arena_lt:lifetime, $leaf_ty:ty>,
            $ctx_arg:ident : &$ctx_ty:ty $(,)?
        ) -> Result<bool, $(::)? $($err_path:ident)::+>
        where
            |$leaf_pat:ident| $leaf_expr:expr
    ) => {
        $(#[$meta])*
        $vis const fn $fn_name(
            $gate_arg: &$crate::GateRef<$arena_lt, $leaf_ty>,
            $ctx_arg: &$ctx_ty,
        ) -> Result<bool, $crate::GateError> {
            $crate::define_const_gate_evaluator!(
                @eval_gate_ref
                $gate_arg,
                $leaf_ty,
                $leaf_pat,
                $leaf_expr
            )
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis const fn $fn_name:ident<$($fn_lt:lifetime),+ $(,)?> (
            $gate_arg:ident : &$($gate_ref_lt:lifetime)? $(::)? $($gate_path:ident)::+<$arena_lt:lifetime, $leaf_ty:ty>,
            $ctx_arg:ident : &$($ctx_lt:lifetime)? $ctx_ty:ty $(,)?
        ) -> Result<bool, $(::)? $($err_path:ident)::+>
        where
            |$leaf_pat:ident| $leaf_expr:expr
    ) => {
        $(#[$meta])*
        $vis const fn $fn_name<$($fn_lt),+>(
            $gate_arg: &$($gate_ref_lt)? $crate::GateRef<$arena_lt, $leaf_ty>,
            $ctx_arg: &$($ctx_lt)? $ctx_ty,
        ) -> Result<bool, $crate::GateError> {
            $crate::define_const_gate_evaluator!(
                @eval_gate_ref
                $gate_arg,
                $leaf_ty,
                $leaf_pat,
                $leaf_expr
            )
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis const fn $fn_name:ident(
            $gate_arg:ident : &$(::)? $($gate_path:ident)::+<$leaf_ty:ty, $node_count:tt>,
            $ctx_arg:ident : &$ctx_ty:ty $(,)?
        ) -> Result<bool, $(::)? $($err_path:ident)::+>
        where
            |$leaf_pat:ident| $leaf_expr:expr
    ) => {
        $(#[$meta])*
        $vis const fn $fn_name(
            $gate_arg: &$crate::ConstGate<$leaf_ty, $node_count>,
            $ctx_arg: &$ctx_ty,
        ) -> Result<bool, $crate::GateError> {
            let gate_ref_val: $crate::GateRef<'_, $leaf_ty> = $gate_arg.as_gate_ref_const();
            $crate::define_const_gate_evaluator!(
                @eval_gate_ref
                &gate_ref_val,
                $leaf_ty,
                $leaf_pat,
                $leaf_expr
            )
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis const fn $fn_name:ident<const $const_n:ident : usize $(,)?> (
            $gate_arg:ident : &$(::)? $($gate_path:ident)::+<$leaf_ty:ty, $node_count:tt>,
            $ctx_arg:ident : &$ctx_ty:ty $(,)?
        ) -> Result<bool, $(::)? $($err_path:ident)::+>
        where
            |$leaf_pat:ident| $leaf_expr:expr
    ) => {
        $(#[$meta])*
        $vis const fn $fn_name<const $const_n: usize>(
            $gate_arg: &$crate::ConstGate<$leaf_ty, $node_count>,
            $ctx_arg: &$ctx_ty,
        ) -> Result<bool, $crate::GateError> {
            let gate_ref_val: $crate::GateRef<'_, $leaf_ty> = $gate_arg.as_gate_ref_const();
            $crate::define_const_gate_evaluator!(
                @eval_gate_ref
                &gate_ref_val,
                $leaf_ty,
                $leaf_pat,
                $leaf_expr
            )
        }
    };
    (
        @eval_gate_ref
        $gate_ref:expr,
        $leaf_ty:ty,
        $leaf_pat:ident,
        $leaf_expr:expr
    ) => {{
        let gate_ref: &$crate::GateRef<'_, $leaf_ty> = $gate_ref;
        let nodes: &[$crate::GateNode<$leaf_ty>] = gate_ref.as_const_slice();
        let mut stack: [$crate::__private::MacroEvalFrame; $crate::HARD_STACK_CAP] =
            [$crate::__private::MacroEvalFrame::EMPTY; $crate::HARD_STACK_CAP];
        let mut stack_len: usize = match $crate::__private::const_init_eval(
            nodes,
            gate_ref.depth(),
            gate_ref.root(),
            &mut stack,
        ) {
            Ok(initial_len) => initial_len,
            Err(gate_error) => return Err(gate_error),
        };
        let mut child_result: Option<bool> = None;
        while let Some(leaf_ref) = match $crate::__private::const_next_leaf(
            nodes,
            gate_ref.depth(),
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
            None => Err($crate::GateError::InternalInvariant),
        }
    }};
}

/// Declares a `const fn` policy selector over a consumer's typed domain leaf enum `P` and outcome `O`.
///
/// Because stable Rust 1.95.0 does not support `const` trait methods, this macro generates
/// a concrete iterative `const fn` that evaluates a [`crate::PolicyRef`] or
/// [`crate::ConstPolicy`] in rule order using an exhaustive consumer `match` expression.
///
/// Optional outer attributes (including doc comments) may precede the function signature so
/// `pub const fn` selectors satisfy `#![deny(missing_docs)]`.
#[macro_export]
macro_rules! define_const_policy_selector {
    (
        $(#[$meta:meta])*
        $vis:vis const fn $fn_name:ident<$($fn_lt:lifetime),+ $(,)?> (
            $policy_arg:ident : &$($policy_ref_lt:lifetime)? $(::)? $($policy_path:ident)::+<$arena_lt:lifetime, $leaf_ty:ty, $outcome_ty:ty>,
            $ctx_arg:ident : &$($ctx_lt:lifetime)? $ctx_ty:ty $(,)?
        ) -> Result<(&$ret_lt:lifetime $ret_outcome_ty:ty, $(::)? $($source_path:ident)::+), $(::)? $($err_path:ident)::+>
        where
            |$leaf_pat:ident| $leaf_expr:expr
    ) => {
        $(#[$meta])*
        $vis const fn $fn_name<$($fn_lt),+>(
            $policy_arg: &$($policy_ref_lt)? $crate::PolicyRef<$arena_lt, $leaf_ty, $outcome_ty>,
            $ctx_arg: &$($ctx_lt)? $ctx_ty,
        ) -> Result<(&$ret_lt $ret_outcome_ty, $crate::SelectionSource), $crate::GateError> {
            $crate::define_const_policy_selector!(
                @select_with_source_parts
                $policy_arg.as_const_nodes(),
                $policy_arg.as_const_rules(),
                $policy_arg.fallback(),
                $policy_arg.max_depth(),
                $leaf_ty,
                $outcome_ty,
                $leaf_pat,
                $leaf_expr
            )
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis const fn $fn_name:ident<$($fn_lt:lifetime),+ $(,)?> (
            $policy_arg:ident : &$($policy_ref_lt:lifetime)? $(::)? $($policy_path:ident)::+<$arena_lt:lifetime, $leaf_ty:ty, $outcome_ty:ty>,
            $ctx_arg:ident : &$($ctx_lt:lifetime)? $ctx_ty:ty $(,)?
        ) -> Result<&$ret_lt:lifetime $ret_outcome_ty:ty, $(::)? $($err_path:ident)::+>
        where
            |$leaf_pat:ident| $leaf_expr:expr
    ) => {
        $(#[$meta])*
        $vis const fn $fn_name<$($fn_lt),+>(
            $policy_arg: &$($policy_ref_lt)? $crate::PolicyRef<$arena_lt, $leaf_ty, $outcome_ty>,
            $ctx_arg: &$($ctx_lt)? $ctx_ty,
        ) -> Result<&$ret_lt $ret_outcome_ty, $crate::GateError> {
            match $crate::define_const_policy_selector!(
                @select_with_source_parts
                $policy_arg.as_const_nodes(),
                $policy_arg.as_const_rules(),
                $policy_arg.fallback(),
                $policy_arg.max_depth(),
                $leaf_ty,
                $outcome_ty,
                $leaf_pat,
                $leaf_expr
            ) {
                Ok((outcome, _selection_source)) => Ok(outcome),
                Err(gate_error) => Err(gate_error),
            }
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis const fn $fn_name:ident<$($fn_lt:lifetime),+ $(,)?> (
            $policy_arg:ident : &$($policy_ref_lt:lifetime)? $(::)? $($policy_path:ident)::+<$leaf_ty:ty, $outcome_ty:ty, $node_count:tt, $rule_count:tt>,
            $ctx_arg:ident : &$($ctx_lt:lifetime)? $ctx_ty:ty $(,)?
        ) -> Result<(&$ret_lt:lifetime $ret_outcome_ty:ty, $(::)? $($source_path:ident)::+), $(::)? $($err_path:ident)::+>
        where
            |$leaf_pat:ident| $leaf_expr:expr
    ) => {
        $(#[$meta])*
        $vis const fn $fn_name<$($fn_lt),+>(
            $policy_arg: &$($policy_ref_lt)? $crate::ConstPolicy<$leaf_ty, $outcome_ty, $node_count, $rule_count>,
            $ctx_arg: &$($ctx_lt)? $ctx_ty,
        ) -> Result<(&$ret_lt $ret_outcome_ty, $crate::SelectionSource), $crate::GateError> {
            let policy_ref: $crate::PolicyRef<'_, $leaf_ty, $outcome_ty> =
                $policy_arg.as_policy_ref_const();
            $crate::define_const_policy_selector!(
                @select_with_source_parts
                policy_ref.as_const_nodes(),
                policy_ref.as_const_rules(),
                $policy_arg.fallback(),
                $policy_arg.max_depth(),
                $leaf_ty,
                $outcome_ty,
                $leaf_pat,
                $leaf_expr
            )
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis const fn $fn_name:ident<$($fn_lt:lifetime),+ $(,)?> (
            $policy_arg:ident : &$($policy_ref_lt:lifetime)? $(::)? $($policy_path:ident)::+<$leaf_ty:ty, $outcome_ty:ty, $node_count:tt, $rule_count:tt>,
            $ctx_arg:ident : &$($ctx_lt:lifetime)? $ctx_ty:ty $(,)?
        ) -> Result<&$ret_lt:lifetime $ret_outcome_ty:ty, $(::)? $($err_path:ident)::+>
        where
            |$leaf_pat:ident| $leaf_expr:expr
    ) => {
        $(#[$meta])*
        $vis const fn $fn_name<$($fn_lt),+>(
            $policy_arg: &$($policy_ref_lt)? $crate::ConstPolicy<$leaf_ty, $outcome_ty, $node_count, $rule_count>,
            $ctx_arg: &$($ctx_lt)? $ctx_ty,
        ) -> Result<&$ret_lt $ret_outcome_ty, $crate::GateError> {
            let policy_ref: $crate::PolicyRef<'_, $leaf_ty, $outcome_ty> =
                $policy_arg.as_policy_ref_const();
            match $crate::define_const_policy_selector!(
                @select_with_source_parts
                policy_ref.as_const_nodes(),
                policy_ref.as_const_rules(),
                $policy_arg.fallback(),
                $policy_arg.max_depth(),
                $leaf_ty,
                $outcome_ty,
                $leaf_pat,
                $leaf_expr
            ) {
                Ok((outcome, _selection_source)) => Ok(outcome),
                Err(gate_error) => Err(gate_error),
            }
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis const fn $fn_name:ident<$($fn_lt:lifetime,)+ const $const_n:ident : usize, const $const_r:ident : usize $(,)?> (
            $policy_arg:ident : &$($policy_ref_lt:lifetime)? $(::)? $($policy_path:ident)::+<$leaf_ty:ty, $outcome_ty:ty, $node_count:tt, $rule_count:tt>,
            $ctx_arg:ident : &$($ctx_lt:lifetime)? $ctx_ty:ty $(,)?
        ) -> Result<(&$ret_lt:lifetime $ret_outcome_ty:ty, $(::)? $($source_path:ident)::+), $(::)? $($err_path:ident)::+>
        where
            |$leaf_pat:ident| $leaf_expr:expr
    ) => {
        $(#[$meta])*
        $vis const fn $fn_name<$($fn_lt,)+ const $const_n: usize, const $const_r: usize>(
            $policy_arg: &$($policy_ref_lt)? $crate::ConstPolicy<$leaf_ty, $outcome_ty, $node_count, $rule_count>,
            $ctx_arg: &$($ctx_lt)? $ctx_ty,
        ) -> Result<(&$ret_lt $ret_outcome_ty, $crate::SelectionSource), $crate::GateError> {
            let policy_ref: $crate::PolicyRef<'_, $leaf_ty, $outcome_ty> =
                $policy_arg.as_policy_ref_const();
            $crate::define_const_policy_selector!(
                @select_with_source_parts
                policy_ref.as_const_nodes(),
                policy_ref.as_const_rules(),
                $policy_arg.fallback(),
                $policy_arg.max_depth(),
                $leaf_ty,
                $outcome_ty,
                $leaf_pat,
                $leaf_expr
            )
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis const fn $fn_name:ident<$($fn_lt:lifetime,)+ const $const_n:ident : usize, const $const_r:ident : usize $(,)?> (
            $policy_arg:ident : &$($policy_ref_lt:lifetime)? $(::)? $($policy_path:ident)::+<$leaf_ty:ty, $outcome_ty:ty, $node_count:tt, $rule_count:tt>,
            $ctx_arg:ident : &$($ctx_lt:lifetime)? $ctx_ty:ty $(,)?
        ) -> Result<&$ret_lt:lifetime $ret_outcome_ty:ty, $(::)? $($err_path:ident)::+>
        where
            |$leaf_pat:ident| $leaf_expr:expr
    ) => {
        $(#[$meta])*
        $vis const fn $fn_name<$($fn_lt,)+ const $const_n: usize, const $const_r: usize>(
            $policy_arg: &$($policy_ref_lt)? $crate::ConstPolicy<$leaf_ty, $outcome_ty, $node_count, $rule_count>,
            $ctx_arg: &$($ctx_lt)? $ctx_ty,
        ) -> Result<&$ret_lt $ret_outcome_ty, $crate::GateError> {
            let policy_ref: $crate::PolicyRef<'_, $leaf_ty, $outcome_ty> =
                $policy_arg.as_policy_ref_const();
            match $crate::define_const_policy_selector!(
                @select_with_source_parts
                policy_ref.as_const_nodes(),
                policy_ref.as_const_rules(),
                $policy_arg.fallback(),
                $policy_arg.max_depth(),
                $leaf_ty,
                $outcome_ty,
                $leaf_pat,
                $leaf_expr
            ) {
                Ok((outcome, _selection_source)) => Ok(outcome),
                Err(gate_error) => Err(gate_error),
            }
        }
    };
    (
        @select_with_source_parts
        $nodes_expr:expr,
        $rules_expr:expr,
        $fallback_expr:expr,
        $max_depth_expr:expr,
        $leaf_ty:ty,
        $outcome_ty:ty,
        $leaf_pat:ident,
        $leaf_expr:expr
    ) => {
        'select_policy: {
            let nodes: &[$crate::GateNode<$leaf_ty>] = $nodes_expr;
            let max_depth: u16 = $max_depth_expr;
            let mut stack: [$crate::__private::MacroEvalFrame; $crate::HARD_STACK_CAP] =
                [$crate::__private::MacroEvalFrame::EMPTY; $crate::HARD_STACK_CAP];
            let mut remaining_rules: &[$crate::PolicyRule<$outcome_ty>] = $rules_expr;
            let mut rule_index: usize = 0;
            while let Some((rule, tail_rules)) = remaining_rules.split_first() {
                let mut stack_len: usize = match $crate::__private::const_init_eval(
                    nodes,
                    max_depth,
                    rule.gate_root,
                    &mut stack,
                ) {
                    Ok(initial_len) => initial_len,
                    Err(gate_error) => break 'select_policy Err(gate_error),
                };
                let mut child_result: Option<bool> = None;
                while let Some(leaf_ref) = match $crate::__private::const_next_leaf(
                    nodes,
                    max_depth,
                    &mut stack,
                    &mut stack_len,
                    &mut child_result,
                ) {
                    Ok(maybe_leaf) => maybe_leaf,
                    Err(gate_error) => break 'select_policy Err(gate_error),
                } {
                    let leaf_result: bool = {
                        let $leaf_pat: &$leaf_ty = leaf_ref;
                        $leaf_expr
                    };
                    child_result = Some(leaf_result);
                }
                let matched: bool = match child_result {
                    Some(final_value) => final_value,
                    None => break 'select_policy Err($crate::GateError::InternalInvariant),
                };
                if matched {
                    break 'select_policy Ok((
                        &rule.outcome,
                        $crate::SelectionSource::Rule(rule_index),
                    ));
                }
                rule_index = match rule_index.checked_add(1) {
                    Some(next_index) => next_index,
                    None => break 'select_policy Err($crate::GateError::CountOverflow),
                };
                remaining_rules = tail_rules;
            }
            Ok(($fallback_expr, $crate::SelectionSource::Fallback))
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
            let is_expected: u8 = match ($actual, 0_u8) {
                ($expected, 0_u8) => 1_u8,
                _ => 0_u8,
            };
            assert!(is_expected == 1_u8);
        };
    };
}

/// Declares a compile-time validated `const` [`GateRef<'static, P>`](crate::GateRef) without manual node indexing.
///
/// Supports all 11 boolean operators (`true`, `false`, `leaf(expr)`, `not(a)`, `and(a, b)`,
/// `or(a, b)`, `xor(a, b)`, `nand(a, b)`, `nor(a, b)`, `implies(a, b)`, `xnor(a, b)`) plus
/// n-ary `all(a, b, ...)` and `any(a, b, ...)`.
///
/// The macro computes flat topological indices automatically and validates the arena at compile
/// time via [`crate::GateRef::from_slice_const_checked`].
///
/// # Example
///
/// ```
/// use gate_policy::{const_gate, GateError};
///
/// #[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// enum Feature {
///     SignedIn,
///     Suspended,
///     Admin,
/// }
///
/// const_gate! {
///     /// Allows access for active signed-in users or admins.
///     pub const CAN_ENTER: Feature => any(
///         all(leaf(Feature::SignedIn), not(leaf(Feature::Suspended))),
///         leaf(Feature::Admin),
///     );
/// }
///
/// # fn main() -> Result<(), GateError> {
/// assert!(CAN_ENTER.evaluate(|feature: &Feature| matches!(feature, Feature::SignedIn))?);
/// assert!(!CAN_ENTER.evaluate(|feature: &Feature| matches!(
///     feature,
///     Feature::SignedIn | Feature::Suspended
/// ))?);
/// # Ok(())
/// # }
/// ```
#[macro_export]
macro_rules! const_gate {
    (
        $(#[$meta:meta])*
        $vis:vis const $name:ident : $leaf_ty:ty => $($expr:tt)+
    ) => {
        $crate::const_gate!(
            @strip_semi
            header: [ [ $(#[$meta])* ] [ $vis ] $name [ $leaf_ty ] ]
            expr: [ $($expr)+ ]
        );
    };
    (
        @strip_semi
        header: $header:tt
        expr: [ true $(;)? ]
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval true] ]
            vals: []
            nodes: []
            ticks: []
            cont: [ @finish_gate $header ]
        );
    };
    (
        @strip_semi
        header: $header:tt
        expr: [ false $(;)? ]
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval false] ]
            vals: []
            nodes: []
            ticks: []
            cont: [ @finish_gate $header ]
        );
    };
    (
        @strip_semi
        header: $header:tt
        expr: [ $op:ident ( $($args:tt)* ) $(;)? ]
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval $op ( $($args)* )] ]
            vals: []
            nodes: []
            ticks: []
            cont: [ @finish_gate $header ]
        );
    };
    (
        @strip_semi
        header: $header:tt
        expr: [ ( $($inner:tt)* ) $(;)? ]
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval ( $($inner)* )] ]
            vals: []
            nodes: []
            ticks: []
            cont: [ @finish_gate $header ]
        );
    };

    // --- Work stack empty: invoke continuation ---
    (
        @eval
        work: []
        vals: [ [ $($root_ticks:tt)* ] ]
        nodes: [ $($nodes:expr,)* ]
        ticks: [ $($ticks:tt)* ]
        cont: [ @finish_gate [ [ $(#[$meta:meta])* ] [ $vis:vis ] $name:ident [ $leaf_ty:ty ] ] ]
    ) => {
        $(#[$meta])*
        $vis const $name: $crate::GateRef<'static, $leaf_ty> = {
            const NODES: &[$crate::GateNode<$leaf_ty>] = &[
                $( $nodes, )*
            ];
            $crate::GateRef::from_slice_const_checked(
                NODES,
                $crate::NodeIndex::new(0_u32 $( .saturating_add($root_ticks) )*),
            )
        };
    };
    (
        @eval
        work: []
        vals: [ [ $($root_ticks:tt)* ] ]
        nodes: [ $($nodes:expr,)* ]
        ticks: [ $($ticks:tt)* ]
        cont: [ @finish_policy_rule $header:tt [ $outcome:expr ] [ $($rules:tt)* ] [ $($rest_body:tt)* ] ]
    ) => {
        $crate::const_policy!(
            @after_rule
            header: $header
            nodes: [ $($nodes,)* ]
            ticks: [ $($ticks)* ]
            rules: [ $($rules)* ( [ $($root_ticks)* ] , $outcome ) ]
            body: [ $($rest_body)* ]
        );
    };

    // --- Unwrap parenthesized expression ---
    (
        @eval
        work: [ [eval ( $($inner:tt)* )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval $($inner)*] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };

    // --- Nullary operators: true, false, leaf(expr) ---
    (
        @eval
        work: [ [eval true] $($rest_work:tt)* ]
        vals: [ $($vals:tt)* ]
        nodes: [ $($nodes:expr,)* ]
        ticks: [ $($ticks:tt)* ]
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ $($rest_work)* ]
            vals: [ [ $($ticks)* ] $($vals)* ]
            nodes: [ $($nodes,)* $crate::GateNode::True, ]
            ticks: [ $($ticks)* 1_u32 ]
            cont: $cont
        );
    };
    (
        @eval
        work: [ [eval false] $($rest_work:tt)* ]
        vals: [ $($vals:tt)* ]
        nodes: [ $($nodes:expr,)* ]
        ticks: [ $($ticks:tt)* ]
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ $($rest_work)* ]
            vals: [ [ $($ticks)* ] $($vals)* ]
            nodes: [ $($nodes,)* $crate::GateNode::False, ]
            ticks: [ $($ticks)* 1_u32 ]
            cont: $cont
        );
    };
    (
        @eval
        work: [ [eval leaf ( $leaf_expr:expr $(,)? )] $($rest_work:tt)* ]
        vals: [ $($vals:tt)* ]
        nodes: [ $($nodes:expr,)* ]
        ticks: [ $($ticks:tt)* ]
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ $($rest_work)* ]
            vals: [ [ $($ticks)* ] $($vals)* ]
            nodes: [ $($nodes,)* $crate::GateNode::Leaf($leaf_expr), ]
            ticks: [ $($ticks)* 1_u32 ]
            cont: $cont
        );
    };

    // --- Unary operator: not(a) ---
    (
        @eval
        work: [ [eval not ( $($inner:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @strip_unary_comma
            inner: [ $($inner)+ ]
            rest_work: [ $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @strip_unary_comma
        inner: [ true $(,)? ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval true] [emit_not] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @strip_unary_comma
        inner: [ false $(,)? ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval false] [emit_not] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @strip_unary_comma
        inner: [ $op:ident ( $($args:tt)* ) $(,)? ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval $op ( $($args)* )] [emit_not] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @strip_unary_comma
        inner: [ ( $($grouped:tt)* ) $(,)? ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval ( $($grouped)* )] [emit_not] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [emit_not] $($rest_work:tt)* ]
        vals: [ [ $($child:tt)* ] $($rest_vals:tt)* ]
        nodes: [ $($nodes:expr,)* ]
        ticks: [ $($ticks:tt)* ]
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ $($rest_work)* ]
            vals: [ [ $($ticks)* ] $($rest_vals)* ]
            nodes: [
                $($nodes,)*
                $crate::GateNode::Not(
                    $crate::NodeIndex::new(0_u32 $( .saturating_add($child) )*)
                ),
            ]
            ticks: [ $($ticks)* 1_u32 ]
            cont: $cont
        );
    };

    // --- Binary operators: and, or, xor, nand, nor, implies, xnor ---
    (
        @eval
        work: [ [eval and ( $($args:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @split_bin_first
            variant: And
            args: [ $($args)+ ]
            rest_work: [ $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [eval or ( $($args:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @split_bin_first
            variant: Or
            args: [ $($args)+ ]
            rest_work: [ $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [eval xor ( $($args:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @split_bin_first
            variant: Xor
            args: [ $($args)+ ]
            rest_work: [ $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [eval nand ( $($args:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @split_bin_first
            variant: Nand
            args: [ $($args)+ ]
            rest_work: [ $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [eval nor ( $($args:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @split_bin_first
            variant: Nor
            args: [ $($args)+ ]
            rest_work: [ $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [eval implies ( $($args:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @split_bin_first
            variant: Implies
            args: [ $($args)+ ]
            rest_work: [ $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [eval xnor ( $($args:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @split_bin_first
            variant: Xnor
            args: [ $($args)+ ]
            rest_work: [ $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };

    (
        @split_bin_first
        variant: $variant:ident
        args: [ true , $($rest:tt)+ ]
        rest_work: $rest_work:tt
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @split_bin_second
            variant: $variant
            first: [ true ]
            second: [ $($rest)+ ]
            rest_work: $rest_work
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @split_bin_first
        variant: $variant:ident
        args: [ false , $($rest:tt)+ ]
        rest_work: $rest_work:tt
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @split_bin_second
            variant: $variant
            first: [ false ]
            second: [ $($rest)+ ]
            rest_work: $rest_work
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @split_bin_first
        variant: $variant:ident
        args: [ $op:ident ( $($a:tt)* ) , $($rest:tt)+ ]
        rest_work: $rest_work:tt
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @split_bin_second
            variant: $variant
            first: [ $op ( $($a)* ) ]
            second: [ $($rest)+ ]
            rest_work: $rest_work
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @split_bin_first
        variant: $variant:ident
        args: [ ( $($grouped:tt)* ) , $($rest:tt)+ ]
        rest_work: $rest_work:tt
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @split_bin_second
            variant: $variant
            first: [ ( $($grouped)* ) ]
            second: [ $($rest)+ ]
            rest_work: $rest_work
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };

    (
        @split_bin_second
        variant: $variant:ident
        first: [ $($first:tt)+ ]
        second: [ true $(,)? ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval $($first)+] [eval true] [emit_bin $variant] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @split_bin_second
        variant: $variant:ident
        first: [ $($first:tt)+ ]
        second: [ false $(,)? ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval $($first)+] [eval false] [emit_bin $variant] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @split_bin_second
        variant: $variant:ident
        first: [ $($first:tt)+ ]
        second: [ $op:ident ( $($a:tt)* ) $(,)? ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval $($first)+] [eval $op ( $($a)* )] [emit_bin $variant] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @split_bin_second
        variant: $variant:ident
        first: [ $($first:tt)+ ]
        second: [ ( $($grouped:tt)* ) $(,)? ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval $($first)+] [eval ( $($grouped)* )] [emit_bin $variant] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };

    (
        @eval
        work: [ [emit_bin $variant:ident] $($rest_work:tt)* ]
        vals: [ [ $($right:tt)* ] [ $($left:tt)* ] $($rest_vals:tt)* ]
        nodes: [ $($nodes:expr,)* ]
        ticks: [ $($ticks:tt)* ]
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ $($rest_work)* ]
            vals: [ [ $($ticks)* ] $($rest_vals)* ]
            nodes: [
                $($nodes,)*
                $crate::GateNode::$variant(
                    $crate::NodeIndex::new(0_u32 $( .saturating_add($left) )*),
                    $crate::NodeIndex::new(0_u32 $( .saturating_add($right) )*),
                ),
            ]
            ticks: [ $($ticks)* 1_u32 ]
            cont: $cont
        );
    };

    // --- N-ary operators: all(...), any(...) ---
    (
        @eval
        work: [ [eval all ()] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval true] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [eval any ()] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval false] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [eval all ( $($args:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @fold_start
            variant: And
            args: [ $($args)+ ]
            rest_work: [ $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [eval any ( $($args:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @fold_start
            variant: Or
            args: [ $($args)+ ]
            rest_work: [ $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };

    // Multi-item @fold_start (must precede single-item arms)
    (
        @fold_start
        variant: $variant:ident
        args: [ true , $($more:tt)+ ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval true] [fold $variant ( $($more)+ )] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @fold_start
        variant: $variant:ident
        args: [ false , $($more:tt)+ ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval false] [fold $variant ( $($more)+ )] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @fold_start
        variant: $variant:ident
        args: [ $op:ident ( $($a:tt)* ) , $($more:tt)+ ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval $op ( $($a)* )] [fold $variant ( $($more)+ )] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @fold_start
        variant: $variant:ident
        args: [ ( $($grouped:tt)* ) , $($more:tt)+ ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval ( $($grouped)* )] [fold $variant ( $($more)+ )] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };

    // Single-item @fold_start
    (
        @fold_start
        variant: $variant:ident
        args: [ true $(,)? ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval true] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @fold_start
        variant: $variant:ident
        args: [ false $(,)? ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval false] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @fold_start
        variant: $variant:ident
        args: [ $op:ident ( $($a:tt)* ) $(,)? ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval $op ( $($a)* )] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @fold_start
        variant: $variant:ident
        args: [ ( $($grouped:tt)* ) $(,)? ]
        rest_work: [ $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval ( $($grouped)* )] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };

    // Multi-item [fold ...] (must precede single-item arms)
    (
        @eval
        work: [ [fold $variant:ident ( true , $($more:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval true] [emit_bin $variant] [fold $variant ( $($more)+ )] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [fold $variant:ident ( false , $($more:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval false] [emit_bin $variant] [fold $variant ( $($more)+ )] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [fold $variant:ident ( $op:ident ( $($a:tt)* ) , $($more:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval $op ( $($a)* )] [emit_bin $variant] [fold $variant ( $($more)+ )] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [fold $variant:ident ( ( $($grouped:tt)* ) , $($more:tt)+ )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval ( $($grouped)* )] [emit_bin $variant] [fold $variant ( $($more)+ )] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };

    // Single-item [fold ...]
    (
        @eval
        work: [ [fold $variant:ident ( true $(,)? )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval true] [emit_bin $variant] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [fold $variant:ident ( false $(,)? )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval false] [emit_bin $variant] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [fold $variant:ident ( $op:ident ( $($a:tt)* ) $(,)? )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval $op ( $($a)* )] [emit_bin $variant] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
    (
        @eval
        work: [ [fold $variant:ident ( ( $($grouped:tt)* ) $(,)? )] $($rest_work:tt)* ]
        vals: $vals:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        cont: $cont:tt
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval ( $($grouped)* )] [emit_bin $variant] $($rest_work)* ]
            vals: $vals
            nodes: $nodes
            ticks: $ticks
            cont: $cont
        );
    };
}

/// Declares a compile-time validated `const` [`PolicyRef<'static, P, O>`](crate::PolicyRef) without manual node indexing.
///
/// Each rule pairs a declarative boolean gate expression (supporting all 11 operators plus
/// `all(...)` and `any(...)`) with a typed outcome `O`, ending with a mandatory explicit
/// `fallback: expr` (or `fallback => expr`) clause.
///
/// The macro computes flat topological indices across the shared node arena automatically and
/// validates the policy at compile time via [`crate::PolicyRef::from_slices_const_checked`].
///
/// # Example
///
/// ```
/// use gate_policy::{const_policy, GateError, SelectionSource};
///
/// #[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// enum Feature {
///     SignedIn,
///     Suspended,
///     Admin,
/// }
///
/// #[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// enum Access {
///     Allow,
///     Deny,
/// }
///
/// const_policy! {
///     /// Ordered access policy with mandatory fallback.
///     pub const ACCESS_POLICY: Feature => Access {
///         leaf(Feature::Admin) => Access::Allow,
///         all(leaf(Feature::SignedIn), not(leaf(Feature::Suspended))) => Access::Allow,
///         fallback: Access::Deny,
///     }
/// }
///
/// # fn main() -> Result<(), GateError> {
/// let decision: (&Access, SelectionSource) =
///     ACCESS_POLICY.select_first_with_source(|feature: &Feature| {
///         matches!(feature, Feature::SignedIn)
///     })?;
/// assert_eq!(decision, (&Access::Allow, SelectionSource::Rule(1)));
/// # Ok(())
/// # }
/// ```
#[macro_export]
macro_rules! const_policy {
    (
        $(#[$meta:meta])*
        $vis:vis const $name:ident : $leaf_ty:ty => $outcome_ty:ty {
            fallback : $fallback:expr $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis const $name: $crate::PolicyRef<'static, $leaf_ty, $outcome_ty> = {
            const NODES: &[$crate::GateNode<$leaf_ty>] = &[];
            const RULES: &[$crate::PolicyRule<$outcome_ty>] = &[];
            $crate::PolicyRef::from_slices_const_checked(
                NODES,
                RULES,
                $fallback,
            )
        };
    };
    (
        $(#[$meta:meta])*
        $vis:vis const $name:ident : $leaf_ty:ty => $outcome_ty:ty {
            fallback => $fallback:expr $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis const $name: $crate::PolicyRef<'static, $leaf_ty, $outcome_ty> = {
            const NODES: &[$crate::GateNode<$leaf_ty>] = &[];
            const RULES: &[$crate::PolicyRule<$outcome_ty>] = &[];
            $crate::PolicyRef::from_slices_const_checked(
                NODES,
                RULES,
                $fallback,
            )
        };
    };
    (
        $(#[$meta:meta])*
        $vis:vis const $name:ident : $leaf_ty:ty => $outcome_ty:ty {
            $($body:tt)+
        }
    ) => {
        $crate::const_policy!(
            @parse
            header: [ [ $(#[$meta])* ] [ $vis ] $name [ $leaf_ty ] [ $outcome_ty ] ]
            nodes: []
            ticks: []
            rules: []
            body: [ $($body)+ ]
        );
    };

    // --- Finalize on `fallback: expr` or `fallback => expr` ---
    (
        @parse
        header: [ [ $(#[$meta:meta])* ] [ $vis:vis ] $name:ident [ $leaf_ty:ty ] [ $outcome_ty:ty ] ]
        nodes: [ $($nodes:expr,)* ]
        ticks: [ $($ticks:tt)* ]
        rules: [ $( ( [ $($rule_root:tt)* ] , $rule_outcome:expr ) )+ ]
        body: [ fallback : $fallback:expr $(,)? ]
    ) => {
        $(#[$meta])*
        $vis const $name: $crate::PolicyRef<'static, $leaf_ty, $outcome_ty> = {
            const NODES: &[$crate::GateNode<$leaf_ty>] = &[
                $( $nodes, )*
            ];
            const RULES: &[$crate::PolicyRule<$outcome_ty>] = &[
                $(
                    $crate::PolicyRule::new(
                        $crate::NodeIndex::new(0_u32 $( .saturating_add($rule_root) )*),
                        $rule_outcome,
                    ),
                )+
            ];
            $crate::PolicyRef::from_slices_const_checked(
                NODES,
                RULES,
                $fallback,
            )
        };
    };
    (
        @parse
        header: [ [ $(#[$meta:meta])* ] [ $vis:vis ] $name:ident [ $leaf_ty:ty ] [ $outcome_ty:ty ] ]
        nodes: [ $($nodes:expr,)* ]
        ticks: [ $($ticks:tt)* ]
        rules: [ $( ( [ $($rule_root:tt)* ] , $rule_outcome:expr ) )+ ]
        body: [ fallback => $fallback:expr $(,)? ]
    ) => {
        $(#[$meta])*
        $vis const $name: $crate::PolicyRef<'static, $leaf_ty, $outcome_ty> = {
            const NODES: &[$crate::GateNode<$leaf_ty>] = &[
                $( $nodes, )*
            ];
            const RULES: &[$crate::PolicyRule<$outcome_ty>] = &[
                $(
                    $crate::PolicyRule::new(
                        $crate::NodeIndex::new(0_u32 $( .saturating_add($rule_root) )*),
                        $rule_outcome,
                    ),
                )+
            ];
            $crate::PolicyRef::from_slices_const_checked(
                NODES,
                RULES,
                $fallback,
            )
        };
    };

    // --- Parse one rule: `gate_expr => outcome_expr, rest...` ---
    (
        @parse
        header: $header:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        rules: $rules:tt
        body: [ true => $outcome:expr , $($rest_body:tt)+ ]
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval true] ]
            vals: []
            nodes: $nodes
            ticks: $ticks
            cont: [ @finish_policy_rule $header [ $outcome ] $rules [ $($rest_body)+ ] ]
        );
    };
    (
        @parse
        header: $header:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        rules: $rules:tt
        body: [ false => $outcome:expr , $($rest_body:tt)+ ]
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval false] ]
            vals: []
            nodes: $nodes
            ticks: $ticks
            cont: [ @finish_policy_rule $header [ $outcome ] $rules [ $($rest_body)+ ] ]
        );
    };
    (
        @parse
        header: $header:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        rules: $rules:tt
        body: [ $op:ident ( $($args:tt)* ) => $outcome:expr , $($rest_body:tt)+ ]
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval $op ( $($args)* )] ]
            vals: []
            nodes: $nodes
            ticks: $ticks
            cont: [ @finish_policy_rule $header [ $outcome ] $rules [ $($rest_body)+ ] ]
        );
    };
    (
        @parse
        header: $header:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        rules: $rules:tt
        body: [ ( $($grouped:tt)* ) => $outcome:expr , $($rest_body:tt)+ ]
    ) => {
        $crate::const_gate!(
            @eval
            work: [ [eval ( $($grouped)* )] ]
            vals: []
            nodes: $nodes
            ticks: $ticks
            cont: [ @finish_policy_rule $header [ $outcome ] $rules [ $($rest_body)+ ] ]
        );
    };

    // --- Callback from `const_gate!(@eval ...)` after lowering one rule ---
    (
        @after_rule
        header: $header:tt
        nodes: $nodes:tt
        ticks: $ticks:tt
        rules: $rules:tt
        body: $body:tt
    ) => {
        $crate::const_policy!(
            @parse
            header: $header
            nodes: $nodes
            ticks: $ticks
            rules: $rules
            body: $body
        );
    };
}
