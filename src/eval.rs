//! Iterative short-circuit evaluators for validated [`Gate`] arenas.

mod memoized;

use core::convert::Infallible;

use crate::arena::Gate;
use crate::models::{EvalFrame, EvalStage, GateError, GateNode, HARD_STACK_CAP, NodeIndex};

/// Builds a [`GateError::StackCapacityExceeded`] from `required_depth` and `scratch_len`.
fn stack_capacity_error(required_depth: u16, scratch_len: usize) -> GateError {
    let capacity: u16 = u16::try_from(scratch_len).unwrap_or(u16::MAX);
    GateError::StackCapacityExceeded { required_depth, capacity }
}

/// Looks up `index` inside `nodes` without unchecked indexing or `as` casts.
fn get_node<Predicate>(
    nodes: &[GateNode<Predicate>],
    index: NodeIndex,
) -> Result<&GateNode<Predicate>, GateError> {
    let node_count: u32 = u32::try_from(nodes.len()).unwrap_or(u32::MAX);
    let maybe_node: Option<&GateNode<Predicate>> = match usize::try_from(index.get()) {
        Ok(raw_index) => nodes.get(raw_index),
        Err(_overflow) => None,
    };
    match maybe_node {
        Some(node) => Ok(node),
        None => Err(GateError::InvalidRootIndex { root_index: index.get(), node_count }),
    }
}

/// Pushes an `EvalStage::Enter` frame for `node_index` onto `scratch`.
fn push_frame(
    scratch: &mut [EvalFrame],
    stack_len: &mut usize,
    node_index: NodeIndex,
    required_depth: u16,
) -> Result<(), GateError> {
    let next_len: usize = stack_len.checked_add(1).ok_or(GateError::CountOverflow)?;
    let scratch_len: usize = scratch.len();
    let slot: &mut EvalFrame = scratch
        .get_mut(*stack_len)
        .ok_or_else(|| stack_capacity_error(required_depth, scratch_len))?;
    *slot = EvalFrame { node_index, stage: EvalStage::Enter };
    *stack_len = next_len;
    Ok(())
}

/// Updates the frame at `top_index` to `next_stage` and pushes `child_index`.
fn advance_and_push(
    scratch: &mut [EvalFrame],
    top_index: usize,
    next_stage: EvalStage,
    stack_len: &mut usize,
    child_index: NodeIndex,
    required_depth: u16,
) -> Result<(), GateError> {
    let scratch_len: usize = scratch.len();
    let frame: &mut EvalFrame = scratch
        .get_mut(top_index)
        .ok_or_else(|| stack_capacity_error(required_depth, scratch_len))?;
    frame.stage = next_stage;
    push_frame(scratch, stack_len, child_index, required_depth)
}

/// Evaluates left-to-right short-circuiting for a binary `GateNode` after its left child resolves.
fn binary_short_circuit<Predicate>(
    node: &GateNode<Predicate>,
    left_value: bool,
) -> Result<Option<bool>, GateError> {
    match node {
        GateNode::And(_, _) => {
            if left_value {
                Ok(None)
            } else {
                Ok(Some(false))
            }
        }
        GateNode::Or(_, _) => {
            if left_value {
                Ok(Some(true))
            } else {
                Ok(None)
            }
        }
        GateNode::Nand(_, _) | GateNode::Implies(_, _) => {
            if left_value {
                Ok(None)
            } else {
                Ok(Some(true))
            }
        }
        GateNode::Nor(_, _) => {
            if left_value {
                Ok(Some(false))
            } else {
                Ok(None)
            }
        }
        GateNode::Xor(_, _) | GateNode::Xnor(_, _) => Ok(None),
        GateNode::True | GateNode::False | GateNode::Leaf(_) | GateNode::Not(_) => {
            Err(GateError::InternalInvariant)
        }
    }
}

/// Combines resolved `left_value` and `right_value` according to a binary `GateNode` operator.
fn binary_combine<Predicate>(
    node: &GateNode<Predicate>,
    left_value: bool,
    right_value: bool,
) -> Result<bool, GateError> {
    match node {
        GateNode::And(_, _) => Ok(left_value && right_value),
        GateNode::Or(_, _) => Ok(left_value || right_value),
        GateNode::Xor(_, _) => Ok(left_value ^ right_value),
        GateNode::Nand(_, _) => Ok(!(left_value && right_value)),
        GateNode::Nor(_, _) => Ok(!(left_value || right_value)),
        GateNode::Implies(_, _) => Ok(!left_value || right_value),
        GateNode::Xnor(_, _) => Ok(left_value == right_value),
        GateNode::True | GateNode::False | GateNode::Leaf(_) | GateNode::Not(_) => {
            Err(GateError::InternalInvariant)
        }
    }
}

/// Processes an `EvalStage::Enter` frame, returning `Some(bool)` if the node resolved immediately.
fn step_enter<Predicate, EvalError, EvalFn>(
    node: &GateNode<Predicate>,
    top_index: usize,
    scratch: &mut [EvalFrame],
    stack_len: &mut usize,
    required_depth: u16,
    evaluate_leaf: &mut EvalFn,
) -> Result<Result<Option<bool>, GateError>, EvalError>
where
    EvalFn: FnMut(&Predicate) -> Result<bool, EvalError>,
{
    match node {
        GateNode::True => Ok(Ok(Some(true))),
        GateNode::False => Ok(Ok(Some(false))),
        GateNode::Leaf(leaf) => {
            let leaf_value: bool = evaluate_leaf(leaf)?;
            Ok(Ok(Some(leaf_value)))
        }
        GateNode::Not(child) => {
            let push_outcome: Result<(), GateError> = advance_and_push(
                scratch,
                top_index,
                EvalStage::ApplyNot,
                stack_len,
                *child,
                required_depth,
            );
            match push_outcome {
                Ok(()) => Ok(Ok(None)),
                Err(error) => Ok(Err(error)),
            }
        }
        GateNode::And(left, right)
        | GateNode::Or(left, right)
        | GateNode::Xor(left, right)
        | GateNode::Nand(left, right)
        | GateNode::Nor(left, right)
        | GateNode::Implies(left, right)
        | GateNode::Xnor(left, right) => {
            let push_outcome: Result<(), GateError> = advance_and_push(
                scratch,
                top_index,
                EvalStage::AfterLeft { right: *right },
                stack_len,
                *left,
                required_depth,
            );
            match push_outcome {
                Ok(()) => Ok(Ok(None)),
                Err(error) => Ok(Err(error)),
            }
        }
    }
}

/// Processes an `EvalStage::ApplyNot` frame using `last_value`.
fn step_apply_not(
    top_index: usize,
    stack_len: &mut usize,
    last_value: &mut Option<bool>,
) -> Result<(), GateError> {
    let child_value: bool = (*last_value).ok_or(GateError::InternalInvariant)?;
    *last_value = Some(!child_value);
    *stack_len = top_index;
    Ok(())
}

/// Processes an `EvalStage::AfterLeft` frame using `last_value` and short-circuit rules.
fn step_after_left<Predicate>(
    node: &GateNode<Predicate>,
    top_index: usize,
    right: NodeIndex,
    scratch: &mut [EvalFrame],
    stack_len: &mut usize,
    last_value: &mut Option<bool>,
    required_depth: u16,
) -> Result<(), GateError> {
    let left_value: bool = (*last_value).ok_or(GateError::InternalInvariant)?;
    let short_result: Option<bool> = binary_short_circuit(node, left_value)?;
    match short_result {
        Some(value) => {
            *last_value = Some(value);
            *stack_len = top_index;
            Ok(())
        }
        None => advance_and_push(
            scratch,
            top_index,
            EvalStage::AfterRight { left_value },
            stack_len,
            right,
            required_depth,
        ),
    }
}

/// Processes an `EvalStage::AfterRight` frame using `left_value` and `last_value`.
fn step_after_right<Predicate>(
    node: &GateNode<Predicate>,
    top_index: usize,
    left_value: bool,
    stack_len: &mut usize,
    last_value: &mut Option<bool>,
) -> Result<(), GateError> {
    let right_value: bool = (*last_value).ok_or(GateError::InternalInvariant)?;
    let combined_value: bool = binary_combine(node, left_value, right_value)?;
    *last_value = Some(combined_value);
    *stack_len = top_index;
    Ok(())
}

/// Executes one iterative state-machine transition for the top frame at `top_index`.
fn step_frame<Predicate, EvalError, EvalFn>(
    nodes: &[GateNode<Predicate>],
    top_index: usize,
    scratch: &mut [EvalFrame],
    stack_len: &mut usize,
    last_value: &mut Option<bool>,
    required_depth: u16,
    evaluate_leaf: &mut EvalFn,
) -> Result<Result<(), GateError>, EvalError>
where
    EvalFn: FnMut(&Predicate) -> Result<bool, EvalError>,
{
    let scratch_len: usize = scratch.len();
    let current_frame: EvalFrame = match scratch.get(top_index) {
        Some(frame) => *frame,
        None => return Ok(Err(stack_capacity_error(required_depth, scratch_len))),
    };
    let node: &GateNode<Predicate> = match get_node(nodes, current_frame.node_index) {
        Ok(found) => found,
        Err(error) => return Ok(Err(error)),
    };
    match current_frame.stage {
        EvalStage::Enter => {
            let enter_outcome: Result<Option<bool>, GateError> = step_enter(
                node,
                top_index,
                scratch,
                stack_len,
                required_depth,
                evaluate_leaf,
            )?;
            match enter_outcome {
                Ok(Some(value)) => {
                    *last_value = Some(value);
                    *stack_len = top_index;
                    Ok(Ok(()))
                }
                Ok(None) => Ok(Ok(())),
                Err(error) => Ok(Err(error)),
            }
        }
        EvalStage::ApplyNot => Ok(step_apply_not(top_index, stack_len, last_value)),
        EvalStage::AfterLeft { right } => Ok(step_after_left(
            node,
            top_index,
            right,
            scratch,
            stack_len,
            last_value,
            required_depth,
        )),
        EvalStage::AfterRight { left_value } => Ok(step_after_right(
            node, top_index, left_value, stack_len, last_value,
        )),
    }
}

/// Runs the iterative evaluation loop until `stack_len` reaches zero or an error occurs.
fn run_eval_loop<Predicate, EvalError, EvalFn>(
    nodes: &[GateNode<Predicate>],
    scratch: &mut [EvalFrame],
    stack_len: &mut usize,
    required_depth: u16,
    evaluate_leaf: &mut EvalFn,
) -> Result<Result<bool, GateError>, EvalError>
where
    EvalFn: FnMut(&Predicate) -> Result<bool, EvalError>,
{
    let mut last_value: Option<bool> = None;
    loop {
        match stack_len.checked_sub(1) {
            None => {
                return match last_value {
                    Some(result) => Ok(Ok(result)),
                    None => Ok(Err(GateError::InternalInvariant)),
                };
            }
            Some(top_index) => {
                let step_outcome: Result<(), GateError> = step_frame(
                    nodes,
                    top_index,
                    scratch,
                    stack_len,
                    &mut last_value,
                    required_depth,
                    evaluate_leaf,
                )?;
                let step_error: GateError = match step_outcome {
                    Ok(()) => continue,
                    Err(error) => error,
                };
                return Ok(Err(step_error));
            }
        }
    }
}

/// Evaluates a validated node slice iteratively from `root` using caller-supplied `scratch`.
///
/// # Parameters
///
/// - `nodes`: validated topological slice of [`GateNode`] values.
/// - `root`: root [`NodeIndex`] within `nodes`.
/// - `required_depth`: pre-validated depth of `root`.
/// - `scratch`: caller-owned frame buffer with length `>= required_depth`.
/// - `evaluate_leaf`: fallible leaf predicate callback.
///
/// # Returns
///
/// `Ok(bool)` with the evaluated boolean result.
///
/// # Errors
///
/// Returns `Ok(Err(GateError))` if `scratch` is too small or an index is out of bounds,
/// or `Err(E)` if `evaluate_leaf` returns an error.
pub(crate) fn eval_nodes_with_scratch<P, E, F>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
    required_depth: u16,
    scratch: &mut [EvalFrame],
    evaluate_leaf: &mut F,
) -> Result<Result<bool, GateError>, E>
where
    F: FnMut(&P) -> Result<bool, E>,
{
    let required_len: usize = usize::from(required_depth);
    if scratch.len() < required_len {
        return Ok(Err(stack_capacity_error(required_depth, scratch.len())));
    }
    let mut stack_len: usize = 0;
    match push_frame(scratch, &mut stack_len, root, required_depth) {
        Ok(()) => run_eval_loop(
            nodes,
            scratch,
            &mut stack_len,
            required_depth,
            evaluate_leaf,
        ),
        Err(error) => Ok(Err(error)),
    }
}

impl<P, Storage> Gate<P, Storage>
where
    Storage: AsRef<[GateNode<P>]>,
{
    /// Evaluates each reachable, non-skipped node at most once per call.
    ///
    /// Use a stable predicate for shared subexpressions. The cache keys are node
    /// indices, so distinct leaves with equal payloads still run independently.
    /// Left-to-right short-circuit order is preserved. Time and temporary heap
    /// space are linear in the arena size, even for repeatedly shared branches.
    ///
    /// # Parameters
    ///
    /// - `evaluate_leaf`: returns the truth value of a visited predicate.
    ///
    /// # Returns
    ///
    /// The Boolean result at the gate root.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if the stored root, depth or node references are invalid.
    #[cfg(feature = "alloc")]
    pub fn evaluate_memoized<Evaluator>(&self, evaluate_leaf: Evaluator) -> Result<bool, GateError>
    where
        Evaluator: FnMut(&P) -> bool,
    {
        let mut cache: alloc::vec::Vec<Option<bool>> = alloc::vec![None; self.nodes().len()];
        let mut scratch: alloc::vec::Vec<EvalFrame> =
            alloc::vec![EvalFrame::EMPTY; self.required_scratch_len()];
        self.evaluate_memoized_with_scratch(&mut scratch, &mut cache, evaluate_leaf)
    }

    /// Evaluates the gate iteratively using a fixed stack buffer (`HARD_STACK_CAP = 64`).
    ///
    /// Strict left-to-right short-circuiting applies to `And`, `Or`, `Nand`, `Nor`,
    /// and `Implies`; `Xor` and `Xnor` evaluate both operands.
    ///
    /// # Parameters
    ///
    /// - `evaluate_leaf`: closure returning `bool` for each visited symbolic leaf.
    ///
    /// # Returns
    ///
    /// `Ok(bool)` with the boolean result.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] if `self.depth() > HARD_STACK_CAP`.
    pub fn evaluate<F>(&self, mut evaluate_leaf: F) -> Result<bool, GateError>
    where
        F: FnMut(&P) -> bool,
    {
        let mut scratch: [EvalFrame; HARD_STACK_CAP] = [EvalFrame::EMPTY; HARD_STACK_CAP];
        let outcome: Result<Result<bool, GateError>, Infallible> = eval_nodes_with_scratch(
            self.nodes.as_ref(),
            self.root,
            self.depth,
            &mut scratch,
            &mut |leaf: &P| -> Result<bool, Infallible> { Ok(evaluate_leaf(leaf)) },
        );
        match outcome {
            Ok(inner) => inner,
            Err(never) => match never {},
        }
    }

    /// Evaluates the gate iteratively with a fallible leaf predicate callback.
    ///
    /// # Parameters
    ///
    /// - `evaluate_leaf`: fallible closure returning `Result<bool, E>` per visited leaf.
    ///
    /// # Returns
    ///
    /// `Ok(Ok(bool))` on success, `Ok(Err(GateError))` if stack capacity is exceeded,
    /// or `Err(E)` on the first leaf failure.
    ///
    /// # Errors
    ///
    /// Propagates the first leaf error `E` without evaluating remaining short-circuited leaves.
    pub fn try_evaluate<E, F>(&self, mut evaluate_leaf: F) -> Result<Result<bool, GateError>, E>
    where
        F: FnMut(&P) -> Result<bool, E>,
    {
        let mut scratch: [EvalFrame; HARD_STACK_CAP] = [EvalFrame::EMPTY; HARD_STACK_CAP];
        eval_nodes_with_scratch(
            self.nodes.as_ref(),
            self.root,
            self.depth,
            &mut scratch,
            &mut evaluate_leaf,
        )
    }

    /// Evaluates the gate iteratively using a caller-owned frame buffer for depths `> 64`.
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.depth()`.
    /// - `evaluate_leaf`: closure returning `bool` for each visited symbolic leaf.
    ///
    /// # Returns
    ///
    /// `Ok(bool)` with the evaluated boolean result.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] when `scratch.len() < self.depth()`.
    pub fn evaluate_with_scratch<F>(
        &self,
        scratch: &mut [EvalFrame],
        mut evaluate_leaf: F,
    ) -> Result<bool, GateError>
    where
        F: FnMut(&P) -> bool,
    {
        let outcome: Result<Result<bool, GateError>, Infallible> = eval_nodes_with_scratch(
            self.nodes.as_ref(),
            self.root,
            self.depth,
            scratch,
            &mut |leaf: &P| -> Result<bool, Infallible> { Ok(evaluate_leaf(leaf)) },
        );
        match outcome {
            Ok(inner) => inner,
            Err(never) => match never {},
        }
    }

    /// Evaluates the gate iteratively with a fallible leaf callback using a caller-owned `scratch` buffer.
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.depth()`.
    /// - `evaluate_leaf`: fallible closure returning `Result<bool, E>` per visited leaf.
    ///
    /// # Returns
    ///
    /// `Ok(Ok(bool))` on success, `Ok(Err(GateError))` when `scratch` is too small,
    /// or `Err(E)` on the first leaf failure.
    ///
    /// # Errors
    ///
    /// Propagates the first leaf error `E` without evaluating remaining short-circuited leaves.
    pub fn try_evaluate_with_scratch<E, F>(
        &self,
        scratch: &mut [EvalFrame],
        mut evaluate_leaf: F,
    ) -> Result<Result<bool, GateError>, E>
    where
        F: FnMut(&P) -> Result<bool, E>,
    {
        eval_nodes_with_scratch(
            self.nodes.as_ref(),
            self.root,
            self.depth,
            scratch,
            &mut evaluate_leaf,
        )
    }
}
