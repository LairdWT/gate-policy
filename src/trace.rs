//! Opt-in evaluation tracing and explainability sinks (`no_std` slice sink and `alloc` `Vec` sink).

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::arena::Gate;
use crate::models::{
    EvalFrame, EvalStage, GateError, GateNode, HARD_STACK_CAP, NodeIndex, SelectionSource,
    TraceEvent, TraceEventKind,
};
use crate::policy::{Policy, PolicyRule};

/// Receiver of node-level evaluation events emitted by diagnostic trace evaluators.
pub trait TraceSink {
    /// Records one [`TraceEvent`] emitted during gate or policy evaluation.
    ///
    /// # Parameters
    ///
    /// - `event`: evaluated or short-circuited node record.
    fn record(&mut self, event: TraceEvent);
}

/// Zero-allocation fixed-buffer [`TraceSink`] for `#![no_std]` callers.
#[derive(Debug)]
pub struct SliceTraceSink<'buffer> {
    /// Caller-owned backing slice.
    buffer: &'buffer mut [TraceEvent],
    /// Number of events stored into `buffer`.
    written: usize,
    /// Number of events dropped after `buffer` filled.
    dropped: usize,
}

impl<'buffer> SliceTraceSink<'buffer> {
    /// Wraps a caller-owned slice as a bounded [`TraceSink`].
    ///
    /// # Parameters
    ///
    /// - `buffer`: mutable slice that receives recorded events until full.
    ///
    /// # Returns
    ///
    /// An empty [`SliceTraceSink`] writing into `buffer`.
    #[inline]
    #[must_use]
    pub const fn new(buffer: &'buffer mut [TraceEvent]) -> Self {
        Self { buffer, written: 0, dropped: 0 }
    }

    /// Returns the slice of recorded [`TraceEvent`] items.
    ///
    /// # Returns
    ///
    /// Slice containing the `written` prefix of `buffer`.
    #[inline]
    #[must_use]
    pub fn events(&self) -> &[TraceEvent] {
        match self.buffer.get(..self.written) {
            Some(slice) => slice,
            None => &[],
        }
    }

    /// Returns the number of events dropped because `buffer` was full.
    ///
    /// # Returns
    ///
    /// Count of events that did not fit in `buffer`.
    #[inline]
    #[must_use]
    pub const fn dropped(&self) -> usize {
        self.dropped
    }
}

impl TraceSink for SliceTraceSink<'_> {
    fn record(&mut self, event: TraceEvent) {
        let Some(slot): Option<&mut TraceEvent> = self.buffer.get_mut(self.written) else {
            self.dropped = self.dropped.saturating_add(1);
            return;
        };
        *slot = event;
        self.written = self.written.saturating_add(1);
    }
}

#[cfg(feature = "alloc")]
/// Heap-backed [`TraceSink`] collecting every emitted [`TraceEvent`] into a [`Vec`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VecTraceSink {
    /// Recorded trace events in evaluation order.
    events: Vec<TraceEvent>,
}

#[cfg(feature = "alloc")]
impl VecTraceSink {
    /// Creates an empty [`VecTraceSink`].
    ///
    /// # Returns
    ///
    /// An empty heap-backed trace sink.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { events: Vec::new() }
    }

    /// Returns all recorded [`TraceEvent`] items in evaluation order.
    ///
    /// # Returns
    ///
    /// Borrowed slice of recorded events.
    #[inline]
    #[must_use]
    pub fn events(&self) -> &[TraceEvent] {
        &self.events
    }

    /// Consumes the sink and returns the underlying [`Vec`].
    ///
    /// # Returns
    ///
    /// Owned vector of recorded events.
    #[inline]
    #[must_use]
    pub fn into_events(self) -> Vec<TraceEvent> {
        self.events
    }
}

#[cfg(feature = "alloc")]
impl TraceSink for VecTraceSink {
    fn record(&mut self, event: TraceEvent) {
        self.events.push(event);
    }
}

impl<P, Storage> Gate<P, Storage>
where
    Storage: AsRef<[GateNode<P>]>,
{
    /// Evaluates the gate iteratively while emitting node-level trace records to `sink`.
    ///
    /// # Parameters
    ///
    /// - `evaluate_leaf`: closure evaluating each visited symbolic leaf.
    /// - `sink`: [`TraceSink`] receiving evaluated and short-circuited node events.
    ///
    /// # Returns
    ///
    /// `Ok(bool)` matching [`Gate::evaluate`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] if `self.depth() > HARD_STACK_CAP`.
    pub fn evaluate_trace<F, S>(&self, evaluate_leaf: F, sink: &mut S) -> Result<bool, GateError>
    where
        F: FnMut(&P) -> bool,
        S: TraceSink,
    {
        let mut leaf_evaluator: F = evaluate_leaf;
        let mut scratch: [EvalFrame; HARD_STACK_CAP] = [EvalFrame::EMPTY; HARD_STACK_CAP];
        eval_nodes_traced(
            self.nodes(),
            self.root(),
            self.depth(),
            &mut scratch,
            &mut leaf_evaluator,
            sink,
        )
    }

    /// Evaluates the gate iteratively with caller-owned `scratch` while emitting trace events to `sink`.
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.depth()`.
    /// - `evaluate_leaf`: closure evaluating each visited symbolic leaf.
    /// - `sink`: [`TraceSink`] receiving evaluated and short-circuited node events.
    ///
    /// # Returns
    ///
    /// `Ok(bool)` matching [`Gate::evaluate_with_scratch`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] when `scratch.len() < self.depth()`.
    pub fn evaluate_trace_with_scratch<F, S>(
        &self,
        scratch: &mut [EvalFrame],
        evaluate_leaf: F,
        sink: &mut S,
    ) -> Result<bool, GateError>
    where
        F: FnMut(&P) -> bool,
        S: TraceSink,
    {
        let mut leaf_evaluator: F = evaluate_leaf;
        eval_nodes_traced(
            self.nodes(),
            self.root(),
            self.depth(),
            scratch,
            &mut leaf_evaluator,
            sink,
        )
    }
}

impl<P, O, NodeStorage, RuleStorage> Policy<P, O, NodeStorage, RuleStorage>
where
    NodeStorage: AsRef<[GateNode<P>]>,
    RuleStorage: AsRef<[PolicyRule<O>]>,
{
    /// Selects the first matching rule or fallback while emitting trace events to `sink`.
    ///
    /// # Parameters
    ///
    /// - `evaluate_leaf`: closure evaluating each visited symbolic leaf.
    /// - `sink`: [`TraceSink`] receiving node events for every evaluated rule up to match.
    ///
    /// # Returns
    ///
    /// `Ok((&O, SelectionSource))` naming the winning rule index or `Fallback`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] if `self.max_depth() > HARD_STACK_CAP`.
    pub fn select_first_trace<F, S>(
        &self,
        evaluate_leaf: F,
        sink: &mut S,
    ) -> Result<(&O, SelectionSource), GateError>
    where
        F: FnMut(&P) -> bool,
        S: TraceSink,
    {
        let mut scratch: [EvalFrame; HARD_STACK_CAP] = [EvalFrame::EMPTY; HARD_STACK_CAP];
        self.select_first_trace_with_scratch(&mut scratch, evaluate_leaf, sink)
    }

    /// Selects the first matching rule or fallback with caller-owned `scratch` while emitting trace events to `sink`.
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.max_depth()`.
    /// - `evaluate_leaf`: closure evaluating each visited symbolic leaf.
    /// - `sink`: [`TraceSink`] receiving node events for every evaluated rule up to match.
    ///
    /// # Returns
    ///
    /// `Ok((&O, SelectionSource))` naming the winning rule index or `Fallback`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] when `scratch.len() < self.max_depth()`.
    pub fn select_first_trace_with_scratch<F, S>(
        &self,
        scratch: &mut [EvalFrame],
        evaluate_leaf: F,
        sink: &mut S,
    ) -> Result<(&O, SelectionSource), GateError>
    where
        F: FnMut(&P) -> bool,
        S: TraceSink,
    {
        let max_depth: u16 = self.max_depth();
        let nodes: &[GateNode<P>] = self.nodes();
        let mut leaf_evaluator: F = evaluate_leaf;
        for (rule_index, rule) in self.rules().iter().enumerate() {
            let matched: bool = eval_nodes_traced(
                nodes,
                rule.gate_root,
                max_depth,
                scratch,
                &mut leaf_evaluator,
                sink,
            )?;
            if matched {
                return Ok((&rule.outcome, SelectionSource::Rule(rule_index)));
            }
        }
        Ok((self.fallback(), SelectionSource::Fallback))
    }
}

/// Outcome of advancing one iterative traced evaluation frame.
enum FrameTransition {
    /// Current node produced its boolean result and should be popped.
    Completed {
        /// Evaluated or short-circuited boolean outcome.
        outcome: bool,
        /// Classification for the emitted trace event.
        kind: TraceEventKind,
    },
    /// Current node advances stage and pushes one child frame.
    PushChild {
        /// Updated stage stored on the current parent frame.
        next_stage: EvalStage,
        /// Child node index pushed onto the stack.
        child_index: NodeIndex,
    },
}

/// Resolves a `NodeIndex` within `nodes` without unchecked indexing or `as` casts.
fn resolve_node<P>(nodes: &[GateNode<P>], node_index: NodeIndex) -> Option<&GateNode<P>> {
    match usize::try_from(node_index.get()) {
        Ok(index) => nodes.get(index),
        Err(_overflow) => None,
    }
}

/// Returns whether `node` is a unary `Not` variant.
fn is_not_node<P>(node: &GateNode<P>) -> bool {
    match node {
        GateNode::Not(_) => true,
        GateNode::True
        | GateNode::False
        | GateNode::Leaf(_)
        | GateNode::And(_, _)
        | GateNode::Or(_, _)
        | GateNode::Xor(_, _)
        | GateNode::Nand(_, _)
        | GateNode::Nor(_, _)
        | GateNode::Implies(_, _)
        | GateNode::Xnor(_, _) => false,
    }
}

/// Returns the short-circuit result if `node` short-circuits on `left_value`.
fn short_circuit_outcome<P>(node: &GateNode<P>, left_value: bool) -> Option<bool> {
    match node {
        GateNode::And(_, _) => {
            if left_value {
                None
            } else {
                Some(false)
            }
        }
        GateNode::Or(_, _) => {
            if left_value {
                Some(true)
            } else {
                None
            }
        }
        GateNode::Nand(_, _) | GateNode::Implies(_, _) => {
            if left_value {
                None
            } else {
                Some(true)
            }
        }
        GateNode::Nor(_, _) => {
            if left_value {
                Some(false)
            } else {
                None
            }
        }
        GateNode::True
        | GateNode::False
        | GateNode::Leaf(_)
        | GateNode::Not(_)
        | GateNode::Xor(_, _)
        | GateNode::Xnor(_, _) => None,
    }
}

/// Evaluates a binary `GateNode` from its left and right operand values.
fn eval_binary_node<P>(node: &GateNode<P>, left_value: bool, right_value: bool) -> Option<bool> {
    match node {
        GateNode::And(_, _) => Some(left_value && right_value),
        GateNode::Or(_, _) => Some(left_value || right_value),
        GateNode::Xor(_, _) => Some(left_value ^ right_value),
        GateNode::Nand(_, _) => Some(!(left_value && right_value)),
        GateNode::Nor(_, _) => Some(!(left_value || right_value)),
        GateNode::Implies(_, _) => Some(!left_value || right_value),
        GateNode::Xnor(_, _) => Some(left_value == right_value),
        GateNode::True | GateNode::False | GateNode::Leaf(_) | GateNode::Not(_) => None,
    }
}

/// Advances a frame on initial entry before visiting any children.
fn step_enter<P, F>(node: &GateNode<P>, evaluate_leaf: &mut F) -> FrameTransition
where
    F: FnMut(&P) -> bool,
{
    match node {
        GateNode::True => {
            FrameTransition::Completed { outcome: true, kind: TraceEventKind::Evaluated }
        }
        GateNode::False => {
            FrameTransition::Completed { outcome: false, kind: TraceEventKind::Evaluated }
        }
        GateNode::Leaf(predicate) => FrameTransition::Completed {
            outcome: evaluate_leaf(predicate),
            kind: TraceEventKind::Evaluated,
        },
        GateNode::Not(child) => {
            FrameTransition::PushChild { next_stage: EvalStage::ApplyNot, child_index: *child }
        }
        GateNode::And(left, right)
        | GateNode::Or(left, right)
        | GateNode::Xor(left, right)
        | GateNode::Nand(left, right)
        | GateNode::Nor(left, right)
        | GateNode::Implies(left, right)
        | GateNode::Xnor(left, right) => FrameTransition::PushChild {
            next_stage: EvalStage::AfterLeft { right: *right },
            child_index: *left,
        },
    }
}

/// Computes the next transition for a frame at its current `EvalStage`.
fn step_frame<P, F>(
    node: &GateNode<P>,
    frame: EvalFrame,
    child_value: bool,
    evaluate_leaf: &mut F,
) -> Result<FrameTransition, GateError>
where
    F: FnMut(&P) -> bool,
{
    match frame.stage {
        EvalStage::Enter => Ok(step_enter(node, evaluate_leaf)),
        EvalStage::ApplyNot => {
            if !is_not_node(node) {
                return Err(GateError::InvalidChildIndex {
                    node_index: frame.node_index.get(),
                    child_index: frame.node_index.get(),
                });
            }
            Ok(FrameTransition::Completed {
                outcome: !child_value,
                kind: TraceEventKind::Evaluated,
            })
        }
        EvalStage::AfterLeft { right } => {
            if let Some(outcome) = short_circuit_outcome(node, child_value) {
                return Ok(FrameTransition::Completed {
                    outcome,
                    kind: TraceEventKind::ShortCircuited,
                });
            }
            Ok(FrameTransition::PushChild {
                next_stage: EvalStage::AfterRight { left_value: child_value },
                child_index: right,
            })
        }
        EvalStage::AfterRight { left_value } => {
            let Some(outcome): Option<bool> = eval_binary_node(node, left_value, child_value)
            else {
                return Err(GateError::InvalidChildIndex {
                    node_index: frame.node_index.get(),
                    child_index: frame.node_index.get(),
                });
            };
            Ok(FrameTransition::Completed { outcome, kind: TraceEventKind::Evaluated })
        }
    }
}

/// Pushes an `Enter` frame for `node_index` onto `scratch`.
fn push_frame(
    scratch: &mut [EvalFrame],
    stack_depth: &mut usize,
    required_depth: u16,
    node_index: NodeIndex,
) -> Result<(), GateError> {
    let Some(slot): Option<&mut EvalFrame> = scratch.get_mut(*stack_depth) else {
        let capacity: u16 = u16::try_from(scratch.len()).unwrap_or(u16::MAX);
        return Err(GateError::StackCapacityExceeded { required_depth, capacity });
    };
    *slot = EvalFrame { node_index, stage: EvalStage::Enter };
    *stack_depth = stack_depth.saturating_add(1);
    Ok(())
}

/// Runs the iterative short-circuit trace loop until the stack empties.
fn run_trace_loop<P, F, S>(
    nodes: &[GateNode<P>],
    required_depth: u16,
    scratch: &mut [EvalFrame],
    stack_depth: &mut usize,
    evaluate_leaf: &mut F,
    sink: &mut S,
) -> Result<bool, GateError>
where
    F: FnMut(&P) -> bool,
    S: TraceSink,
{
    let mut child_value: bool = false;
    loop {
        let Some(top_index): Option<usize> = stack_depth.checked_sub(1) else {
            return Ok(child_value);
        };
        let Some(frame_ref): Option<&EvalFrame> = scratch.get(top_index) else {
            return Err(GateError::InternalInvariant);
        };
        let frame: EvalFrame = *frame_ref;
        let Some(node): Option<&GateNode<P>> = resolve_node(nodes, frame.node_index) else {
            let node_count: u32 = u32::try_from(nodes.len()).unwrap_or(u32::MAX);
            return Err(GateError::InvalidRootIndex {
                root_index: frame.node_index.get(),
                node_count,
            });
        };
        let transition: FrameTransition = step_frame(node, frame, child_value, evaluate_leaf)?;
        match transition {
            FrameTransition::Completed { outcome, kind } => {
                sink.record(TraceEvent { node_index: frame.node_index, outcome, kind });
                *stack_depth = top_index;
                child_value = outcome;
            }
            FrameTransition::PushChild { next_stage, child_index } => {
                if resolve_node(nodes, child_index).is_none() {
                    return Err(GateError::InvalidChildIndex {
                        node_index: frame.node_index.get(),
                        child_index: child_index.get(),
                    });
                }
                let Some(top_slot): Option<&mut EvalFrame> = scratch.get_mut(top_index) else {
                    return Err(GateError::InternalInvariant);
                };
                top_slot.stage = next_stage;
                push_frame(scratch, stack_depth, required_depth, child_index)?;
            }
        }
    }
}

/// Evaluates `nodes` from `root` iteratively while emitting node trace events to `sink`.
fn eval_nodes_traced<P, F, S>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
    required_depth: u16,
    scratch: &mut [EvalFrame],
    evaluate_leaf: &mut F,
    sink: &mut S,
) -> Result<bool, GateError>
where
    F: FnMut(&P) -> bool,
    S: TraceSink,
{
    if nodes.is_empty() {
        return Err(GateError::EmptyArena);
    }
    let required_len: usize = usize::from(required_depth).max(1);
    if scratch.len() < required_len {
        let capacity: u16 = u16::try_from(scratch.len()).unwrap_or(u16::MAX);
        return Err(GateError::StackCapacityExceeded { required_depth, capacity });
    }
    if resolve_node(nodes, root).is_none() {
        let node_count: u32 = u32::try_from(nodes.len()).unwrap_or(u32::MAX);
        return Err(GateError::InvalidRootIndex { root_index: root.get(), node_count });
    }
    let mut stack_depth: usize = 0;
    push_frame(scratch, &mut stack_depth, required_depth, root)?;
    run_trace_loop(
        nodes,
        required_depth,
        scratch,
        &mut stack_depth,
        evaluate_leaf,
        sink,
    )
}
