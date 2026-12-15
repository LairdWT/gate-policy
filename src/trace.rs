//! Opt-in evaluation tracing and explainability sinks (`no_std` fixed/slice sinks and `alloc` `Vec` sink).

use core::convert::Infallible;
use core::hash::{Hash, Hasher};

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::arena::Gate;
use crate::models::{
    EvalFrame, EvalStage, GateError, GateNode, HARD_STACK_CAP, NodeIndex, PolicyRule,
    SelectionSource, TraceEvent, TraceEventKind,
};
use crate::policy::Policy;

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

    /// Clears all recorded and dropped event counts so the backing slice can be reused.
    #[inline]
    pub fn clear(&mut self) {
        self.written = 0;
        self.dropped = 0;
    }

    /// Returns the number of recorded [`TraceEvent`] items stored in the sink.
    ///
    /// # Returns
    ///
    /// Count of events stored in `buffer`, excluding dropped events.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.written
    }

    /// Returns `true` when zero [`TraceEvent`] items have been stored in the sink.
    ///
    /// # Returns
    ///
    /// `true` when [`Self::len`] is `0`, otherwise `false`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.written == 0
    }

    /// Returns the maximum number of [`TraceEvent`] items the backing slice can hold.
    ///
    /// # Returns
    ///
    /// Length of the caller-provided backing slice.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.buffer.len()
    }

    /// Returns `true` if at least one event was dropped because the backing slice was full.
    ///
    /// # Returns
    ///
    /// `true` when [`Self::dropped`] is greater than zero.
    #[inline]
    #[must_use]
    pub const fn is_truncated(&self) -> bool {
        self.dropped > 0
    }

    /// Returns the [`NodeIndex`] of the most recently recorded [`GateNode::Leaf`] evaluation.
    ///
    /// # Parameters
    ///
    /// - `nodes`: validated arena slice used to classify recorded [`NodeIndex`] values.
    ///
    /// # Returns
    ///
    /// `Some(NodeIndex)` for the last evaluated leaf in [`Self::events`], or `None` if none ran.
    #[inline]
    #[must_use]
    pub fn last_leaf_index<P>(&self, nodes: &[GateNode<P>]) -> Option<NodeIndex> {
        last_leaf_in_events(self.events(), nodes)
    }

    /// Returns the last evaluated leaf predicate when the sink was not truncated.
    ///
    /// # Parameters
    ///
    /// - `nodes`: validated arena slice used to resolve recorded [`NodeIndex`] values.
    ///
    /// # Returns
    ///
    /// `Some(&P)` for the last evaluated [`GateNode::Leaf`] in [`Self::events`], or `None` if
    /// [`Self::is_truncated`] is `true` or no leaf was evaluated.
    #[inline]
    #[must_use]
    pub fn blame_leaf<'nodes, P>(&self, nodes: &'nodes [GateNode<P>]) -> Option<&'nodes P> {
        if self.is_truncated() {
            return None;
        }
        blame_leaf_in_events(self.events(), nodes)
    }
}

impl TraceSink for SliceTraceSink<'_> {
    fn record(&mut self, event: TraceEvent) {
        record_into_slice(self.buffer, &mut self.written, &mut self.dropped, event);
    }
}

/// Zero-allocation stack-owned fixed-capacity [`TraceSink`] for `#![no_std]` callers.
#[derive(Clone, Copy, Debug)]
pub struct FixedTraceSink<const CAP: usize> {
    /// Fixed stack-owned ringless trace event storage.
    buffer: [TraceEvent; CAP],
    /// Number of events stored into `buffer`.
    written: usize,
    /// Number of events dropped after `buffer` filled.
    dropped: usize,
}

impl<const CAP: usize> FixedTraceSink<CAP> {
    /// Creates an empty [`FixedTraceSink`] backed by `[TraceEvent::EMPTY; CAP]`.
    ///
    /// # Returns
    ///
    /// An empty stack-owned fixed-capacity trace sink.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { buffer: [TraceEvent::EMPTY; CAP], written: 0, dropped: 0 }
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

    /// Returns the number of events dropped because the fixed buffer was full.
    ///
    /// # Returns
    ///
    /// Count of events that did not fit in `CAP` slots.
    #[inline]
    #[must_use]
    pub const fn dropped(&self) -> usize {
        self.dropped
    }

    /// Clears all recorded and dropped event counts so the fixed buffer can be reused.
    #[inline]
    pub fn clear(&mut self) {
        self.written = 0;
        self.dropped = 0;
    }

    /// Returns the number of recorded [`TraceEvent`] items stored in the sink.
    ///
    /// # Returns
    ///
    /// Count of events stored in `buffer`, excluding dropped events.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.written
    }

    /// Returns `true` when zero [`TraceEvent`] items have been stored in the sink.
    ///
    /// # Returns
    ///
    /// `true` when [`Self::len`] is `0`, otherwise `false`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.written == 0
    }

    /// Returns the fixed capacity `CAP` of this sink.
    ///
    /// # Returns
    ///
    /// Compile-time event slot capacity `CAP`.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.buffer.len()
    }

    /// Returns `true` if at least one event was dropped because the fixed buffer was full.
    ///
    /// # Returns
    ///
    /// `true` when [`Self::dropped`] is greater than zero.
    #[inline]
    #[must_use]
    pub const fn is_truncated(&self) -> bool {
        self.dropped > 0
    }

    /// Returns the [`NodeIndex`] of the most recently recorded [`GateNode::Leaf`] evaluation.
    ///
    /// # Parameters
    ///
    /// - `nodes`: validated arena slice used to classify recorded [`NodeIndex`] values.
    ///
    /// # Returns
    ///
    /// `Some(NodeIndex)` for the last evaluated leaf in [`Self::events`], or `None` if none ran.
    #[inline]
    #[must_use]
    pub fn last_leaf_index<P>(&self, nodes: &[GateNode<P>]) -> Option<NodeIndex> {
        last_leaf_in_events(self.events(), nodes)
    }

    /// Returns the last evaluated leaf predicate when the sink was not truncated.
    ///
    /// # Parameters
    ///
    /// - `nodes`: validated arena slice used to resolve recorded [`NodeIndex`] values.
    ///
    /// # Returns
    ///
    /// `Some(&P)` for the last evaluated [`GateNode::Leaf`] in [`Self::events`], or `None` if
    /// [`Self::is_truncated`] is `true` or no leaf was evaluated.
    #[inline]
    #[must_use]
    pub fn blame_leaf<'nodes, P>(&self, nodes: &'nodes [GateNode<P>]) -> Option<&'nodes P> {
        if self.is_truncated() {
            return None;
        }
        blame_leaf_in_events(self.events(), nodes)
    }
}

impl<const CAP: usize> Default for FixedTraceSink<CAP> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAP: usize> PartialEq for FixedTraceSink<CAP> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.events() == other.events() && self.dropped == other.dropped
    }
}

impl<const CAP: usize> Eq for FixedTraceSink<CAP> {}

impl<const CAP: usize> Hash for FixedTraceSink<CAP> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.events().hash(state);
        self.dropped.hash(state);
    }
}

impl<const CAP: usize> TraceSink for FixedTraceSink<CAP> {
    fn record(&mut self, event: TraceEvent) {
        record_into_slice(
            &mut self.buffer,
            &mut self.written,
            &mut self.dropped,
            event,
        );
    }
}

#[cfg(feature = "alloc")]
/// Heap-backed [`TraceSink`] collecting every emitted [`TraceEvent`] into a [`Vec`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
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

    /// Creates an empty [`VecTraceSink`] pre-allocated for at least `capacity` events.
    ///
    /// # Parameters
    ///
    /// - `capacity`: initial event buffer capacity to reserve.
    ///
    /// # Returns
    ///
    /// An empty heap-backed trace sink with reserved capacity.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self { events: Vec::with_capacity(capacity) }
    }

    /// Removes all recorded [`TraceEvent`] items while retaining allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.events.clear();
    }

    /// Returns the number of recorded [`TraceEvent`] items.
    ///
    /// # Returns
    ///
    /// Count of recorded events in [`Self::events`].
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Returns `true` when zero [`TraceEvent`] items have been recorded.
    ///
    /// # Returns
    ///
    /// `true` when [`Self::len`] is `0`, otherwise `false`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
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

    /// Evaluates the gate iteratively with a fallible leaf callback and caller-owned `scratch`
    /// while emitting trace events to `sink`.
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.depth()`.
    /// - `evaluate_leaf`: fallible closure returning `Result<bool, E>` per visited leaf.
    /// - `sink`: [`TraceSink`] receiving evaluated and short-circuited node events until completion or error.
    ///
    /// # Returns
    ///
    /// `Ok(Ok(bool))` on success, `Ok(Err(GateError))` when `scratch` is too small or the arena is invalid,
    /// or `Err(E)` on the first leaf failure.
    ///
    /// # Errors
    ///
    /// Propagates the first leaf error `E` without evaluating remaining short-circuited leaves.
    pub fn try_evaluate_trace_with_scratch<E, F, S>(
        &self,
        scratch: &mut [EvalFrame],
        mut evaluate_leaf: F,
        sink: &mut S,
    ) -> Result<Result<bool, GateError>, E>
    where
        F: FnMut(&P) -> Result<bool, E>,
        S: TraceSink,
    {
        try_eval_nodes_traced(
            self.nodes(),
            self.root(),
            self.depth(),
            scratch,
            &mut evaluate_leaf,
            sink,
        )
    }

    /// Evaluates the gate once per visited node without allocating while emitting trace events to `sink`.
    ///
    /// # Parameters
    ///
    /// - `frames`: caller-owned slice of [`EvalFrame`] with length `>= self.required_scratch_len()`.
    /// - `cache`: caller-owned memoization slice with length `>= self.nodes().len()`, cleared on entry.
    /// - `sink`: [`TraceSink`] receiving evaluated, cached, and short-circuited node events.
    /// - `evaluate_leaf`: stable predicate evaluated at most once per visited leaf node.
    ///
    /// # Returns
    ///
    /// `Ok(bool)` matching [`Gate::evaluate_memoized_with_scratch`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] when `frames` is too small or
    /// [`GateError::CacheCapacityExceeded`] when `cache` is too small.
    pub fn evaluate_trace_memoized_with_scratch<S, F>(
        &self,
        frames: &mut [EvalFrame],
        cache: &mut [Option<bool>],
        sink: &mut S,
        mut evaluate_leaf: F,
    ) -> Result<bool, GateError>
    where
        S: TraceSink,
        F: FnMut(&P) -> bool,
    {
        let nodes: &[GateNode<P>] = self.nodes();
        if nodes.is_empty() {
            return Err(GateError::EmptyArena);
        }
        let active_cache: &mut [Option<bool>] =
            prepare_memo_trace_buffers(nodes, self.depth(), frames, cache)?;
        eval_nodes_traced_memoized_prepared(
            nodes,
            self.root(),
            self.depth(),
            frames,
            active_cache,
            &mut evaluate_leaf,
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
            sink.record(TraceEvent::new(
                rule.gate_root,
                matched,
                TraceEventKind::RuleEvaluated,
            ));
            if matched {
                return Ok((&rule.outcome, SelectionSource::Rule(rule_index)));
            }
        }
        Ok((self.fallback(), SelectionSource::Fallback))
    }

    /// Evaluates every rule in order while emitting trace events to `sink`, invoking `on_match` per match.
    ///
    /// # Parameters
    ///
    /// - `evaluate_leaf`: closure evaluating each visited symbolic leaf.
    /// - `on_match`: callback receiving `(rule_index, &outcome)` for every matching rule.
    /// - `sink`: [`TraceSink`] receiving node and rule-boundary events for every rule.
    ///
    /// # Returns
    ///
    /// `Ok(usize)` reporting the total number of matching rules (`0` if none matched).
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] if `self.max_depth() > HARD_STACK_CAP`.
    pub fn select_all_trace<F, M, S>(
        &self,
        evaluate_leaf: F,
        on_match: M,
        sink: &mut S,
    ) -> Result<usize, GateError>
    where
        F: FnMut(&P) -> bool,
        M: FnMut(usize, &O),
        S: TraceSink,
    {
        let mut scratch: [EvalFrame; HARD_STACK_CAP] = [EvalFrame::EMPTY; HARD_STACK_CAP];
        self.select_all_trace_with_scratch(&mut scratch, evaluate_leaf, on_match, sink)
    }

    /// Evaluates every rule in order using caller-owned `scratch` while emitting trace events to `sink`.
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.max_depth()`.
    /// - `evaluate_leaf`: closure evaluating each visited symbolic leaf.
    /// - `on_match`: callback receiving `(rule_index, &outcome)` for every matching rule.
    /// - `sink`: [`TraceSink`] receiving node and rule-boundary events for every rule.
    ///
    /// # Returns
    ///
    /// `Ok(usize)` reporting the total number of matching rules (`0` if none matched).
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] when `scratch.len() < self.max_depth()`.
    pub fn select_all_trace_with_scratch<F, M, S>(
        &self,
        scratch: &mut [EvalFrame],
        evaluate_leaf: F,
        on_match: M,
        sink: &mut S,
    ) -> Result<usize, GateError>
    where
        F: FnMut(&P) -> bool,
        M: FnMut(usize, &O),
        S: TraceSink,
    {
        let max_depth: u16 = self.max_depth();
        let nodes: &[GateNode<P>] = self.nodes();
        let mut leaf_evaluator: F = evaluate_leaf;
        let mut match_handler: M = on_match;
        let mut match_count: usize = 0;
        for (rule_index, rule) in self.rules().iter().enumerate() {
            let matched: bool = eval_nodes_traced(
                nodes,
                rule.gate_root,
                max_depth,
                scratch,
                &mut leaf_evaluator,
                sink,
            )?;
            sink.record(TraceEvent::new(
                rule.gate_root,
                matched,
                TraceEventKind::RuleEvaluated,
            ));
            if !matched {
                continue;
            }
            match_handler(rule_index, &rule.outcome);
            match_count = match_count.checked_add(1).ok_or(GateError::CountOverflow)?;
        }
        Ok(match_count)
    }

    /// Selects the first matching rule or fallback with a fallible leaf callback and caller-owned
    /// `scratch` while emitting trace events to `sink`.
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.max_depth()`.
    /// - `evaluate_leaf`: fallible closure returning `Result<bool, E>` per visited leaf.
    /// - `sink`: [`TraceSink`] receiving node and rule-boundary events until match or error.
    ///
    /// # Returns
    ///
    /// `Ok(Ok((&O, SelectionSource)))` on success, `Ok(Err(GateError))` when `scratch` is too small,
    /// or `Err(E)` on the first leaf failure.
    ///
    /// # Errors
    ///
    /// Propagates the first leaf error `E` without evaluating remaining rules or short-circuited leaves.
    pub fn try_select_first_trace_with_scratch<E, F, S>(
        &self,
        scratch: &mut [EvalFrame],
        mut evaluate_leaf: F,
        sink: &mut S,
    ) -> Result<Result<(&O, SelectionSource), GateError>, E>
    where
        F: FnMut(&P) -> Result<bool, E>,
        S: TraceSink,
    {
        let max_depth: u16 = self.max_depth();
        let nodes: &[GateNode<P>] = self.nodes();
        for (rule_index, rule) in self.rules().iter().enumerate() {
            let match_outcome: Result<bool, GateError> = try_eval_nodes_traced(
                nodes,
                rule.gate_root,
                max_depth,
                scratch,
                &mut evaluate_leaf,
                sink,
            )?;
            let matched: bool = match match_outcome {
                Ok(value) => value,
                Err(error) => return Ok(Err(error)),
            };
            sink.record(TraceEvent::new(
                rule.gate_root,
                matched,
                TraceEventKind::RuleEvaluated,
            ));
            if matched {
                return Ok(Ok((&rule.outcome, SelectionSource::Rule(rule_index))));
            }
        }
        Ok(Ok((self.fallback(), SelectionSource::Fallback)))
    }

    /// Selects the first matching rule or fallback using shared node results across rules
    /// while emitting trace events to `sink`.
    ///
    /// # Parameters
    ///
    /// - `frames`: caller-owned slice of [`EvalFrame`] with length `>= self.required_scratch_len()`.
    /// - `cache`: caller-owned memoization slice with length `>= self.nodes().len()`, cleared once on entry.
    /// - `sink`: [`TraceSink`] receiving node and rule-boundary events up to the winning rule or fallback.
    /// - `evaluate_leaf`: stable predicate evaluated at most once per visited leaf node.
    ///
    /// # Returns
    ///
    /// `Ok((&O, SelectionSource))` naming the winning rule index or `Fallback`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] when `frames` is too small or
    /// [`GateError::CacheCapacityExceeded`] when `cache` is too small.
    pub fn select_first_trace_memoized_with_scratch<S, F>(
        &self,
        frames: &mut [EvalFrame],
        cache: &mut [Option<bool>],
        sink: &mut S,
        mut evaluate_leaf: F,
    ) -> Result<(&O, SelectionSource), GateError>
    where
        S: TraceSink,
        F: FnMut(&P) -> bool,
    {
        let max_depth: u16 = self.max_depth();
        let nodes: &[GateNode<P>] = self.nodes();
        let active_cache: &mut [Option<bool>] =
            prepare_memo_trace_buffers(nodes, max_depth, frames, cache)?;
        for (rule_index, rule) in self.rules().iter().enumerate() {
            let matched: bool = eval_nodes_traced_memoized_prepared(
                nodes,
                rule.gate_root,
                max_depth,
                frames,
                active_cache,
                &mut evaluate_leaf,
                sink,
            )?;
            sink.record(TraceEvent::new(
                rule.gate_root,
                matched,
                TraceEventKind::RuleEvaluated,
            ));
            if matched {
                return Ok((&rule.outcome, SelectionSource::Rule(rule_index)));
            }
        }
        Ok((self.fallback(), SelectionSource::Fallback))
    }

    /// Evaluates every rule in order using shared node results across rules while emitting
    /// trace events to `sink` and invoking `on_match` per match.
    ///
    /// # Parameters
    ///
    /// - `frames`: caller-owned slice of [`EvalFrame`] with length `>= self.required_scratch_len()`.
    /// - `cache`: caller-owned memoization slice with length `>= self.nodes().len()`, cleared once on entry.
    /// - `sink`: [`TraceSink`] receiving node and rule-boundary events for every rule.
    /// - `evaluate_leaf`: stable predicate evaluated at most once per visited leaf node.
    /// - `on_match`: callback receiving `(rule_index, &outcome)` for every matching rule.
    ///
    /// # Returns
    ///
    /// `Ok(usize)` reporting the total number of matching rules (`0` if none matched).
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] when `frames` is too small or
    /// [`GateError::CacheCapacityExceeded`] when `cache` is too small.
    pub fn select_all_trace_memoized_with_scratch<S, F, M>(
        &self,
        frames: &mut [EvalFrame],
        cache: &mut [Option<bool>],
        sink: &mut S,
        mut evaluate_leaf: F,
        mut on_match: M,
    ) -> Result<usize, GateError>
    where
        S: TraceSink,
        F: FnMut(&P) -> bool,
        M: FnMut(usize, &O),
    {
        let max_depth: u16 = self.max_depth();
        let nodes: &[GateNode<P>] = self.nodes();
        let active_cache: &mut [Option<bool>] =
            prepare_memo_trace_buffers(nodes, max_depth, frames, cache)?;
        let mut match_count: usize = 0;
        for (rule_index, rule) in self.rules().iter().enumerate() {
            let matched: bool = eval_nodes_traced_memoized_prepared(
                nodes,
                rule.gate_root,
                max_depth,
                frames,
                active_cache,
                &mut evaluate_leaf,
                sink,
            )?;
            sink.record(TraceEvent::new(
                rule.gate_root,
                matched,
                TraceEventKind::RuleEvaluated,
            ));
            if !matched {
                continue;
            }
            on_match(rule_index, &rule.outcome);
            match_count = match_count.checked_add(1).ok_or(GateError::CountOverflow)?;
        }
        Ok(match_count)
    }

    /// Returns the last evaluated leaf predicate from the winning rule in `events`.
    ///
    /// Returns `None` when `source` is [`SelectionSource::Fallback`] so fallback decisions never
    /// attribute blame to a non-matching rule's last leaf.
    ///
    /// # Parameters
    ///
    /// - `source`: [`SelectionSource`] returned by a traced policy selection.
    /// - `events`: recorded [`TraceEvent`] slice emitted during that selection.
    ///
    /// # Returns
    ///
    /// `Some(&P)` for the last evaluated [`GateNode::Leaf`] in the winning rule's slice of `events`,
    /// or `None` on fallback or when the winning rule evaluated no leaf.
    #[inline]
    #[must_use]
    pub fn blame_leaf(&self, source: SelectionSource, events: &[TraceEvent]) -> Option<&P> {
        let target_rule_index: usize = match source {
            SelectionSource::Fallback => return None,
            SelectionSource::Rule(rule_index) => rule_index,
        };
        let rule_events: &[TraceEvent] = winning_rule_events(events, target_rule_index)?;
        blame_leaf_in_events(rule_events, self.nodes())
    }
}

/// Appends `event` into `buffer[..*written]` or increments `dropped` when full.
fn record_into_slice(
    buffer: &mut [TraceEvent],
    written: &mut usize,
    dropped: &mut usize,
    event: TraceEvent,
) {
    let Some(slot): Option<&mut TraceEvent> = buffer.get_mut(*written) else {
        *dropped = dropped.saturating_add(1);
        return;
    };
    *slot = event;
    *written = written.saturating_add(1);
}

/// Returns the [`NodeIndex`] of the most recently recorded [`GateNode::Leaf`] evaluation.
fn last_leaf_in_events<P>(events: &[TraceEvent], nodes: &[GateNode<P>]) -> Option<NodeIndex> {
    for event in events.iter().rev() {
        match event.kind {
            TraceEventKind::Evaluated => {}
            TraceEventKind::ShortCircuited | TraceEventKind::RuleEvaluated => continue,
        }
        let Some(node): Option<&GateNode<P>> = resolve_node(nodes, event.node_index) else {
            continue;
        };
        if node.as_leaf().is_some() {
            return Some(event.node_index);
        }
    }
    None
}

/// Returns the predicate reference for the most recently recorded [`GateNode::Leaf`] evaluation.
fn blame_leaf_in_events<'nodes, P>(
    events: &[TraceEvent],
    nodes: &'nodes [GateNode<P>],
) -> Option<&'nodes P> {
    let leaf_index: NodeIndex = last_leaf_in_events(events, nodes)?;
    let node: &GateNode<P> = resolve_node(nodes, leaf_index)?;
    node.as_leaf()
}

/// Extracts the subslice of `events` emitted during `target_rule_index`.
fn winning_rule_events(events: &[TraceEvent], target_rule_index: usize) -> Option<&[TraceEvent]> {
    let mut rule_boundary_count: usize = 0;
    let mut slice_start: usize = 0;
    let mut found_start: bool = target_rule_index == 0;
    for (event_index, event) in events.iter().enumerate() {
        match event.kind {
            TraceEventKind::RuleEvaluated => {
                if found_start {
                    return events.get(slice_start..event_index);
                }
                rule_boundary_count = rule_boundary_count.checked_add(1)?;
                if rule_boundary_count == target_rule_index {
                    slice_start = event_index.checked_add(1)?;
                    found_start = true;
                }
            }
            TraceEventKind::Evaluated | TraceEventKind::ShortCircuited => {}
        }
    }
    if !found_start {
        return None;
    }
    events.get(slice_start..)
}

/// Outcome of advancing one iterative traced evaluation frame.
#[derive(Clone, Copy)]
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
fn step_enter<P, E, F>(node: &GateNode<P>, evaluate_leaf: &mut F) -> Result<FrameTransition, E>
where
    F: FnMut(&P) -> Result<bool, E>,
{
    match node {
        GateNode::True => {
            Ok(FrameTransition::Completed { outcome: true, kind: TraceEventKind::Evaluated })
        }
        GateNode::False => {
            Ok(FrameTransition::Completed { outcome: false, kind: TraceEventKind::Evaluated })
        }
        GateNode::Leaf(predicate) => {
            let outcome: bool = evaluate_leaf(predicate)?;
            Ok(FrameTransition::Completed { outcome, kind: TraceEventKind::Evaluated })
        }
        GateNode::Not(child) => {
            Ok(FrameTransition::PushChild { next_stage: EvalStage::ApplyNot, child_index: *child })
        }
        GateNode::And(left, right)
        | GateNode::Or(left, right)
        | GateNode::Xor(left, right)
        | GateNode::Nand(left, right)
        | GateNode::Nor(left, right)
        | GateNode::Implies(left, right)
        | GateNode::Xnor(left, right) => Ok(FrameTransition::PushChild {
            next_stage: EvalStage::AfterLeft { right: *right },
            child_index: *left,
        }),
    }
}

/// Computes the next transition for a frame at its current `EvalStage`.
fn step_frame<P, E, F>(
    node: &GateNode<P>,
    frame: EvalFrame,
    child_value: bool,
    evaluate_leaf: &mut F,
) -> Result<Result<FrameTransition, GateError>, E>
where
    F: FnMut(&P) -> Result<bool, E>,
{
    match frame.stage {
        EvalStage::Enter => {
            let transition: FrameTransition = step_enter(node, evaluate_leaf)?;
            Ok(Ok(transition))
        }
        EvalStage::ApplyNot => {
            if !is_not_node(node) {
                return Ok(Err(GateError::InternalInvariant));
            }
            Ok(Ok(FrameTransition::Completed {
                outcome: !child_value,
                kind: TraceEventKind::Evaluated,
            }))
        }
        EvalStage::AfterLeft { right } => {
            if let Some(outcome) = short_circuit_outcome(node, child_value) {
                return Ok(Ok(FrameTransition::Completed {
                    outcome,
                    kind: TraceEventKind::ShortCircuited,
                }));
            }
            Ok(Ok(FrameTransition::PushChild {
                next_stage: EvalStage::AfterRight { left_value: child_value },
                child_index: right,
            }))
        }
        EvalStage::AfterRight { left_value } => {
            let Some(outcome): Option<bool> = eval_binary_node(node, left_value, child_value)
            else {
                return Ok(Err(GateError::InternalInvariant));
            };
            Ok(Ok(FrameTransition::Completed {
                outcome,
                kind: TraceEventKind::Evaluated,
            }))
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

/// Runs the iterative short-circuit trace loop until the stack empties or a leaf errors.
fn run_trace_loop<P, E, F, S>(
    nodes: &[GateNode<P>],
    required_depth: u16,
    scratch: &mut [EvalFrame],
    stack_depth: &mut usize,
    evaluate_leaf: &mut F,
    sink: &mut S,
) -> Result<Result<bool, GateError>, E>
where
    F: FnMut(&P) -> Result<bool, E>,
    S: TraceSink,
{
    let mut child_value: bool = false;
    loop {
        let Some(top_index): Option<usize> = stack_depth.checked_sub(1) else {
            return Ok(Ok(child_value));
        };
        let Some(frame_ref): Option<&EvalFrame> = scratch.get(top_index) else {
            return Ok(Err(GateError::InternalInvariant));
        };
        let frame: EvalFrame = *frame_ref;
        let Some(node): Option<&GateNode<P>> = resolve_node(nodes, frame.node_index) else {
            let node_count: u32 = u32::try_from(nodes.len()).unwrap_or(u32::MAX);
            return Ok(Err(GateError::InvalidRootIndex {
                root_index: frame.node_index.get(),
                node_count,
            }));
        };
        let transition_outcome: Result<FrameTransition, GateError> =
            step_frame(node, frame, child_value, evaluate_leaf)?;
        let transition: FrameTransition = match transition_outcome {
            Ok(next_transition) => next_transition,
            Err(error) => return Ok(Err(error)),
        };
        match transition {
            FrameTransition::Completed { outcome, kind } => {
                sink.record(TraceEvent { node_index: frame.node_index, outcome, kind });
                *stack_depth = top_index;
                child_value = outcome;
            }
            FrameTransition::PushChild { next_stage, child_index } => {
                if resolve_node(nodes, child_index).is_none() {
                    return Ok(Err(GateError::InvalidChildIndex {
                        node_index: frame.node_index.get(),
                        child_index: child_index.get(),
                    }));
                }
                let Some(top_slot): Option<&mut EvalFrame> = scratch.get_mut(top_index) else {
                    return Ok(Err(GateError::InternalInvariant));
                };
                top_slot.stage = next_stage;
                if let Err(error) = push_frame(scratch, stack_depth, required_depth, child_index) {
                    return Ok(Err(error));
                }
            }
        }
    }
}

/// Evaluates `nodes` from `root` iteratively with a fallible leaf callback while emitting trace events.
fn try_eval_nodes_traced<P, E, F, S>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
    required_depth: u16,
    scratch: &mut [EvalFrame],
    evaluate_leaf: &mut F,
    sink: &mut S,
) -> Result<Result<bool, GateError>, E>
where
    F: FnMut(&P) -> Result<bool, E>,
    S: TraceSink,
{
    if nodes.is_empty() {
        return Ok(Err(GateError::EmptyArena));
    }
    let required_len: usize = usize::from(required_depth).max(1);
    if scratch.len() < required_len {
        let capacity: u16 = u16::try_from(scratch.len()).unwrap_or(u16::MAX);
        return Ok(Err(GateError::StackCapacityExceeded {
            required_depth,
            capacity,
        }));
    }
    if resolve_node(nodes, root).is_none() {
        let node_count: u32 = u32::try_from(nodes.len()).unwrap_or(u32::MAX);
        return Ok(Err(GateError::InvalidRootIndex {
            root_index: root.get(),
            node_count,
        }));
    }
    let mut stack_depth: usize = 0;
    if let Err(error) = push_frame(scratch, &mut stack_depth, required_depth, root) {
        return Ok(Err(error));
    }
    run_trace_loop(
        nodes,
        required_depth,
        scratch,
        &mut stack_depth,
        evaluate_leaf,
        sink,
    )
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
    let outcome: Result<Result<bool, GateError>, Infallible> = try_eval_nodes_traced(
        nodes,
        root,
        required_depth,
        scratch,
        &mut |leaf: &P| -> Result<bool, Infallible> { Ok(evaluate_leaf(leaf)) },
        sink,
    );
    match outcome {
        Ok(inner) => inner,
        Err(never_error) => match never_error {},
    }
}

/// Validates caller frame and memoization cache slices before any callback runs and clears the active prefix.
fn prepare_memo_trace_buffers<'cache, P>(
    nodes: &[GateNode<P>],
    required_depth: u16,
    frames: &[EvalFrame],
    cache: &'cache mut [Option<bool>],
) -> Result<&'cache mut [Option<bool>], GateError> {
    if frames.len() < usize::from(required_depth) {
        let capacity: u16 = u16::try_from(frames.len()).unwrap_or(u16::MAX);
        return Err(GateError::StackCapacityExceeded { required_depth, capacity });
    }
    let capacity: usize = cache.len();
    let active_cache: &mut [Option<bool>] = cache
        .get_mut(..nodes.len())
        .ok_or(GateError::CacheCapacityExceeded { required_nodes: nodes.len(), capacity })?;
    active_cache.fill(None);
    Ok(active_cache)
}

/// Mutable state for one memoized traced evaluation pass.
struct MemoTraceRunner<'work, P, S> {
    /// Arena node slice being traversed.
    nodes: &'work [GateNode<P>],
    /// Pre-validated required depth for error reporting.
    required_depth: u16,
    /// Caller-owned stack frame buffer.
    frames: &'work mut [EvalFrame],
    /// Current stack depth inside `frames`.
    stack_depth: usize,
    /// Pre-cleared per-node memoization slice.
    active_cache: &'work mut [Option<bool>],
    /// Most recently popped child value.
    child_value: bool,
    /// Destination trace sink.
    sink: &'work mut S,
}

impl<P, S: TraceSink> MemoTraceRunner<'_, P, S> {
    /// Applies one computed [`FrameTransition`] to stack, cache, and sink.
    fn apply_transition(
        &mut self,
        frame: EvalFrame,
        node_pos: usize,
        top_index: usize,
        transition: FrameTransition,
    ) -> Result<(), GateError> {
        match transition {
            FrameTransition::Completed { outcome, kind } => {
                if let Some(slot_mut) = self.active_cache.get_mut(node_pos) {
                    *slot_mut = Some(outcome);
                }
                self.sink
                    .record(TraceEvent { node_index: frame.node_index, outcome, kind });
                self.stack_depth = top_index;
                self.child_value = outcome;
                Ok(())
            }
            FrameTransition::PushChild { next_stage, child_index } => {
                if resolve_node(self.nodes, child_index).is_none() {
                    return Err(GateError::InvalidChildIndex {
                        node_index: frame.node_index.get(),
                        child_index: child_index.get(),
                    });
                }
                let Some(top_slot): Option<&mut EvalFrame> = self.frames.get_mut(top_index) else {
                    return Err(GateError::InternalInvariant);
                };
                top_slot.stage = next_stage;
                push_frame(
                    self.frames,
                    &mut self.stack_depth,
                    self.required_depth,
                    child_index,
                )
            }
        }
    }

    /// Advances the top stack frame once using the cache or `evaluate_leaf`.
    fn step_top<F>(&mut self, top_index: usize, evaluate_leaf: &mut F) -> Result<(), GateError>
    where
        F: FnMut(&P) -> bool,
    {
        let Some(frame_ref): Option<&EvalFrame> = self.frames.get(top_index) else {
            return Err(GateError::InternalInvariant);
        };
        let frame: EvalFrame = *frame_ref;
        let Ok(node_pos): Result<usize, core::num::TryFromIntError> =
            usize::try_from(frame.node_index.get())
        else {
            return Err(GateError::CountOverflow);
        };
        let Some(cached_slot): Option<&Option<bool>> = self.active_cache.get(node_pos) else {
            let node_count: u32 = u32::try_from(self.nodes.len()).unwrap_or(u32::MAX);
            return Err(GateError::InvalidRootIndex {
                root_index: frame.node_index.get(),
                node_count,
            });
        };
        if let Some(cached_outcome) = *cached_slot {
            self.sink.record(TraceEvent {
                node_index: frame.node_index,
                outcome: cached_outcome,
                kind: TraceEventKind::Evaluated,
            });
            self.stack_depth = top_index;
            self.child_value = cached_outcome;
            return Ok(());
        }
        let Some(node): Option<&GateNode<P>> = resolve_node(self.nodes, frame.node_index) else {
            let node_count: u32 = u32::try_from(self.nodes.len()).unwrap_or(u32::MAX);
            return Err(GateError::InvalidRootIndex {
                root_index: frame.node_index.get(),
                node_count,
            });
        };
        let transition_result: Result<Result<FrameTransition, GateError>, Infallible> =
            step_frame(node, frame, self.child_value, &mut |leaf: &P| -> Result<
                bool,
                Infallible,
            > {
                Ok(evaluate_leaf(leaf))
            });
        let transition: FrameTransition = match transition_result {
            Ok(Ok(next_transition)) => next_transition,
            Ok(Err(error)) => return Err(error),
            Err(never_error) => match never_error {},
        };
        self.apply_transition(frame, node_pos, top_index, transition)
    }
}

/// Runs the memoized iterative short-circuit trace loop using a pre-cleared `active_cache`.
fn eval_nodes_traced_memoized_prepared<P, F, S>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
    required_depth: u16,
    frames: &mut [EvalFrame],
    active_cache: &mut [Option<bool>],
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
    if resolve_node(nodes, root).is_none() {
        let node_count: u32 = u32::try_from(nodes.len()).unwrap_or(u32::MAX);
        return Err(GateError::InvalidRootIndex { root_index: root.get(), node_count });
    }
    let mut runner: MemoTraceRunner<'_, P, S> = MemoTraceRunner {
        nodes,
        required_depth,
        frames,
        stack_depth: 0,
        active_cache,
        child_value: false,
        sink,
    };
    push_frame(runner.frames, &mut runner.stack_depth, required_depth, root)?;
    while let Some(top_index) = runner.stack_depth.checked_sub(1) {
        runner.step_top(top_index, evaluate_leaf)?;
    }
    Ok(runner.child_value)
}
