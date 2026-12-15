//! Call-scoped node results for stable predicates over shared gate arenas.

use super::{push_frame, stack_capacity_error, step_frame};
use crate::{EvalFrame, Gate, GateError, GateNode, NodeIndex, Policy, PolicyRule, SelectionSource};
use core::convert::Infallible;

/// One decision borrows the arena and both buffers. Only rule roots share results.
struct MemoArena<'work, Predicate> {
    nodes: &'work [GateNode<Predicate>],
    depth: u16,
    frames: &'work mut [EvalFrame],
    cache: &'work mut [Option<bool>],
}

impl<'work, Predicate> MemoArena<'work, Predicate> {
    /// Check both capacities before changing caller memory or invoking a predicate.
    fn prepare(
        nodes: &'work [GateNode<Predicate>],
        depth: u16,
        frames: &'work mut [EvalFrame],
        cache: &'work mut [Option<bool>],
    ) -> Result<Self, GateError> {
        if frames.len() < usize::from(depth) {
            return Err(stack_capacity_error(depth, frames.len()));
        }

        let capacity: usize = cache.len();
        let active: &mut [Option<bool>] = cache
            .get_mut(..nodes.len())
            .ok_or(GateError::CacheCapacityExceeded { required_nodes: nodes.len(), capacity })?;
        active.fill(None);
        Ok(Self { nodes, depth, frames, cache: active })
    }

    /// Run the ordinary short-circuit machine, caching a result only when its frame pops.
    fn evaluate<Failure, Evaluator>(
        &mut self,
        root: NodeIndex,
        evaluate_leaf: &mut Evaluator,
    ) -> Result<Result<bool, GateError>, Failure>
    where
        Evaluator: FnMut(&Predicate) -> Result<bool, Failure>,
    {
        let mut stack_len: usize = 0;
        let mut last_value: Option<bool> = None;
        if let Err(error) = push_frame(self.frames, &mut stack_len, root, self.depth) {
            return Ok(Err(error));
        }

        while let Some(top_index) = stack_len.checked_sub(1) {
            let Some(frame): Option<&EvalFrame> = self.frames.get(top_index) else {
                return Ok(Err(GateError::InternalInvariant));
            };

            let Ok(index): Result<usize, core::num::TryFromIntError> =
                usize::try_from(frame.node_index.get())
            else {
                return Ok(Err(GateError::CountOverflow));
            };

            let Some(slot): Option<&mut Option<bool>> = self.cache.get_mut(index) else {
                return Ok(Err(GateError::InternalInvariant));
            };

            if slot.is_some() {
                last_value = *slot;
                stack_len = top_index;
                continue;
            }

            if let Err(error) = step_frame(
                self.nodes,
                top_index,
                self.frames,
                &mut stack_len,
                &mut last_value,
                self.depth,
                evaluate_leaf,
            )? {
                return Ok(Err(error));
            }

            if stack_len != top_index {
                continue;
            }

            *slot = last_value;
        }

        Ok(last_value.ok_or(GateError::InternalInvariant))
    }
}

/// Remove the impossible callback error for infallible predicates.
fn infallible_result<Value>(
    result: Result<Result<Value, GateError>, Infallible>,
) -> Result<Value, GateError> {
    match result {
        Ok(inner) => inner,
        Err(never) => match never {},
    }
}

impl<Predicate, Storage: AsRef<[GateNode<Predicate>]>> Gate<Predicate, Storage> {
    /// Evaluate a stable predicate once per visited node without allocating.
    ///
    /// # Parameters
    ///
    /// - `frames`: at least `self.required_scratch_len()` frames.
    /// - `cache`: at least `self.nodes().len()` slots, reset on entry.
    /// - `evaluate_leaf`: the truth value for a visited leaf in this decision.
    ///
    /// # Returns
    ///
    /// The root value with left-to-right short-circuiting.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] for insufficient storage or an invalid arena.
    pub fn evaluate_memoized_with_scratch<Evaluator>(
        &self,
        frames: &mut [EvalFrame],
        cache: &mut [Option<bool>],
        mut evaluate_leaf: Evaluator,
    ) -> Result<bool, GateError>
    where
        Evaluator: FnMut(&Predicate) -> bool,
    {
        infallible_result(
            self.try_evaluate_memoized_with_scratch(frames, cache, |leaf| Ok(evaluate_leaf(leaf))),
        )
    }

    /// Evaluate a gate with reusable storage and a fallible stable predicate.
    ///
    /// # Parameters
    ///
    /// - `frames`: at least `self.required_scratch_len()` frames.
    /// - `cache`: one slot per node, reset even after a prior callback failed.
    /// - `evaluate_leaf`: fallible truth lookup for each visited leaf node.
    ///
    /// # Returns
    ///
    /// The root value or an inner [`GateError`] for insufficient storage or invalid data.
    ///
    /// # Errors
    ///
    /// Returns the first predicate failure directly and stops traversal.
    pub fn try_evaluate_memoized_with_scratch<Failure, Evaluator>(
        &self,
        frames: &mut [EvalFrame],
        cache: &mut [Option<bool>],
        mut evaluate_leaf: Evaluator,
    ) -> Result<Result<bool, GateError>, Failure>
    where
        Evaluator: FnMut(&Predicate) -> Result<bool, Failure>,
    {
        let mut arena: MemoArena<'_, Predicate> =
            match MemoArena::prepare(self.nodes(), self.depth(), frames, cache) {
                Ok(prepared) => prepared,
                Err(error) => return Ok(Err(error)),
            };

        arena.evaluate(self.root(), &mut evaluate_leaf)
    }
}

impl<Predicate, Outcome, Nodes, Rules> Policy<Predicate, Outcome, Nodes, Rules>
where
    Nodes: AsRef<[GateNode<Predicate>]>,
    Rules: AsRef<[PolicyRule<Outcome>]>,
{
    /// Select the first outcome using shared node results without allocating.
    ///
    /// # Parameters
    ///
    /// - `frames`: at least `self.required_scratch_len()` frames.
    /// - `cache`: one slot per arena node, cleared once per decision.
    /// - `evaluate_leaf`: predicate stable for the entire decision.
    ///
    /// # Returns
    ///
    /// The first matching outcome or the fallback.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] for insufficient storage or invalid arena data.
    pub fn select_first_memoized_with_scratch<Evaluator>(
        &self,
        frames: &mut [EvalFrame],
        cache: &mut [Option<bool>],
        evaluate_leaf: Evaluator,
    ) -> Result<&Outcome, GateError>
    where
        Evaluator: FnMut(&Predicate) -> bool,
    {
        self.select_first_memoized_with_source_scratch(frames, cache, evaluate_leaf)
            .map(|(outcome, _source)| outcome)
    }

    /// Select the first outcome with a fallible predicate and reusable storage.
    ///
    /// # Parameters
    ///
    /// - `frames`: at least `self.required_scratch_len()` frames.
    /// - `cache`: one slot per arena node, cleared once per decision.
    /// - `evaluate_leaf`: fallible predicate stable for the entire decision.
    ///
    /// # Returns
    ///
    /// The first matching outcome or the fallback.
    ///
    /// # Errors
    ///
    /// Returns callback failures directly and storage or arena errors as an inner [`GateError`].
    pub fn try_select_first_memoized_with_scratch<Failure, Evaluator>(
        &self,
        frames: &mut [EvalFrame],
        cache: &mut [Option<bool>],
        evaluate_leaf: Evaluator,
    ) -> Result<Result<&Outcome, GateError>, Failure>
    where
        Evaluator: FnMut(&Predicate) -> Result<bool, Failure>,
    {
        let selected: Result<(&Outcome, SelectionSource), GateError> =
            self.try_select_first_memoized_with_source_scratch(frames, cache, evaluate_leaf)?;
        Ok(selected.map(|(outcome, _source)| outcome))
    }

    /// Stop at the first matching rule, sharing node results across rules.
    ///
    /// # Parameters
    ///
    /// - `frames`: at least `self.required_scratch_len()` frames.
    /// - `cache`: one slot per arena node, cleared once per decision.
    /// - `evaluate_leaf`: predicate stable for the entire decision.
    ///
    /// # Returns
    ///
    /// The selected outcome and its rule index or fallback source.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] for insufficient storage or invalid arena data.
    pub fn select_first_memoized_with_source_scratch<Evaluator>(
        &self,
        frames: &mut [EvalFrame],
        cache: &mut [Option<bool>],
        mut evaluate_leaf: Evaluator,
    ) -> Result<(&Outcome, SelectionSource), GateError>
    where
        Evaluator: FnMut(&Predicate) -> bool,
    {
        infallible_result(self.try_select_first_memoized_with_source_scratch(
            frames,
            cache,
            |leaf| Ok(evaluate_leaf(leaf)),
        ))
    }

    /// Stop at the first matching rule, sharing node results across rules.
    ///
    /// # Parameters
    ///
    /// - `frames`: at least `self.required_scratch_len()` frames.
    /// - `cache`: one slot per arena node, cleared once per decision.
    /// - `evaluate_leaf`: fallible predicate stable for the entire decision.
    ///
    /// # Returns
    ///
    /// The selected outcome and its rule index or fallback source.
    ///
    /// # Errors
    ///
    /// Returns callback failures directly and storage or arena errors as an inner [`GateError`].
    pub fn try_select_first_memoized_with_source_scratch<Failure, Evaluator>(
        &self,
        frames: &mut [EvalFrame],
        cache: &mut [Option<bool>],
        mut evaluate_leaf: Evaluator,
    ) -> Result<Result<(&Outcome, SelectionSource), GateError>, Failure>
    where
        Evaluator: FnMut(&Predicate) -> Result<bool, Failure>,
    {
        let mut arena: MemoArena<'_, Predicate> =
            match MemoArena::prepare(self.nodes(), self.max_depth(), frames, cache) {
                Ok(prepared) => prepared,
                Err(error) => return Ok(Err(error)),
            };

        for (index, rule) in self.rules().iter().enumerate() {
            match arena.evaluate(rule.gate_root, &mut evaluate_leaf)? {
                Err(error) => return Ok(Err(error)),
                Ok(false) => {}
                Ok(true) => return Ok(Ok((&rule.outcome, SelectionSource::Rule(index)))),
            }
        }

        Ok(Ok((self.fallback(), SelectionSource::Fallback)))
    }

    /// Visit all matching rules in order, sharing node results across rules.
    ///
    /// # Parameters
    ///
    /// - `frames`: at least `self.required_scratch_len()` frames.
    /// - `cache`: one slot per arena node, cleared once per decision.
    /// - `evaluate_leaf`: predicate stable for the entire decision.
    /// - `on_match`: receives the index and outcome of each matching rule.
    ///
    /// # Returns
    ///
    /// The number of matches. The fallback does not count as a match.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] for insufficient storage or invalid arena data.
    /// Earlier calls to `on_match` are not rolled back on failure.
    pub fn select_all_memoized_with_scratch<Evaluator, Visitor>(
        &self,
        frames: &mut [EvalFrame],
        cache: &mut [Option<bool>],
        mut evaluate_leaf: Evaluator,
        on_match: Visitor,
    ) -> Result<usize, GateError>
    where
        Evaluator: FnMut(&Predicate) -> bool,
        Visitor: FnMut(usize, &Outcome),
    {
        infallible_result(self.try_select_all_memoized_with_scratch(
            frames,
            cache,
            |leaf| Ok(evaluate_leaf(leaf)),
            on_match,
        ))
    }

    /// Visit all matching rules in order, sharing node results across rules.
    ///
    /// # Parameters
    ///
    /// - `frames`: at least `self.required_scratch_len()` frames.
    /// - `cache`: one slot per arena node, cleared once per decision.
    /// - `evaluate_leaf`: fallible predicate stable for the entire decision.
    /// - `on_match`: receives the index and outcome of each matching rule.
    ///
    /// # Returns
    ///
    /// The number of matches. The fallback does not count as a match.
    ///
    /// # Errors
    ///
    /// Returns callback failures directly and storage or arena errors as an inner [`GateError`].
    /// Earlier calls to `on_match` are not rolled back on failure.
    pub fn try_select_all_memoized_with_scratch<Failure, Evaluator, Visitor>(
        &self,
        frames: &mut [EvalFrame],
        cache: &mut [Option<bool>],
        mut evaluate_leaf: Evaluator,
        mut on_match: Visitor,
    ) -> Result<Result<usize, GateError>, Failure>
    where
        Evaluator: FnMut(&Predicate) -> Result<bool, Failure>,
        Visitor: FnMut(usize, &Outcome),
    {
        let mut arena: MemoArena<'_, Predicate> =
            match MemoArena::prepare(self.nodes(), self.max_depth(), frames, cache) {
                Ok(prepared) => prepared,
                Err(error) => return Ok(Err(error)),
            };

        let mut match_count: usize = 0;
        for (index, rule) in self.rules().iter().enumerate() {
            match arena.evaluate(rule.gate_root, &mut evaluate_leaf)? {
                Err(error) => return Ok(Err(error)),
                Ok(false) => {}
                Ok(true) => {
                    on_match(index, &rule.outcome);
                    match_count = match match_count.checked_add(1) {
                        Some(count) => count,
                        None => return Ok(Err(GateError::CountOverflow)),
                    };
                }
            }
        }

        Ok(Ok(match_count))
    }
}
