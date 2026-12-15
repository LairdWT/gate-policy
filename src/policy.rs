//! Deterministic ordered selection policies (`Policy`) with mandatory explicit fallback.

use core::convert::Infallible;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::builder::GateBuilder;
use crate::eval::eval_nodes_with_scratch;
#[cfg(not(feature = "alloc"))]
use crate::models::NO_ALLOC_VALIDATION_CAP;
pub(crate) use crate::models::PolicyRule;
use crate::models::{
    EvalFrame, GateError, GateNode, HARD_STACK_CAP, NodeIndex, SelectionSource, ValidationLimits,
};

/// Borrowed slice-backed validated policy usable in `const` and `#![no_std]` code.
pub type PolicyRef<'arena, P, O> = Policy<P, O, &'arena [GateNode<P>], &'arena [PolicyRule<O>]>;

/// Fixed-array-backed validated policy usable in `const` and `#![no_std]` code.
pub type ConstPolicy<P, O, const N: usize, const R: usize> =
    Policy<P, O, [GateNode<P>; N], [PolicyRule<O>; R]>;

#[cfg(feature = "alloc")]
/// Owned heap-backed validated policy.
pub type OwnedPolicy<P, O> = Policy<P, O, Vec<GateNode<P>>, Vec<PolicyRule<O>>>;

/// Ordered rule table over a shared [`GateNode`] arena with a mandatory explicit fallback.
#[derive(Debug)]
pub struct Policy<P, O, NodeStorage, RuleStorage> {
    /// Shared topological node arena referenced by every rule.
    pub(crate) nodes: NodeStorage,
    /// Ordered sequence of guarded outcome rules.
    pub(crate) rules: RuleStorage,
    /// Mandatory fallback outcome returned when no rule matches.
    pub(crate) fallback: O,
    /// Maximum validated depth across every rule in `rules`.
    pub(crate) max_depth: u16,
    /// Marker retaining leaf type parameter `P`.
    pub(crate) _leaf_marker: PhantomData<P>,
}

impl<P, O, NodeStorage, RuleStorage> Clone for Policy<P, O, NodeStorage, RuleStorage>
where
    O: Clone,
    NodeStorage: Clone,
    RuleStorage: Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        Self {
            nodes: self.nodes.clone(),
            rules: self.rules.clone(),
            fallback: self.fallback.clone(),
            max_depth: self.max_depth,
            _leaf_marker: PhantomData,
        }
    }
}

impl<P, O, NodeStorage, RuleStorage> Copy for Policy<P, O, NodeStorage, RuleStorage>
where
    O: Copy,
    NodeStorage: Copy,
    RuleStorage: Copy,
{
}

impl<P, O, NodeStorage, RuleStorage> PartialEq for Policy<P, O, NodeStorage, RuleStorage>
where
    O: PartialEq,
    NodeStorage: PartialEq,
    RuleStorage: PartialEq,
{
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.nodes == other.nodes
            && self.rules == other.rules
            && self.fallback == other.fallback
            && self.max_depth == other.max_depth
    }
}

impl<P, O, NodeStorage, RuleStorage> Eq for Policy<P, O, NodeStorage, RuleStorage>
where
    O: Eq,
    NodeStorage: Eq,
    RuleStorage: Eq,
{
}

impl<P, O, NodeStorage, RuleStorage> Hash for Policy<P, O, NodeStorage, RuleStorage>
where
    O: Hash,
    NodeStorage: Hash,
    RuleStorage: Hash,
{
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.nodes.hash(state);
        self.rules.hash(state);
        self.fallback.hash(state);
        self.max_depth.hash(state);
    }
}

impl<P, O, NodeStorage, RuleStorage> Policy<P, O, NodeStorage, RuleStorage>
where
    NodeStorage: AsRef<[GateNode<P>]>,
    RuleStorage: AsRef<[PolicyRule<O>]>,
{
    /// Validates `nodes` and every rule root in `rules`, binding `fallback` explicitly.
    ///
    /// # Parameters
    ///
    /// - `nodes`: shared topological node storage.
    /// - `rules`: ordered rule entries referencing roots inside `nodes`.
    /// - `fallback`: mandatory outcome selected when no rule matches.
    /// - `limits`: structural depth and node-count limits.
    ///
    /// # Returns
    ///
    /// A validated [`Policy`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] when any rule root or arena node fails validation.
    pub fn from_parts(
        nodes: NodeStorage,
        rules: RuleStorage,
        fallback: O,
        limits: ValidationLimits,
    ) -> Result<Self, GateError> {
        let node_slice: &[GateNode<P>] = nodes.as_ref();
        let rule_slice: &[PolicyRule<O>] = rules.as_ref();
        let rule_count: u32 = u32::try_from(rule_slice.len())
            .map_err(|_conversion_error| GateError::CountOverflow)?;
        if rule_count > limits.max_rules {
            return Err(GateError::RuleLimitExceeded {
                count: rule_count,
                max_rules: limits.max_rules,
            });
        }
        let node_count: u32 = u32::try_from(node_slice.len())
            .map_err(|_conversion_error| GateError::CountOverflow)?;
        if node_count > limits.max_nodes {
            return Err(GateError::NodeLimitExceeded {
                count: node_count,
                max_nodes: limits.max_nodes,
            });
        }
        validate_arena_topology(node_slice)?;
        if rule_slice.is_empty() {
            return Ok(Self::from_validated_unchecked(nodes, rules, fallback, 0));
        }
        if node_slice.is_empty() {
            return Err(GateError::EmptyArena);
        }
        let max_depth: u16 = compute_policy_max_depth(node_slice, rule_slice, node_count, limits)?;
        Ok(Self::from_validated_unchecked(
            nodes, rules, fallback, max_depth,
        ))
    }

    /// Returns the shared validated node slice.
    ///
    /// # Returns
    ///
    /// Borrowed slice of all [`GateNode`] values.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[GateNode<P>] {
        self.nodes.as_ref()
    }

    /// Returns the ordered rule slice.
    ///
    /// # Returns
    ///
    /// Borrowed slice of [`PolicyRule`] entries.
    #[inline]
    #[must_use]
    pub fn rules(&self) -> &[PolicyRule<O>] {
        self.rules.as_ref()
    }

    /// Returns the mandatory explicit fallback outcome.
    ///
    /// # Returns
    ///
    /// Borrowed reference to the fallback outcome `O`.
    #[inline]
    #[must_use]
    pub const fn fallback(&self) -> &O {
        &self.fallback
    }

    /// Returns the maximum validated depth across all rules.
    ///
    /// # Returns
    ///
    /// Maximum rule tree depth (`0` when `rules` is empty).
    #[inline]
    #[must_use]
    pub const fn max_depth(&self) -> u16 {
        self.max_depth
    }

    /// Size a caller-owned evaluation stack in a constant expression.
    ///
    /// # Returns
    ///
    /// The maximum [`crate::EvalFrame`] count across rules, or zero for fallback only.
    #[inline]
    #[must_use]
    pub const fn required_scratch_len(&self) -> usize {
        crate::models::scratch_len(self.max_depth)
    }

    /// Returns a borrowed [`PolicyRef`] view over this policy's validated arena and rules.
    ///
    /// # Returns
    ///
    /// A lightweight borrowed view sharing the same validated nodes, rules, and depth.
    #[inline]
    #[must_use]
    pub fn as_ref_policy(&self) -> PolicyRef<'_, P, O>
    where
        O: Clone,
    {
        Policy::from_validated_unchecked(
            self.nodes.as_ref(),
            self.rules.as_ref(),
            self.fallback.clone(),
            self.max_depth,
        )
    }

    /// Evaluates rules in order and returns the first matching outcome or the fallback.
    ///
    /// # Parameters
    ///
    /// - `evaluate_leaf`: closure evaluating each visited symbolic leaf.
    ///
    /// # Returns
    ///
    /// `Ok(&O)` pointing to the first matching rule's outcome or `self.fallback()`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] if `self.max_depth() > HARD_STACK_CAP`.
    pub fn select_first<F>(&self, evaluate_leaf: F) -> Result<&O, GateError>
    where
        F: FnMut(&P) -> bool,
    {
        let (outcome, _source): (&O, SelectionSource) =
            self.select_first_with_source(evaluate_leaf)?;
        Ok(outcome)
    }

    /// Evaluates rules in order and returns both the selected outcome and its [`SelectionSource`].
    ///
    /// # Parameters
    ///
    /// - `evaluate_leaf`: closure evaluating each visited symbolic leaf.
    ///
    /// # Returns
    ///
    /// `Ok((&O, SelectionSource))` naming either `Rule(index)` or `Fallback`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] if `self.max_depth() > HARD_STACK_CAP`.
    pub fn select_first_with_source<F>(
        &self,
        evaluate_leaf: F,
    ) -> Result<(&O, SelectionSource), GateError>
    where
        F: FnMut(&P) -> bool,
    {
        let mut scratch: [EvalFrame; HARD_STACK_CAP] = [EvalFrame::EMPTY; HARD_STACK_CAP];
        self.select_first_with_source_scratch(&mut scratch, evaluate_leaf)
    }

    /// Evaluates every rule in order and invokes `on_match` for each matching outcome.
    ///
    /// # Parameters
    ///
    /// - `evaluate_leaf`: closure evaluating each visited symbolic leaf.
    /// - `on_match`: callback receiving `(rule_index, &outcome)` for every matching rule.
    ///
    /// # Returns
    ///
    /// `Ok(usize)` reporting the total number of matching rules (`0` if none matched).
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] if `self.max_depth() > HARD_STACK_CAP`.
    pub fn select_all<F, M>(&self, evaluate_leaf: F, on_match: M) -> Result<usize, GateError>
    where
        F: FnMut(&P) -> bool,
        M: FnMut(usize, &O),
    {
        let mut scratch: [EvalFrame; HARD_STACK_CAP] = [EvalFrame::EMPTY; HARD_STACK_CAP];
        self.select_all_with_scratch(&mut scratch, evaluate_leaf, on_match)
    }

    /// Evaluates rules in order using a caller-owned `scratch` buffer and returns the first match or fallback.
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.max_depth()`.
    /// - `evaluate_leaf`: closure evaluating each visited symbolic leaf.
    ///
    /// # Returns
    ///
    /// `Ok(&O)` pointing to the first matching rule's outcome or `self.fallback()`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] when `scratch.len() < self.max_depth()`.
    pub fn select_first_with_scratch<F>(
        &self,
        scratch: &mut [EvalFrame],
        evaluate_leaf: F,
    ) -> Result<&O, GateError>
    where
        F: FnMut(&P) -> bool,
    {
        let (outcome, _source): (&O, SelectionSource) =
            self.select_first_with_source_scratch(scratch, evaluate_leaf)?;
        Ok(outcome)
    }

    /// Evaluates rules in order using caller-owned `scratch`, returning the selected outcome and [`SelectionSource`].
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.max_depth()`.
    /// - `evaluate_leaf`: closure evaluating each visited symbolic leaf.
    ///
    /// # Returns
    ///
    /// `Ok((&O, SelectionSource))` naming either `Rule(index)` or `Fallback`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] when `scratch.len() < self.max_depth()`.
    pub fn select_first_with_source_scratch<F>(
        &self,
        scratch: &mut [EvalFrame],
        mut evaluate_leaf: F,
    ) -> Result<(&O, SelectionSource), GateError>
    where
        F: FnMut(&P) -> bool,
    {
        let outcome: Result<Result<(&O, SelectionSource), GateError>, Infallible> = self
            .try_select_first_with_source_scratch(
                scratch,
                |leaf: &P| -> Result<bool, Infallible> { Ok(evaluate_leaf(leaf)) },
            );
        match outcome {
            Ok(inner) => inner,
            Err(never_error) => match never_error {},
        }
    }

    /// Evaluates every rule in order using caller-owned `scratch` and invokes `on_match` for each match.
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.max_depth()`.
    /// - `evaluate_leaf`: closure evaluating each visited symbolic leaf.
    /// - `on_match`: callback receiving `(rule_index, &outcome)` for every matching rule.
    ///
    /// # Returns
    ///
    /// `Ok(usize)` reporting the total number of matching rules (`0` if none matched).
    ///
    /// # Errors
    ///
    /// Returns [`GateError::StackCapacityExceeded`] when `scratch.len() < self.max_depth()`.
    pub fn select_all_with_scratch<F, M>(
        &self,
        scratch: &mut [EvalFrame],
        mut evaluate_leaf: F,
        on_match: M,
    ) -> Result<usize, GateError>
    where
        F: FnMut(&P) -> bool,
        M: FnMut(usize, &O),
    {
        let outcome: Result<Result<usize, GateError>, Infallible> = self
            .try_select_all_with_scratch(
                scratch,
                |leaf: &P| -> Result<bool, Infallible> { Ok(evaluate_leaf(leaf)) },
                on_match,
            );
        match outcome {
            Ok(inner) => inner,
            Err(never_error) => match never_error {},
        }
    }

    /// Evaluates rules in order with a fallible leaf callback, returning the first match or fallback.
    ///
    /// # Parameters
    ///
    /// - `evaluate_leaf`: fallible closure returning `Result<bool, E>` per visited leaf.
    ///
    /// # Returns
    ///
    /// `Ok(Ok(&O))` on success, `Ok(Err(GateError))` if stack capacity is exceeded,
    /// or `Err(E)` on the first leaf failure.
    ///
    /// # Errors
    ///
    /// Propagates the first leaf error `E` without evaluating remaining rules or short-circuited leaves.
    pub fn try_select_first<E, F>(&self, evaluate_leaf: F) -> Result<Result<&O, GateError>, E>
    where
        F: FnMut(&P) -> Result<bool, E>,
    {
        let selection: Result<(&O, SelectionSource), GateError> =
            self.try_select_first_with_source(evaluate_leaf)?;
        match selection {
            Ok((outcome, _source)) => Ok(Ok(outcome)),
            Err(error) => Ok(Err(error)),
        }
    }

    /// Evaluates rules in order with a fallible leaf callback, returning the outcome and [`SelectionSource`].
    ///
    /// # Parameters
    ///
    /// - `evaluate_leaf`: fallible closure returning `Result<bool, E>` per visited leaf.
    ///
    /// # Returns
    ///
    /// `Ok(Ok((&O, SelectionSource)))` on success, `Ok(Err(GateError))` if stack capacity is exceeded,
    /// or `Err(E)` on the first leaf failure.
    ///
    /// # Errors
    ///
    /// Propagates the first leaf error `E` without evaluating remaining rules or short-circuited leaves.
    pub fn try_select_first_with_source<E, F>(
        &self,
        evaluate_leaf: F,
    ) -> Result<Result<(&O, SelectionSource), GateError>, E>
    where
        F: FnMut(&P) -> Result<bool, E>,
    {
        let mut scratch: [EvalFrame; HARD_STACK_CAP] = [EvalFrame::EMPTY; HARD_STACK_CAP];
        self.try_select_first_with_source_scratch(&mut scratch, evaluate_leaf)
    }

    /// Evaluates every rule in order with a fallible leaf callback and invokes `on_match` per match.
    ///
    /// # Parameters
    ///
    /// - `evaluate_leaf`: fallible closure returning `Result<bool, E>` per visited leaf.
    /// - `on_match`: callback receiving `(rule_index, &outcome)` for every matching rule.
    ///
    /// # Returns
    ///
    /// `Ok(Ok(usize))` reporting the total match count, `Ok(Err(GateError))` if stack capacity is exceeded,
    /// or `Err(E)` on the first leaf failure.
    ///
    /// # Errors
    ///
    /// Propagates the first leaf error `E` without evaluating remaining rules.
    pub fn try_select_all<E, F, M>(
        &self,
        evaluate_leaf: F,
        on_match: M,
    ) -> Result<Result<usize, GateError>, E>
    where
        F: FnMut(&P) -> Result<bool, E>,
        M: FnMut(usize, &O),
    {
        let mut scratch: [EvalFrame; HARD_STACK_CAP] = [EvalFrame::EMPTY; HARD_STACK_CAP];
        self.try_select_all_with_scratch(&mut scratch, evaluate_leaf, on_match)
    }

    /// Evaluates rules in order using caller-owned `scratch` and a fallible leaf callback,
    /// returning the first match or fallback.
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.max_depth()`.
    /// - `evaluate_leaf`: fallible closure returning `Result<bool, E>` per visited leaf.
    ///
    /// # Returns
    ///
    /// `Ok(Ok(&O))` on success, `Ok(Err(GateError))` if stack capacity is exceeded,
    /// or `Err(E)` on the first leaf failure.
    ///
    /// # Errors
    ///
    /// Propagates the first leaf error `E` without evaluating remaining rules or short-circuited leaves.
    pub fn try_select_first_with_scratch<E, F>(
        &self,
        scratch: &mut [EvalFrame],
        evaluate_leaf: F,
    ) -> Result<Result<&O, GateError>, E>
    where
        F: FnMut(&P) -> Result<bool, E>,
    {
        let selection: Result<(&O, SelectionSource), GateError> =
            self.try_select_first_with_source_scratch(scratch, evaluate_leaf)?;
        match selection {
            Ok((outcome, _source)) => Ok(Ok(outcome)),
            Err(error) => Ok(Err(error)),
        }
    }

    /// Evaluates rules in order using caller-owned `scratch` and a fallible leaf callback,
    /// returning the selected outcome and [`SelectionSource`].
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.max_depth()`.
    /// - `evaluate_leaf`: fallible closure returning `Result<bool, E>` per visited leaf.
    ///
    /// # Returns
    ///
    /// `Ok(Ok((&O, SelectionSource)))` on success, `Ok(Err(GateError))` if stack capacity is exceeded,
    /// or `Err(E)` on the first leaf failure.
    ///
    /// # Errors
    ///
    /// Propagates the first leaf error `E` without evaluating remaining rules or short-circuited leaves.
    pub fn try_select_first_with_source_scratch<E, F>(
        &self,
        scratch: &mut [EvalFrame],
        mut evaluate_leaf: F,
    ) -> Result<Result<(&O, SelectionSource), GateError>, E>
    where
        F: FnMut(&P) -> Result<bool, E>,
    {
        for (rule_index, rule) in self.rules.as_ref().iter().enumerate() {
            let match_outcome: Result<bool, GateError> = eval_nodes_with_scratch(
                self.nodes.as_ref(),
                rule.gate_root,
                self.max_depth,
                scratch,
                &mut evaluate_leaf,
            )?;
            let matched: bool = match match_outcome {
                Ok(value) => value,
                Err(error) => return Ok(Err(error)),
            };
            if !matched {
                continue;
            }
            return Ok(Ok((&rule.outcome, SelectionSource::Rule(rule_index))));
        }

        Ok(Ok((&self.fallback, SelectionSource::Fallback)))
    }

    /// Evaluates every rule in order using caller-owned `scratch` and a fallible leaf callback,
    /// invoking `on_match` per match.
    ///
    /// # Parameters
    ///
    /// - `scratch`: caller-owned slice of [`EvalFrame`] with length `>= self.max_depth()`.
    /// - `evaluate_leaf`: fallible closure returning `Result<bool, E>` per visited leaf.
    /// - `on_match`: callback receiving `(rule_index, &outcome)` for every matching rule.
    ///
    /// # Returns
    ///
    /// `Ok(Ok(usize))` reporting the total match count, `Ok(Err(GateError))` if stack capacity is exceeded,
    /// or `Err(E)` on the first leaf failure.
    ///
    /// # Errors
    ///
    /// Propagates the first leaf error `E` without evaluating remaining rules.
    pub fn try_select_all_with_scratch<E, F, M>(
        &self,
        scratch: &mut [EvalFrame],
        mut evaluate_leaf: F,
        mut on_match: M,
    ) -> Result<Result<usize, GateError>, E>
    where
        F: FnMut(&P) -> Result<bool, E>,
        M: FnMut(usize, &O),
    {
        let mut match_count: usize = 0;
        for (rule_index, rule) in self.rules.as_ref().iter().enumerate() {
            let match_outcome: Result<bool, GateError> = eval_nodes_with_scratch(
                self.nodes.as_ref(),
                rule.gate_root,
                self.max_depth,
                scratch,
                &mut evaluate_leaf,
            )?;
            let matched: bool = match match_outcome {
                Ok(value) => value,
                Err(error) => return Ok(Err(error)),
            };
            if !matched {
                continue;
            }
            on_match(rule_index, &rule.outcome);
            match_count = match match_count.checked_add(1) {
                Some(next_count) => next_count,
                None => return Ok(Err(GateError::CountOverflow)),
            };
        }

        Ok(Ok(match_count))
    }

    /// Constructs a [`Policy`] from already-validated internal parts.
    #[inline]
    pub(crate) const fn from_validated_unchecked(
        nodes: NodeStorage,
        rules: RuleStorage,
        fallback: O,
        max_depth: u16,
    ) -> Self {
        Self { nodes, rules, fallback, max_depth, _leaf_marker: PhantomData }
    }
}

#[cfg(feature = "alloc")]
/// Incremental builder for constructing validated [`OwnedPolicy`] tables over one shared arena.
#[derive(Clone, Debug)]
pub struct PolicyBuilder<P, O> {
    /// Shared gate arena builder.
    gates: GateBuilder<P>,
    /// Ordered rule list.
    rules: Vec<PolicyRule<O>>,
    /// Mandatory explicit fallback outcome.
    fallback: O,
}

#[cfg(feature = "alloc")]
impl<P, O> PolicyBuilder<P, O> {
    /// Creates a new policy builder with a mandatory explicit `fallback` outcome.
    ///
    /// # Parameters
    ///
    /// - `fallback`: outcome returned when no rule matches.
    ///
    /// # Returns
    ///
    /// An empty [`PolicyBuilder`] using [`ValidationLimits::DEFAULT`].
    #[inline]
    #[must_use]
    pub const fn new(fallback: O) -> Self {
        Self { gates: GateBuilder::new(), rules: Vec::new(), fallback }
    }

    /// Creates a new policy builder with explicit [`ValidationLimits`].
    ///
    /// # Parameters
    ///
    /// - `fallback`: outcome returned when no rule matches.
    /// - `limits`: structural depth and node-count bounds.
    ///
    /// # Returns
    ///
    /// An empty [`PolicyBuilder`] configured with `limits`.
    #[inline]
    #[must_use]
    pub const fn with_limits(fallback: O, limits: ValidationLimits) -> Self {
        Self { gates: GateBuilder::with_limits(limits), rules: Vec::new(), fallback }
    }

    /// Returns a mutable reference to the shared [`GateBuilder`] for defining rule conditions.
    ///
    /// # Returns
    ///
    /// Mutable reference to the internal [`GateBuilder`].
    #[inline]
    #[must_use]
    pub fn gates_mut(&mut self) -> &mut GateBuilder<P> {
        &mut self.gates
    }

    /// Appends one ordered `(gate_root, outcome)` rule.
    ///
    /// # Parameters
    ///
    /// - `gate_root`: [`NodeIndex`] created inside [`Self::gates_mut`].
    /// - `outcome`: typed outcome returned when `gate_root` evaluates to `true`.
    pub fn push_rule(&mut self, gate_root: NodeIndex, outcome: O) {
        self.rules.push(PolicyRule::new(gate_root, outcome));
    }

    /// Validates all accumulated nodes and rules and returns an [`OwnedPolicy`].
    ///
    /// # Returns
    ///
    /// A validated [`OwnedPolicy`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if any rule root or arena node fails validation.
    pub fn build(self) -> Result<OwnedPolicy<P, O>, GateError> {
        let (nodes, limits): (Vec<GateNode<P>>, ValidationLimits) = self.gates.into_parts();
        Policy::from_parts(nodes, self.rules, self.fallback, limits)
    }
}

/// Child index summary extracted from one [`GateNode`].
#[derive(Clone, Copy, Debug)]
enum NodeChildren {
    /// Leaf or constant node with no children.
    None,
    /// Unary node with one child index.
    Unary(NodeIndex),
    /// Binary node with left and right child indices.
    Binary(NodeIndex, NodeIndex),
}

/// Extracts zero, one, or two child indices from `node`.
fn node_children<P>(node: &GateNode<P>) -> NodeChildren {
    match node {
        GateNode::True | GateNode::False | GateNode::Leaf(_) => NodeChildren::None,
        GateNode::Not(child) => NodeChildren::Unary(*child),
        GateNode::And(left, right)
        | GateNode::Or(left, right)
        | GateNode::Xor(left, right)
        | GateNode::Nand(left, right)
        | GateNode::Nor(left, right)
        | GateNode::Implies(left, right)
        | GateNode::Xnor(left, right) => NodeChildren::Binary(*left, *right),
    }
}

/// Verifies that `child` strictly precedes `node_index` in the flat arena.
fn validate_child_index(node_index: u32, child: NodeIndex) -> Result<(), GateError> {
    if child.get() >= node_index {
        return Err(GateError::InvalidChildIndex { node_index, child_index: child.get() });
    }
    Ok(())
}

/// Validates topological ordering (`child < node_index`) across every node in `nodes`.
fn validate_arena_topology<P>(nodes: &[GateNode<P>]) -> Result<(), GateError> {
    for (raw_index, node) in nodes.iter().enumerate() {
        let current_index: u32 =
            u32::try_from(raw_index).map_err(|_conversion_error| GateError::CountOverflow)?;
        match node_children(node) {
            NodeChildren::None => {}
            NodeChildren::Unary(child) => validate_child_index(current_index, child)?,
            NodeChildren::Binary(left, right) => {
                validate_child_index(current_index, left)?;
                validate_child_index(current_index, right)?;
            }
        }
    }
    Ok(())
}

/// Validates every rule root index and computes the maximum reachable depth across `rules`.
fn compute_policy_max_depth<P, O>(
    nodes: &[GateNode<P>],
    rules: &[PolicyRule<O>],
    node_count: u32,
    limits: ValidationLimits,
) -> Result<u16, GateError> {
    for rule in rules {
        if rule.gate_root.get() >= node_count {
            return Err(GateError::InvalidRootIndex {
                root_index: rule.gate_root.get(),
                node_count,
            });
        }
    }
    if limits.max_depth == 0 {
        return Err(GateError::DepthLimitExceeded { depth: 1, max_depth: 0 });
    }
    #[cfg(feature = "alloc")]
    {
        compute_policy_depth_alloc(nodes, rules, limits.max_depth)
    }
    #[cfg(not(feature = "alloc"))]
    {
        compute_policy_depth_no_alloc(nodes, rules, limits.max_depth)
    }
}

/// Marks `child` reachable and queues it if not already visited.
#[cfg(feature = "alloc")]
fn push_reachable(
    reachable: &mut [bool],
    stack: &mut Vec<NodeIndex>,
    child: NodeIndex,
) -> Result<(), GateError> {
    let child_usize: usize =
        usize::try_from(child.get()).map_err(|_conversion_error| GateError::CountOverflow)?;
    let flag: &mut bool = reachable
        .get_mut(child_usize)
        .ok_or(GateError::CountOverflow)?;
    if *flag {
        return Ok(());
    }
    *flag = true;
    stack.push(child);
    Ok(())
}

/// Marks every node reachable from at least one rule in `rules`.
#[cfg(feature = "alloc")]
fn mark_policy_reachable<P, O>(
    nodes: &[GateNode<P>],
    rules: &[PolicyRule<O>],
) -> Result<Vec<bool>, GateError> {
    let mut reachable: Vec<bool> = alloc::vec![false; nodes.len()];
    let mut stack: Vec<NodeIndex> = Vec::new();
    for rule in rules {
        push_reachable(&mut reachable, &mut stack, rule.gate_root)?;
    }
    while let Some(current) = stack.pop() {
        let current_usize: usize =
            usize::try_from(current.get()).map_err(|_conversion_error| GateError::CountOverflow)?;
        let node: &GateNode<P> = nodes.get(current_usize).ok_or(GateError::CountOverflow)?;
        match node_children(node) {
            NodeChildren::None => {}
            NodeChildren::Unary(child) => push_reachable(&mut reachable, &mut stack, child)?,
            NodeChildren::Binary(left, right) => {
                push_reachable(&mut reachable, &mut stack, left)?;
                push_reachable(&mut reachable, &mut stack, right)?;
            }
        }
    }
    Ok(reachable)
}

/// Computes the depth of one node from already-computed child depths.
fn compute_single_node_depth<P>(node: &GateNode<P>, depths: &[u16]) -> Result<u16, GateError> {
    match node_children(node) {
        NodeChildren::None => Ok(1),
        NodeChildren::Unary(child) => {
            let child_usize: usize = usize::try_from(child.get())
                .map_err(|_conversion_error| GateError::CountOverflow)?;
            let child_depth: u16 = *depths.get(child_usize).ok_or(GateError::CountOverflow)?;
            child_depth.checked_add(1).ok_or(GateError::CountOverflow)
        }
        NodeChildren::Binary(left, right) => {
            let left_usize: usize = usize::try_from(left.get())
                .map_err(|_conversion_error| GateError::CountOverflow)?;
            let right_usize: usize = usize::try_from(right.get())
                .map_err(|_conversion_error| GateError::CountOverflow)?;
            let left_depth: u16 = *depths.get(left_usize).ok_or(GateError::CountOverflow)?;
            let right_depth: u16 = *depths.get(right_usize).ok_or(GateError::CountOverflow)?;
            let deepest_child: u16 = left_depth.max(right_depth);
            deepest_child.checked_add(1).ok_or(GateError::CountOverflow)
        }
    }
}

/// Computes maximum rule depth across all rules in a single bottom-up arena pass.
#[cfg(feature = "alloc")]
fn compute_policy_depth_alloc<P, O>(
    nodes: &[GateNode<P>],
    rules: &[PolicyRule<O>],
    max_depth: u16,
) -> Result<u16, GateError> {
    let reachable: Vec<bool> = mark_policy_reachable(nodes, rules)?;
    let mut depths: Vec<u16> = alloc::vec![0_u16; nodes.len()];
    for (index, is_reachable) in reachable.iter().enumerate() {
        if !*is_reachable {
            continue;
        }
        let node: &GateNode<P> = nodes.get(index).ok_or(GateError::CountOverflow)?;
        let node_depth: u16 = compute_single_node_depth(node, &depths)?;
        if node_depth > max_depth {
            return Err(GateError::DepthLimitExceeded { depth: node_depth, max_depth });
        }
        let depth_slot: &mut u16 = depths.get_mut(index).ok_or(GateError::CountOverflow)?;
        *depth_slot = node_depth;
    }
    let mut max_seen_depth: u16 = 0;
    for rule in rules {
        let root_usize: usize = usize::try_from(rule.gate_root.get())
            .map_err(|_conversion_error| GateError::CountOverflow)?;
        let rule_depth: u16 = *depths.get(root_usize).ok_or(GateError::CountOverflow)?;
        max_seen_depth = max_seen_depth.max(rule_depth);
    }
    Ok(max_seen_depth)
}

/// Computes maximum rule depth across all rules using a fixed `[u16; NO_ALLOC_VALIDATION_CAP]` table.
#[cfg(not(feature = "alloc"))]
fn compute_policy_depth_no_alloc<P, O>(
    nodes: &[GateNode<P>],
    rules: &[PolicyRule<O>],
    max_depth: u16,
) -> Result<u16, GateError> {
    let mut max_root: u32 = 0;
    for rule in rules {
        max_root = max_root.max(rule.gate_root.get());
    }
    let max_root_usize: usize =
        usize::try_from(max_root).map_err(|_conversion_error| GateError::CountOverflow)?;
    let required_len: usize = max_root_usize
        .checked_add(1)
        .ok_or(GateError::CountOverflow)?;
    if required_len > NO_ALLOC_VALIDATION_CAP {
        let required_nodes: u32 = u32::try_from(required_len).unwrap_or(u32::MAX);
        let capacity: u32 = u32::try_from(NO_ALLOC_VALIDATION_CAP).unwrap_or(u32::MAX);
        return Err(GateError::ValidationTableCapacityExceeded { required_nodes, capacity });
    }
    let mut depths: [u16; NO_ALLOC_VALIDATION_CAP] = [0_u16; NO_ALLOC_VALIDATION_CAP];
    let prefix: &[GateNode<P>] = nodes.get(..required_len).ok_or(GateError::CountOverflow)?;
    for (index, node) in prefix.iter().enumerate() {
        let node_depth: u16 = compute_single_node_depth(node, &depths)?;
        let depth_slot: &mut u16 = depths.get_mut(index).ok_or(GateError::CountOverflow)?;
        *depth_slot = node_depth;
    }
    let mut max_seen_depth: u16 = 0;
    for rule in rules {
        let root_usize: usize = usize::try_from(rule.gate_root.get())
            .map_err(|_conversion_error| GateError::CountOverflow)?;
        let rule_depth: u16 = *depths.get(root_usize).ok_or(GateError::CountOverflow)?;
        if rule_depth > max_depth {
            return Err(GateError::DepthLimitExceeded { depth: rule_depth, max_depth });
        }
        max_seen_depth = max_seen_depth.max(rule_depth);
    }
    Ok(max_seen_depth)
}
