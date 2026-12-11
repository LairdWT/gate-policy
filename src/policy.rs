//! Deterministic ordered selection policies (`Policy`) with mandatory explicit fallback.

use core::convert::Infallible;

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::arena::validate_nodes;
#[cfg(feature = "alloc")]
use crate::builder::GateBuilder;
use crate::eval::eval_nodes_with_scratch;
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

/// One ordered rule pairing a gate root inside a shared arena with a typed outcome `O`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyRule<O> {
    /// Root [`NodeIndex`] of this rule's condition inside the policy's shared arena.
    pub gate_root: NodeIndex,
    /// Typed outcome returned when this rule's gate evaluates to `true`.
    pub outcome: O,
}

impl<O> PolicyRule<O> {
    /// Creates a new policy rule.
    ///
    /// # Parameters
    ///
    /// - `gate_root`: root [`NodeIndex`] of the condition gate.
    /// - `outcome`: typed outcome value selected when the gate matches.
    ///
    /// # Returns
    ///
    /// A [`PolicyRule`] binding `gate_root` to `outcome`.
    #[inline]
    #[must_use]
    pub const fn new(gate_root: NodeIndex, outcome: O) -> Self {
        Self { gate_root, outcome }
    }
}

/// Ordered rule table over a shared [`GateNode`] arena with a mandatory explicit fallback.
#[derive(Clone, Debug, PartialEq, Eq)]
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
    pub(crate) _leaf_marker: core::marker::PhantomData<P>,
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

        if rule_slice.is_empty() {
            let node_count: u32 = match u32::try_from(node_slice.len()) {
                Ok(count) => count,
                Err(_) => return Err(GateError::CountOverflow),
            };
            if node_count > limits.max_nodes {
                return Err(GateError::NodeLimitExceeded {
                    count: node_count,
                    max_nodes: limits.max_nodes,
                });
            }
            return Ok(Self::from_validated_unchecked(nodes, rules, fallback, 0));
        }

        let mut max_depth: u16 = 0;
        for rule in rule_slice {
            let rule_depth: u16 = validate_nodes(node_slice, rule.gate_root, limits)?;
            max_depth = max_depth.max(rule_depth);
        }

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
        mut evaluate_leaf: F,
    ) -> Result<(&O, SelectionSource), GateError>
    where
        F: FnMut(&P) -> bool,
    {
        let mut scratch: [EvalFrame; HARD_STACK_CAP] = [EvalFrame::EMPTY; HARD_STACK_CAP];
        for (rule_index, rule) in self.rules.as_ref().iter().enumerate() {
            let matched: bool =
                self.eval_rule_with_scratch(rule.gate_root, &mut scratch, &mut evaluate_leaf)?;
            if !matched {
                continue;
            }
            return Ok((&rule.outcome, SelectionSource::Rule(rule_index)));
        }

        Ok((&self.fallback, SelectionSource::Fallback))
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
    pub fn select_all<F, M>(
        &self,
        mut evaluate_leaf: F,
        mut on_match: M,
    ) -> Result<usize, GateError>
    where
        F: FnMut(&P) -> bool,
        M: FnMut(usize, &O),
    {
        let mut scratch: [EvalFrame; HARD_STACK_CAP] = [EvalFrame::EMPTY; HARD_STACK_CAP];
        let mut match_count: usize = 0;
        for (rule_index, rule) in self.rules.as_ref().iter().enumerate() {
            let matched: bool =
                self.eval_rule_with_scratch(rule.gate_root, &mut scratch, &mut evaluate_leaf)?;
            if !matched {
                continue;
            }
            on_match(rule_index, &rule.outcome);
            match_count = match match_count.checked_add(1) {
                Some(next_count) => next_count,
                None => return Err(GateError::CountOverflow),
            };
        }

        Ok(match_count)
    }

    /// Evaluates one rule root using a caller-owned `scratch` frame buffer.
    fn eval_rule_with_scratch<F>(
        &self,
        gate_root: NodeIndex,
        scratch: &mut [EvalFrame],
        evaluate_leaf: &mut F,
    ) -> Result<bool, GateError>
    where
        F: FnMut(&P) -> bool,
    {
        let outcome: Result<Result<bool, GateError>, Infallible> = eval_nodes_with_scratch(
            self.nodes.as_ref(),
            gate_root,
            self.max_depth,
            scratch,
            &mut |leaf: &P| -> Result<bool, Infallible> { Ok(evaluate_leaf(leaf)) },
        );
        match outcome {
            Ok(inner) => inner,
            Err(never) => match never {},
        }
    }

    /// Constructs a [`Policy`] from already-validated internal parts.
    #[inline]
    pub(crate) const fn from_validated_unchecked(
        nodes: NodeStorage,
        rules: RuleStorage,
        fallback: O,
        max_depth: u16,
    ) -> Self {
        Self { nodes, rules, fallback, max_depth, _leaf_marker: core::marker::PhantomData }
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
