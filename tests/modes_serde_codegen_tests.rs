//! Integration tests covering simplification modes, `const` evaluation, macros, `serde`, and `codegen`.

#[cfg(feature = "alloc")]
extern crate alloc;

use gate_policy::{
    ConstGate, ConstPolicy, GateError, GateNode, GateRef, LeafId, NodeIndex, PolicyRef, PolicyRule,
    SelectionSource, ValidationLimits, const_assert_gate, const_assert_policy,
    define_const_gate_evaluator, define_const_policy_selector,
};

#[cfg(feature = "alloc")]
use gate_policy::{EvalFrame, Gate, GateBuilder, OwnedGate, OwnedPolicy, PolicyBuilder};

/// Symbolic domain leaf used across simplification, normalization, and policy tests.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DomainLeaf {
    /// First boolean predicate.
    Alpha,
    /// Second boolean predicate.
    Beta,
    /// Third boolean predicate.
    Gamma,
    /// Fourth boolean predicate.
    Delta,
}

/// Non-`Eq` leaf wrapper verifying `Gate::simplify` requires only `Clone`.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
struct NonEqLeaf {
    /// Numeric predicate identifier.
    identifier: u8,
}

/// Ordered policy outcome used in `Policy::simplify` tests.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RuleOutcome {
    /// Outcome from a rule that simplifies to constant `false`.
    DroppedFalse,
    /// First conditional outcome retained after simplification.
    FirstMatch,
    /// Second conditional outcome simplified from double negation.
    SecondMatch,
    /// Outcome from a rule that simplifies to constant `true`.
    AlwaysTrue,
    /// Outcome from a rule shadowed by an earlier constant `true` rule.
    Shadowed,
    /// Explicit fallback outcome.
    Fallback,
}

/// Domain condition enum used by `define_const_gate_evaluator!` tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetryCondition {
    /// Request failed with a transient error.
    TransientError,
    /// Attempt count remains under retry budget.
    WithinBudget,
    /// Downstream circuit breaker is open.
    CircuitOpen,
    /// Caller cancelled the operation.
    UserCancelled,
}

/// Evaluation context passed to the `const fn` retry gate evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RetryContext {
    /// Whether the last error is transient.
    transient_error: bool,
    /// Completed attempt count.
    attempts_used: u16,
    /// Maximum permitted attempts.
    max_attempts: u16,
    /// Whether the circuit breaker is open.
    circuit_open: bool,
    /// Whether the caller cancelled.
    user_cancelled: bool,
}

/// Outcome enum selected by compile-time and runtime retry policies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetryAction {
    /// Retry immediately without backoff.
    RetryImmediate,
    /// Stop retrying due to cancellation or open circuit.
    StopFast,
    /// Fallback abort outcome.
    Abort,
}

/// Four-boolean truth-table assignment `[alpha, beta, gamma, delta]`.
#[cfg(feature = "alloc")]
type FlagRow = [bool; 4];

/// Helper converting an unexpected `Err` into a descriptive test assertion failure.
#[cfg(feature = "alloc")]
fn expect_ok<Value, Error: core::fmt::Display>(result: Result<Value, Error>) -> Option<Value> {
    match result {
        Ok(value) => Some(value),
        Err(error) => {
            let failure_message: String = alloc::format!("unexpected error: {error}");
            assert_eq!(failure_message, "expected Ok");
            None
        }
    }
}

/// Evaluates `DomainLeaf` against a four-boolean truth-table row.
#[cfg(feature = "alloc")]
fn eval_domain_leaf(leaf: DomainLeaf, flags: FlagRow) -> bool {
    let [alpha, beta, gamma, delta]: [bool; 4] = flags;
    match leaf {
        DomainLeaf::Alpha => alpha,
        DomainLeaf::Beta => beta,
        DomainLeaf::Gamma => gamma,
        DomainLeaf::Delta => delta,
    }
}

/// Asserts that two gates over `DomainLeaf` have identical truth tables over all 16 inputs.
#[cfg(feature = "alloc")]
fn assert_same_truth_table(original: &OwnedGate<DomainLeaf>, transformed: &OwnedGate<DomainLeaf>) {
    for alpha in [false, true] {
        for beta in [false, true] {
            for gamma in [false, true] {
                for delta in [false, true] {
                    let flags: FlagRow = [alpha, beta, gamma, delta];
                    let expected: Result<bool, GateError> =
                        original.evaluate(|leaf: &DomainLeaf| eval_domain_leaf(*leaf, flags));
                    let actual: Result<bool, GateError> =
                        transformed.evaluate(|leaf: &DomainLeaf| eval_domain_leaf(*leaf, flags));
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}

/// Builds a gate exercising all 9 non-constant `GateNode` operators without constant folding.
#[cfg(feature = "alloc")]
fn build_all_non_constant_operators_gate() -> Option<OwnedGate<DomainLeaf>> {
    let mut builder: GateBuilder<DomainLeaf> = GateBuilder::new();
    let alpha: NodeIndex = expect_ok(builder.leaf(DomainLeaf::Alpha))?;
    let beta: NodeIndex = expect_ok(builder.leaf(DomainLeaf::Beta))?;
    let gamma: NodeIndex = expect_ok(builder.leaf(DomainLeaf::Gamma))?;
    let delta: NodeIndex = expect_ok(builder.leaf(DomainLeaf::Delta))?;
    let not_alpha: NodeIndex = expect_ok(builder.not(alpha))?;
    let and_ab: NodeIndex = expect_ok(builder.and(alpha, beta))?;
    let or_cd: NodeIndex = expect_ok(builder.or(gamma, delta))?;
    let xor_ab: NodeIndex = expect_ok(builder.xor(alpha, beta))?;
    let nand_ab: NodeIndex = expect_ok(builder.nand(alpha, beta))?;
    let nor_cd: NodeIndex = expect_ok(builder.nor(gamma, delta))?;
    let implies_ab: NodeIndex = expect_ok(builder.implies(alpha, beta))?;
    let xnor_cd: NodeIndex = expect_ok(builder.xnor(gamma, delta))?;
    let pair_one: NodeIndex = expect_ok(builder.and(not_alpha, and_ab))?;
    let pair_two: NodeIndex = expect_ok(builder.or(or_cd, xor_ab))?;
    let pair_three: NodeIndex = expect_ok(builder.and(nand_ab, nor_cd))?;
    let pair_four: NodeIndex = expect_ok(builder.or(implies_ab, xnor_cd))?;
    let left_half: NodeIndex = expect_ok(builder.and(pair_one, pair_two))?;
    let right_half: NodeIndex = expect_ok(builder.or(pair_three, pair_four))?;
    let root: NodeIndex = expect_ok(builder.xor(left_half, right_half))?;
    expect_ok(builder.build(root))
}

#[cfg(feature = "alloc")]
#[test]
fn simplify_preserves_all_eleven_operators_and_truth_table() {
    let Some(gate): Option<OwnedGate<DomainLeaf>> = build_all_non_constant_operators_gate() else {
        return;
    };
    let Some(simplified): Option<OwnedGate<DomainLeaf>> = expect_ok(gate.simplify()) else {
        return;
    };
    assert_same_truth_table(&gate, &simplified);

    let has_not: bool = simplified
        .nodes()
        .iter()
        .any(|node: &GateNode<DomainLeaf>| matches!(node, GateNode::Not(_)));
    let has_nand: bool = simplified
        .nodes()
        .iter()
        .any(|node: &GateNode<DomainLeaf>| matches!(node, GateNode::Nand(_, _)));
    let has_nor: bool = simplified
        .nodes()
        .iter()
        .any(|node: &GateNode<DomainLeaf>| matches!(node, GateNode::Nor(_, _)));
    let has_implies: bool = simplified
        .nodes()
        .iter()
        .any(|node: &GateNode<DomainLeaf>| matches!(node, GateNode::Implies(_, _)));
    let has_xnor: bool = simplified
        .nodes()
        .iter()
        .any(|node: &GateNode<DomainLeaf>| matches!(node, GateNode::Xnor(_, _)));
    assert!(has_not);
    assert!(has_nand);
    assert!(has_nor);
    assert!(has_implies);
    assert!(has_xnor);

    let Some(const_true_gate): Option<OwnedGate<DomainLeaf>> =
        expect_ok(OwnedGate::from_nodes(alloc::vec![GateNode::True]))
    else {
        return;
    };
    let Some(const_false_gate): Option<OwnedGate<DomainLeaf>> =
        expect_ok(OwnedGate::from_nodes(alloc::vec![GateNode::False]))
    else {
        return;
    };
    assert_eq!(
        const_true_gate.simplify().as_ref().map(Gate::nodes),
        Ok([GateNode::True].as_slice())
    );
    assert_eq!(
        const_false_gate.simplify().as_ref().map(Gate::nodes),
        Ok([GateNode::False].as_slice())
    );
}

#[cfg(feature = "alloc")]
#[test]
fn simplify_folds_double_negation_and_constants() {
    let mut builder: GateBuilder<DomainLeaf> = GateBuilder::new();
    let Some(alpha): Option<NodeIndex> = expect_ok(builder.leaf(DomainLeaf::Alpha)) else {
        return;
    };
    let Some(beta): Option<NodeIndex> = expect_ok(builder.leaf(DomainLeaf::Beta)) else {
        return;
    };
    let Some(const_true): Option<NodeIndex> = expect_ok(builder.constant_true()) else {
        return;
    };
    let Some(const_false): Option<NodeIndex> = expect_ok(builder.constant_false()) else {
        return;
    };
    let Some(not_once): Option<NodeIndex> = expect_ok(builder.not(alpha)) else {
        return;
    };
    let Some(not_twice): Option<NodeIndex> = expect_ok(builder.not(not_once)) else {
        return;
    };
    let Some(and_identity): Option<NodeIndex> = expect_ok(builder.and(not_twice, const_true))
    else {
        return;
    };
    let Some(dead_false_branch): Option<NodeIndex> = expect_ok(builder.and(beta, const_false))
    else {
        return;
    };
    let Some(root): Option<NodeIndex> = expect_ok(builder.or(and_identity, dead_false_branch))
    else {
        return;
    };
    let Some(gate): Option<OwnedGate<DomainLeaf>> = expect_ok(builder.build(root)) else {
        return;
    };
    let Some(simplified): Option<OwnedGate<DomainLeaf>> = expect_ok(gate.simplify()) else {
        return;
    };
    assert_eq!(simplified.nodes(), &[GateNode::Leaf(DomainLeaf::Alpha)]);
    assert_eq!(simplified.root(), NodeIndex::new(0));
    assert_same_truth_table(&gate, &simplified);
}

#[cfg(feature = "alloc")]
#[test]
fn simplify_works_without_eq_and_folds_derived_constants() {
    let mut non_eq_builder: GateBuilder<NonEqLeaf> = GateBuilder::new();
    let Some(leaf_node): Option<NodeIndex> =
        expect_ok(non_eq_builder.leaf(NonEqLeaf { identifier: 7 }))
    else {
        return;
    };
    let Some(const_false): Option<NodeIndex> = expect_ok(non_eq_builder.constant_false()) else {
        return;
    };
    let Some(implies_node): Option<NodeIndex> =
        expect_ok(non_eq_builder.implies(const_false, leaf_node))
    else {
        return;
    };
    let Some(non_eq_gate): Option<OwnedGate<NonEqLeaf>> =
        expect_ok(non_eq_builder.build(implies_node))
    else {
        return;
    };
    let Some(simplified_non_eq): Option<OwnedGate<NonEqLeaf>> = expect_ok(non_eq_gate.simplify())
    else {
        return;
    };
    assert_eq!(simplified_non_eq.nodes().len(), 1);
    assert_eq!(
        simplified_non_eq.evaluate(|leaf: &NonEqLeaf| leaf.identifier == 7),
        Ok(true)
    );
}

#[cfg(feature = "alloc")]
#[test]
fn simplify_eq_deduplicates_dag_and_applies_complement_laws() {
    let mut dedup_builder: GateBuilder<DomainLeaf> = GateBuilder::new();
    let Some(alpha_one): Option<NodeIndex> = expect_ok(dedup_builder.leaf(DomainLeaf::Alpha))
    else {
        return;
    };
    let Some(alpha_two): Option<NodeIndex> = expect_ok(dedup_builder.leaf(DomainLeaf::Alpha))
    else {
        return;
    };
    let Some(beta_one): Option<NodeIndex> = expect_ok(dedup_builder.leaf(DomainLeaf::Beta)) else {
        return;
    };
    let Some(beta_two): Option<NodeIndex> = expect_ok(dedup_builder.leaf(DomainLeaf::Beta)) else {
        return;
    };
    let Some(and_one): Option<NodeIndex> = expect_ok(dedup_builder.and(alpha_one, beta_one)) else {
        return;
    };
    let Some(and_two): Option<NodeIndex> = expect_ok(dedup_builder.and(alpha_two, beta_two)) else {
        return;
    };
    let Some(or_dup): Option<NodeIndex> = expect_ok(dedup_builder.or(and_one, and_two)) else {
        return;
    };
    let Some(dup_gate): Option<OwnedGate<DomainLeaf>> = expect_ok(dedup_builder.build(or_dup))
    else {
        return;
    };
    let Some(deduped): Option<OwnedGate<DomainLeaf>> = expect_ok(dup_gate.simplify_eq()) else {
        return;
    };
    assert_eq!(
        deduped.nodes(),
        &[
            GateNode::Leaf(DomainLeaf::Alpha),
            GateNode::Leaf(DomainLeaf::Beta),
            GateNode::And(NodeIndex::new(0), NodeIndex::new(1)),
        ]
    );
    assert_same_truth_table(&dup_gate, &deduped);
}

#[cfg(feature = "alloc")]
#[test]
fn simplify_eq_folds_and_or_implies_complements() {
    let Some(and_comp_gate): Option<OwnedGate<DomainLeaf>> =
        expect_ok(OwnedGate::from_nodes(alloc::vec![
            GateNode::Leaf(DomainLeaf::Alpha),
            GateNode::Leaf(DomainLeaf::Alpha),
            GateNode::Not(NodeIndex::new(1)),
            GateNode::And(NodeIndex::new(0), NodeIndex::new(2)),
        ]))
    else {
        return;
    };
    let Some(and_simplified): Option<OwnedGate<DomainLeaf>> =
        expect_ok(and_comp_gate.simplify_eq())
    else {
        return;
    };
    assert_eq!(and_simplified.nodes(), &[GateNode::False]);

    let Some(or_comp_gate): Option<OwnedGate<DomainLeaf>> =
        expect_ok(OwnedGate::from_nodes(alloc::vec![
            GateNode::Leaf(DomainLeaf::Beta),
            GateNode::Leaf(DomainLeaf::Beta),
            GateNode::Not(NodeIndex::new(1)),
            GateNode::Or(NodeIndex::new(0), NodeIndex::new(2)),
        ]))
    else {
        return;
    };
    let Some(or_simplified): Option<OwnedGate<DomainLeaf>> = expect_ok(or_comp_gate.simplify_eq())
    else {
        return;
    };
    assert_eq!(or_simplified.nodes(), &[GateNode::True]);

    let Some(implies_self_gate): Option<OwnedGate<DomainLeaf>> =
        expect_ok(OwnedGate::from_nodes(alloc::vec![
            GateNode::Leaf(DomainLeaf::Gamma),
            GateNode::Leaf(DomainLeaf::Gamma),
            GateNode::Implies(NodeIndex::new(0), NodeIndex::new(1)),
        ]))
    else {
        return;
    };
    let Some(implies_simplified): Option<OwnedGate<DomainLeaf>> =
        expect_ok(implies_self_gate.simplify_eq())
    else {
        return;
    };
    assert_eq!(implies_simplified.nodes(), &[GateNode::True]);
}

#[cfg(feature = "alloc")]
#[test]
fn normalize_lowers_derived_operators_with_identical_truth_table() {
    let mut builder: GateBuilder<DomainLeaf> = GateBuilder::new();
    let Some(alpha): Option<NodeIndex> = expect_ok(builder.leaf(DomainLeaf::Alpha)) else {
        return;
    };
    let Some(beta): Option<NodeIndex> = expect_ok(builder.leaf(DomainLeaf::Beta)) else {
        return;
    };
    let Some(gamma): Option<NodeIndex> = expect_ok(builder.leaf(DomainLeaf::Gamma)) else {
        return;
    };
    let Some(delta): Option<NodeIndex> = expect_ok(builder.leaf(DomainLeaf::Delta)) else {
        return;
    };
    let Some(nand_ab): Option<NodeIndex> = expect_ok(builder.nand(alpha, beta)) else {
        return;
    };
    let Some(nor_cd): Option<NodeIndex> = expect_ok(builder.nor(gamma, delta)) else {
        return;
    };
    let Some(implies_node): Option<NodeIndex> = expect_ok(builder.implies(nand_ab, nor_cd)) else {
        return;
    };
    let Some(xnor_node): Option<NodeIndex> = expect_ok(builder.xnor(implies_node, alpha)) else {
        return;
    };
    let Some(gate): Option<OwnedGate<DomainLeaf>> = expect_ok(builder.build(xnor_node)) else {
        return;
    };
    let Some(normalized): Option<OwnedGate<DomainLeaf>> = expect_ok(gate.normalize()) else {
        return;
    };
    for node in normalized.nodes() {
        let is_canonical: bool = match *node {
            GateNode::True
            | GateNode::False
            | GateNode::Leaf(_)
            | GateNode::Not(_)
            | GateNode::And(_, _)
            | GateNode::Or(_, _)
            | GateNode::Xor(_, _) => true,
            GateNode::Nand(_, _)
            | GateNode::Nor(_, _)
            | GateNode::Implies(_, _)
            | GateNode::Xnor(_, _) => false,
        };
        assert!(is_canonical);
    }
    assert_same_truth_table(&gate, &normalized);
}

/// Builds a policy with a constant-`false` rule and a rule shadowed by constant `true`.
#[cfg(feature = "alloc")]
fn build_simplifiable_policy() -> Option<OwnedPolicy<DomainLeaf, RuleOutcome>> {
    let mut builder: PolicyBuilder<DomainLeaf, RuleOutcome> =
        PolicyBuilder::new(RuleOutcome::Fallback);
    let alpha: NodeIndex = expect_ok(builder.gates_mut().leaf(DomainLeaf::Alpha))?;
    let beta: NodeIndex = expect_ok(builder.gates_mut().leaf(DomainLeaf::Beta))?;
    let gamma: NodeIndex = expect_ok(builder.gates_mut().leaf(DomainLeaf::Gamma))?;
    let const_false: NodeIndex = expect_ok(builder.gates_mut().constant_false())?;
    let const_true: NodeIndex = expect_ok(builder.gates_mut().constant_true())?;
    let dead_rule_root: NodeIndex = expect_ok(builder.gates_mut().and(alpha, const_false))?;
    let double_not_beta: NodeIndex = expect_ok(builder.gates_mut().not(beta))?;
    let simplified_beta: NodeIndex = expect_ok(builder.gates_mut().not(double_not_beta))?;
    let always_true_root: NodeIndex = expect_ok(builder.gates_mut().or(gamma, const_true))?;
    builder.push_rule(dead_rule_root, RuleOutcome::DroppedFalse);
    builder.push_rule(alpha, RuleOutcome::FirstMatch);
    builder.push_rule(simplified_beta, RuleOutcome::SecondMatch);
    builder.push_rule(always_true_root, RuleOutcome::AlwaysTrue);
    builder.push_rule(gamma, RuleOutcome::Shadowed);
    expect_ok(builder.build())
}

#[cfg(feature = "alloc")]
#[test]
fn policy_simplify_drops_false_rules_and_prunes_shadowed_rules() {
    let Some(policy): Option<OwnedPolicy<DomainLeaf, RuleOutcome>> = build_simplifiable_policy()
    else {
        return;
    };
    let Some(simplified): Option<OwnedPolicy<DomainLeaf, RuleOutcome>> =
        expect_ok(policy.simplify(ValidationLimits::DEFAULT))
    else {
        return;
    };
    assert_eq!(simplified.rules().len(), 3);
    assert_eq!(
        simplified
            .rules()
            .first()
            .map(|rule: &PolicyRule<RuleOutcome>| rule.outcome),
        Some(RuleOutcome::FirstMatch)
    );
    assert_eq!(
        simplified
            .rules()
            .get(1)
            .map(|rule: &PolicyRule<RuleOutcome>| rule.outcome),
        Some(RuleOutcome::SecondMatch)
    );
    assert_eq!(
        simplified
            .rules()
            .get(2)
            .map(|rule: &PolicyRule<RuleOutcome>| rule.outcome),
        Some(RuleOutcome::AlwaysTrue)
    );
    assert!(simplified.nodes().len() < policy.nodes().len());

    for alpha in [false, true] {
        for beta in [false, true] {
            for gamma in [false, true] {
                let flags: FlagRow = [alpha, beta, gamma, false];
                let expected: Result<&RuleOutcome, GateError> =
                    policy.select_first(|leaf: &DomainLeaf| eval_domain_leaf(*leaf, flags));
                let actual: Result<&RuleOutcome, GateError> =
                    simplified.select_first(|leaf: &DomainLeaf| eval_domain_leaf(*leaf, flags));
                assert_eq!(actual, expected);
            }
        }
    }
}

/// Asserts 16-row truth-table equivalence for gates deeper than `HARD_STACK_CAP = 64`.
#[cfg(feature = "alloc")]
fn assert_same_truth_table_with_scratch(
    original: &OwnedGate<DomainLeaf>,
    transformed: &OwnedGate<DomainLeaf>,
) {
    let mut scratch: [EvalFrame; 128] = [EvalFrame::EMPTY; 128];
    for alpha in [false, true] {
        for beta in [false, true] {
            for gamma in [false, true] {
                for delta in [false, true] {
                    let flags: FlagRow = [alpha, beta, gamma, delta];
                    let expected: Result<bool, GateError> = original
                        .evaluate_with_scratch(&mut scratch, |leaf: &DomainLeaf| {
                            eval_domain_leaf(*leaf, flags)
                        });
                    let actual: Result<bool, GateError> = transformed
                        .evaluate_with_scratch(&mut scratch, |leaf: &DomainLeaf| {
                            eval_domain_leaf(*leaf, flags)
                        });
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}

#[cfg(feature = "alloc")]
#[test]
fn simplify_with_limits_succeeds_for_depth_above_64() {
    let deep_limits: ValidationLimits = ValidationLimits::new(128, 256);
    let mut builder: GateBuilder<DomainLeaf> = GateBuilder::with_limits(deep_limits);
    let Some(alpha): Option<NodeIndex> = expect_ok(builder.leaf(DomainLeaf::Alpha)) else {
        return;
    };
    let Some(beta): Option<NodeIndex> = expect_ok(builder.leaf(DomainLeaf::Beta)) else {
        return;
    };
    let mut current: NodeIndex = alpha;
    for step in 0_usize..69_usize {
        let next_res: Result<NodeIndex, GateError> = if (step & 1) == 0 {
            builder.and(current, beta)
        } else {
            builder.or(current, alpha)
        };
        let Some(next_node): Option<NodeIndex> = expect_ok(next_res) else {
            return;
        };
        current = next_node;
    }
    let Some(deep_gate): Option<OwnedGate<DomainLeaf>> = expect_ok(builder.build(current)) else {
        return;
    };
    assert_eq!(deep_gate.depth(), 70);
    assert_eq!(
        deep_gate.simplify(),
        Err(GateError::DepthLimitExceeded { depth: 65, max_depth: 64 })
    );
    assert_eq!(
        deep_gate.simplify_eq(),
        Err(GateError::DepthLimitExceeded { depth: 65, max_depth: 64 })
    );
    let Some(simplified): Option<OwnedGate<DomainLeaf>> =
        expect_ok(deep_gate.simplify_with_limits(deep_limits))
    else {
        return;
    };
    assert_eq!(simplified.depth(), 70);
    assert_same_truth_table_with_scratch(&deep_gate, &simplified);
    let Some(simplified_eq): Option<OwnedGate<DomainLeaf>> =
        expect_ok(deep_gate.simplify_eq_with_limits(deep_limits))
    else {
        return;
    };
    assert_eq!(simplified_eq.depth(), 70);
    assert_same_truth_table_with_scratch(&deep_gate, &simplified_eq);
}

#[cfg(feature = "alloc")]
#[test]
fn normalize_with_limits_succeeds_when_lowering_exceeds_depth_64() {
    let deep_limits: ValidationLimits = ValidationLimits::new(128, 256);
    let mut builder: GateBuilder<DomainLeaf> = GateBuilder::with_limits(deep_limits);
    let Some(alpha): Option<NodeIndex> = expect_ok(builder.leaf(DomainLeaf::Alpha)) else {
        return;
    };
    let Some(beta): Option<NodeIndex> = expect_ok(builder.leaf(DomainLeaf::Beta)) else {
        return;
    };
    let mut current: NodeIndex = beta;
    for _step in 0_usize..36_usize {
        let Some(next_node): Option<NodeIndex> = expect_ok(builder.implies(current, alpha)) else {
            return;
        };
        current = next_node;
    }
    let Some(gate): Option<OwnedGate<DomainLeaf>> = expect_ok(builder.build(current)) else {
        return;
    };
    assert_eq!(gate.depth(), 37);
    assert_eq!(
        gate.normalize(),
        Err(GateError::DepthLimitExceeded { depth: 65, max_depth: 64 })
    );
    let Some(normalized): Option<OwnedGate<DomainLeaf>> =
        expect_ok(gate.normalize_with_limits(deep_limits))
    else {
        return;
    };
    assert_eq!(normalized.depth(), 73);
    assert_same_truth_table_with_scratch(&gate, &normalized);
}

/// Builds a policy exercising complement-law folding and DAG deduplication in `simplify_eq`.
#[cfg(feature = "alloc")]
fn build_simplify_eq_policy() -> Option<OwnedPolicy<DomainLeaf, RuleOutcome>> {
    let mut builder: PolicyBuilder<DomainLeaf, RuleOutcome> =
        PolicyBuilder::new(RuleOutcome::Fallback);
    let alpha_one: NodeIndex = expect_ok(builder.gates_mut().leaf(DomainLeaf::Alpha))?;
    let alpha_two: NodeIndex = expect_ok(builder.gates_mut().leaf(DomainLeaf::Alpha))?;
    let not_alpha: NodeIndex = expect_ok(builder.gates_mut().not(alpha_two))?;
    let false_rule: NodeIndex = expect_ok(builder.gates_mut().and(alpha_one, not_alpha))?;
    let beta_one: NodeIndex = expect_ok(builder.gates_mut().leaf(DomainLeaf::Beta))?;
    let beta_two: NodeIndex = expect_ok(builder.gates_mut().leaf(DomainLeaf::Beta))?;
    let pair_one: NodeIndex = expect_ok(builder.gates_mut().and(alpha_one, beta_one))?;
    let pair_two: NodeIndex = expect_ok(builder.gates_mut().and(alpha_two, beta_two))?;
    let dedup_rule: NodeIndex = expect_ok(builder.gates_mut().or(pair_one, pair_two))?;
    let gamma_one: NodeIndex = expect_ok(builder.gates_mut().leaf(DomainLeaf::Gamma))?;
    let gamma_two: NodeIndex = expect_ok(builder.gates_mut().leaf(DomainLeaf::Gamma))?;
    let not_gamma: NodeIndex = expect_ok(builder.gates_mut().not(gamma_two))?;
    let true_rule: NodeIndex = expect_ok(builder.gates_mut().or(gamma_one, not_gamma))?;
    let delta: NodeIndex = expect_ok(builder.gates_mut().leaf(DomainLeaf::Delta))?;
    builder.push_rule(false_rule, RuleOutcome::DroppedFalse);
    builder.push_rule(dedup_rule, RuleOutcome::FirstMatch);
    builder.push_rule(true_rule, RuleOutcome::AlwaysTrue);
    builder.push_rule(delta, RuleOutcome::Shadowed);
    expect_ok(builder.build())
}

#[cfg(feature = "alloc")]
#[test]
fn policy_simplify_eq_deduplicates_and_applies_complement_laws() {
    let Some(policy): Option<OwnedPolicy<DomainLeaf, RuleOutcome>> = build_simplify_eq_policy()
    else {
        return;
    };
    let Some(simplified): Option<OwnedPolicy<DomainLeaf, RuleOutcome>> =
        expect_ok(policy.simplify_eq(ValidationLimits::DEFAULT))
    else {
        return;
    };
    assert_eq!(simplified.rules().len(), 2);
    assert_eq!(
        simplified
            .rules()
            .first()
            .map(|rule: &PolicyRule<RuleOutcome>| rule.outcome),
        Some(RuleOutcome::FirstMatch)
    );
    assert_eq!(
        simplified
            .rules()
            .get(1)
            .map(|rule: &PolicyRule<RuleOutcome>| rule.outcome),
        Some(RuleOutcome::AlwaysTrue)
    );
    assert_eq!(simplified.nodes().len(), 4);

    for alpha in [false, true] {
        for beta in [false, true] {
            for gamma in [false, true] {
                let flags: FlagRow = [alpha, beta, gamma, false];
                let expected: Result<&RuleOutcome, GateError> =
                    policy.select_first(|leaf: &DomainLeaf| eval_domain_leaf(*leaf, flags));
                let actual: Result<&RuleOutcome, GateError> =
                    simplified.select_first(|leaf: &DomainLeaf| eval_domain_leaf(*leaf, flags));
                assert_eq!(actual, expected);
            }
        }
    }
}

/// Evaluates a `Result<GateRef<LeafId>, GateError>` in a `const` context.
const fn eval_slice_const_result(
    gate_result: Result<GateRef<'_, LeafId>, GateError>,
    leaf_values: &[bool],
) -> Result<bool, GateError> {
    match gate_result {
        Ok(gate) => gate.evaluate_const(leaf_values),
        Err(error) => Err(error),
    }
}

/// Evaluates a `Result<ConstGate<LeafId, COUNT>, GateError>` in a `const` context.
const fn eval_array_const_result<const COUNT: usize>(
    gate_result: Result<ConstGate<LeafId, COUNT>, GateError>,
    leaf_values: &[bool],
) -> Result<bool, GateError> {
    match gate_result {
        Ok(gate) => gate.evaluate_const(leaf_values),
        Err(error) => Err(error),
    }
}

const CONST_SLICE_NODES: &[GateNode<LeafId>] = &[
    GateNode::Leaf(LeafId::new(0)),
    GateNode::Leaf(LeafId::new(1)),
    GateNode::Implies(NodeIndex::new(0), NodeIndex::new(1)),
];

const CONST_SLICE_GATE_RES: Result<GateRef<'static, LeafId>, GateError> = GateRef::from_slice_const(
    CONST_SLICE_NODES,
    NodeIndex::new(2),
    ValidationLimits::DEFAULT,
);

const CONST_ARRAY_GATE_RES: Result<ConstGate<LeafId, 4>, GateError> = ConstGate::from_array_const(
    [
        GateNode::Leaf(LeafId::new(0)),
        GateNode::Leaf(LeafId::new(1)),
        GateNode::Nand(NodeIndex::new(0), NodeIndex::new(1)),
        GateNode::Not(NodeIndex::new(2)),
    ],
    NodeIndex::new(3),
    ValidationLimits::DEFAULT,
);

const INVALID_CHILD_SLICE_RES: Result<GateRef<'static, LeafId>, GateError> =
    GateRef::from_slice_const(
        &[GateNode::Not(NodeIndex::new(0))],
        NodeIndex::new(0),
        ValidationLimits::DEFAULT,
    );

const_assert_gate!(
    eval_slice_const_result(CONST_SLICE_GATE_RES, &[true, false]),
    false
);
const_assert_gate!(
    eval_slice_const_result(CONST_SLICE_GATE_RES, &[false, false]),
    true
);
const_assert_gate!(
    eval_array_const_result(CONST_ARRAY_GATE_RES, &[true, true]),
    true
);
const_assert_gate!(
    eval_array_const_result(CONST_ARRAY_GATE_RES, &[true, false]),
    false
);

const _: () = {
    let has_missing_bit_error: bool = matches!(
        eval_slice_const_result(CONST_SLICE_GATE_RES, &[true]),
        Err(GateError::MissingLeafBit { leaf_id: 1, bit_count: 1 })
    );
    assert!(has_missing_bit_error);
    let has_invalid_child_error: bool = matches!(
        INVALID_CHILD_SLICE_RES,
        Err(GateError::InvalidChildIndex { node_index: 0, child_index: 0 })
    );
    assert!(has_invalid_child_error);
};

#[test]
fn const_eval_slice_and_array_gates_and_missing_leaf_bit() {
    let slice_gate: GateRef<'static, LeafId> = match CONST_SLICE_GATE_RES {
        Ok(validated) => validated,
        Err(error) => {
            assert_eq!(Err::<(), GateError>(error), Ok(()));
            return;
        }
    };
    let array_gate: ConstGate<LeafId, 4> = match CONST_ARRAY_GATE_RES {
        Ok(validated) => validated,
        Err(error) => {
            assert_eq!(Err::<(), GateError>(error), Ok(()));
            return;
        }
    };

    assert_eq!(slice_gate.evaluate_const(&[false, false]), Ok(true));
    assert_eq!(slice_gate.evaluate_const(&[false, true]), Ok(true));
    assert_eq!(slice_gate.evaluate_const(&[true, false]), Ok(false));
    assert_eq!(slice_gate.evaluate_const(&[true, true]), Ok(true));
    assert_eq!(
        slice_gate.evaluate_const(&[true]),
        Err(GateError::MissingLeafBit { leaf_id: 1, bit_count: 1 })
    );
    assert_eq!(slice_gate.evaluate_const(&[false]), Ok(true));

    assert_eq!(array_gate.evaluate_const(&[false, false]), Ok(false));
    assert_eq!(array_gate.evaluate_const(&[true, false]), Ok(false));
    assert_eq!(array_gate.evaluate_const(&[false, true]), Ok(false));
    assert_eq!(array_gate.evaluate_const(&[true, true]), Ok(true));
}

define_const_gate_evaluator!(
    const fn eval_retry_condition(
        gate: &gate_policy::GateRef<'_, RetryCondition>,
        context: &RetryContext,
    ) -> Result<bool, gate_policy::GateError>
    where
        |condition| match *condition {
            RetryCondition::TransientError => context.transient_error,
            RetryCondition::WithinBudget => context.attempts_used < context.max_attempts,
            RetryCondition::CircuitOpen => context.circuit_open,
            RetryCondition::UserCancelled => context.user_cancelled,
        }
);

const RETRY_POLICY_NODES: &[GateNode<RetryCondition>] = &[
    GateNode::Leaf(RetryCondition::UserCancelled),
    GateNode::Leaf(RetryCondition::CircuitOpen),
    GateNode::Or(NodeIndex::new(0), NodeIndex::new(1)),
    GateNode::Leaf(RetryCondition::TransientError),
    GateNode::Leaf(RetryCondition::WithinBudget),
    GateNode::And(NodeIndex::new(3), NodeIndex::new(4)),
    GateNode::Not(NodeIndex::new(2)),
    GateNode::And(NodeIndex::new(5), NodeIndex::new(6)),
];

const RETRY_ALLOW_GATE_RES: Result<GateRef<'static, RetryCondition>, GateError> =
    GateRef::from_slice_const(
        RETRY_POLICY_NODES,
        NodeIndex::new(7),
        ValidationLimits::DEFAULT,
    );

const RETRY_POLICY_RULES: &[PolicyRule<RetryAction>] = &[
    PolicyRule::new(NodeIndex::new(2), RetryAction::StopFast),
    PolicyRule::new(NodeIndex::new(7), RetryAction::RetryImmediate),
];

const CTX_RETRY_OK: RetryContext = RetryContext {
    transient_error: true,
    attempts_used: 1,
    max_attempts: 3,
    circuit_open: false,
    user_cancelled: false,
};

const CTX_CIRCUIT_OPEN: RetryContext = RetryContext {
    transient_error: true,
    attempts_used: 1,
    max_attempts: 3,
    circuit_open: true,
    user_cancelled: false,
};

const CTX_FALLBACK_ABORT: RetryContext = RetryContext {
    transient_error: false,
    attempts_used: 3,
    max_attempts: 3,
    circuit_open: false,
    user_cancelled: false,
};

/// Evaluates `RETRY_ALLOW_GATE_RES` at compile time via `eval_retry_condition`.
const fn eval_retry_gate_result(
    gate_result: Result<GateRef<'_, RetryCondition>, GateError>,
    context: RetryContext,
) -> Result<bool, GateError> {
    match gate_result {
        Ok(gate) => eval_retry_condition(&gate, &context),
        Err(error) => Err(error),
    }
}

/// Evaluates an ordered slice of `PolicyRule<RetryAction>` at compile time.
const fn select_retry_policy_const(
    nodes: &[GateNode<RetryCondition>],
    rules: &[PolicyRule<RetryAction>],
    fallback: RetryAction,
    context: RetryContext,
) -> Result<(RetryAction, SelectionSource), GateError> {
    let mut remaining: &[PolicyRule<RetryAction>] = rules;
    let mut rule_index: usize = 0;
    while let Some((rule, tail)) = remaining.split_first() {
        let gate_ref: GateRef<'_, RetryCondition> =
            match GateRef::from_slice_const(nodes, rule.gate_root, ValidationLimits::DEFAULT) {
                Ok(validated) => validated,
                Err(error) => return Err(error),
            };
        let matched: bool = match eval_retry_condition(&gate_ref, &context) {
            Ok(outcome) => outcome,
            Err(error) => return Err(error),
        };
        if matched {
            return Ok((rule.outcome, SelectionSource::Rule(rule_index)));
        }
        rule_index = match rule_index.checked_add(1) {
            Some(next_index) => next_index,
            None => return Err(GateError::CountOverflow),
        };
        remaining = tail;
    }
    Ok((fallback, SelectionSource::Fallback))
}

const_assert_gate!(
    eval_retry_gate_result(RETRY_ALLOW_GATE_RES, CTX_RETRY_OK),
    true
);
const_assert_gate!(
    eval_retry_gate_result(RETRY_ALLOW_GATE_RES, CTX_CIRCUIT_OPEN),
    false
);
const_assert_policy!(
    select_retry_policy_const(
        RETRY_POLICY_NODES,
        RETRY_POLICY_RULES,
        RetryAction::Abort,
        CTX_CIRCUIT_OPEN,
    ),
    Ok((RetryAction::StopFast, SelectionSource::Rule(0)))
);
const_assert_policy!(
    select_retry_policy_const(
        RETRY_POLICY_NODES,
        RETRY_POLICY_RULES,
        RetryAction::Abort,
        CTX_RETRY_OK,
    ),
    Ok((RetryAction::RetryImmediate, SelectionSource::Rule(1)))
);
const_assert_policy!(
    select_retry_policy_const(
        RETRY_POLICY_NODES,
        RETRY_POLICY_RULES,
        RetryAction::Abort,
        CTX_FALLBACK_ABORT,
    ),
    Ok((RetryAction::Abort, SelectionSource::Fallback))
);

#[test]
fn macro_const_evaluator_matches_runtime_policy_ref() {
    let policy: PolicyRef<'static, RetryCondition, RetryAction> = match PolicyRef::from_parts(
        RETRY_POLICY_NODES,
        RETRY_POLICY_RULES,
        RetryAction::Abort,
        ValidationLimits::DEFAULT,
    ) {
        Ok(validated) => validated,
        Err(error) => {
            assert_eq!(Err::<(), GateError>(error), Ok(()));
            return;
        }
    };

    for context in [CTX_RETRY_OK, CTX_CIRCUIT_OPEN, CTX_FALLBACK_ABORT] {
        let const_selected: Result<(RetryAction, SelectionSource), GateError> =
            select_retry_policy_const(
                RETRY_POLICY_NODES,
                RETRY_POLICY_RULES,
                RetryAction::Abort,
                context,
            );
        let runtime_selected: Result<(&RetryAction, SelectionSource), GateError> = policy
            .select_first_with_source(|condition: &RetryCondition| match *condition {
                RetryCondition::TransientError => context.transient_error,
                RetryCondition::WithinBudget => context.attempts_used < context.max_attempts,
                RetryCondition::CircuitOpen => context.circuit_open,
                RetryCondition::UserCancelled => context.user_cancelled,
            });
        let runtime_owned: Result<(RetryAction, SelectionSource), GateError> = runtime_selected
            .map(|(action, source): (&RetryAction, SelectionSource)| (*action, source));
        assert_eq!(runtime_owned, const_selected);
    }
}

/// Builds a `LEN`-node diamond DAG over `LeafId(0)` at compile time without indexing.
const fn build_const_diamond_nodes<const LEN: usize>(alternating: bool) -> [GateNode<LeafId>; LEN] {
    let mut nodes: [GateNode<LeafId>; LEN] = [GateNode::Leaf(LeafId::new(0)); LEN];
    let mut index: usize = 1;
    let mut prev_u32: u32 = 0;
    while index < LEN {
        let child: NodeIndex = NodeIndex::new(prev_u32);
        let node_value: GateNode<LeafId> = if alternating && (index & 1) == 0 {
            GateNode::Or(child, child)
        } else {
            GateNode::And(child, child)
        };
        if let Some((_prefix, suffix)) = nodes.split_at_mut_checked(index)
            && let Some((slot, _tail)) = suffix.split_first_mut()
        {
            *slot = node_value;
        }
        prev_u32 = prev_u32.saturating_add(1);
        index = index.saturating_add(1);
    }
    nodes
}

const DIAMOND_40_AND_NODES: [GateNode<LeafId>; 40] = build_const_diamond_nodes::<40>(false);
const DIAMOND_40_ALT_NODES: [GateNode<LeafId>; 40] = build_const_diamond_nodes::<40>(true);
const DIAMOND_63_AND_NODES: [GateNode<LeafId>; 63] = build_const_diamond_nodes::<63>(false);
const DIAMOND_63_ALT_NODES: [GateNode<LeafId>; 63] = build_const_diamond_nodes::<63>(true);

const CONST_DIAMOND_40_AND_RES: Result<ConstGate<LeafId, 40>, GateError> =
    ConstGate::from_array_const(
        DIAMOND_40_AND_NODES,
        NodeIndex::new(39),
        ValidationLimits::DEFAULT,
    );
const CONST_DIAMOND_40_ALT_RES: Result<GateRef<'static, LeafId>, GateError> =
    GateRef::from_slice_const(
        &DIAMOND_40_ALT_NODES,
        NodeIndex::new(39),
        ValidationLimits::DEFAULT,
    );
const CONST_DIAMOND_63_AND_RES: Result<ConstGate<LeafId, 63>, GateError> =
    ConstGate::from_array_const(
        DIAMOND_63_AND_NODES,
        NodeIndex::new(62),
        ValidationLimits::DEFAULT,
    );
const CONST_DIAMOND_63_ALT_RES: Result<GateRef<'static, LeafId>, GateError> =
    GateRef::from_slice_const(
        &DIAMOND_63_ALT_NODES,
        NodeIndex::new(62),
        ValidationLimits::DEFAULT,
    );
const CONST_DIAMOND_63_POLICY_RES: Result<PolicyRef<'static, LeafId, u8>, GateError> =
    PolicyRef::from_slices_const(
        &DIAMOND_63_ALT_NODES,
        &[PolicyRule::new(NodeIndex::new(62), 1_u8)],
        0_u8,
        ValidationLimits::DEFAULT,
    );
const CONST_DIAMOND_40_POLICY_RES: Result<ConstPolicy<LeafId, u8, 40, 1>, GateError> =
    ConstPolicy::from_arrays_const(
        DIAMOND_40_ALT_NODES,
        [PolicyRule::new(NodeIndex::new(39), 1_u8)],
        0_u8,
        ValidationLimits::DEFAULT,
    );

const _: () = {
    let ok_40_and: bool = matches!(CONST_DIAMOND_40_AND_RES, Ok(gate) if gate.depth() == 40);
    let ok_40_alt: bool = matches!(CONST_DIAMOND_40_ALT_RES, Ok(gate) if gate.depth() == 40);
    let ok_63_and: bool = matches!(CONST_DIAMOND_63_AND_RES, Ok(gate) if gate.depth() == 63);
    let ok_63_alt: bool = matches!(CONST_DIAMOND_63_ALT_RES, Ok(gate) if gate.depth() == 63);
    let ok_63_pol: bool = matches!(CONST_DIAMOND_63_POLICY_RES, Ok(pol) if pol.max_depth() == 63);
    let ok_40_pol: bool = matches!(CONST_DIAMOND_40_POLICY_RES, Ok(pol) if pol.max_depth() == 40);
    assert!(ok_40_and && ok_40_alt && ok_63_and && ok_63_alt && ok_63_pol && ok_40_pol);
};

const_assert_gate!(
    eval_array_const_result(CONST_DIAMOND_40_AND_RES, &[false]),
    false
);
const_assert_gate!(
    eval_array_const_result(CONST_DIAMOND_63_AND_RES, &[false]),
    false
);

const CONST_POLICY_NODES: &[GateNode<LeafId>] = &[
    GateNode::Leaf(LeafId::new(0)),
    GateNode::Leaf(LeafId::new(1)),
    GateNode::And(NodeIndex::new(0), NodeIndex::new(1)),
    GateNode::Not(NodeIndex::new(0)),
];

const CONST_POLICY_RULES: &[PolicyRule<u8>] = &[
    PolicyRule::new(NodeIndex::new(2), 10_u8),
    PolicyRule::new(NodeIndex::new(3), 20_u8),
];

const CONST_SLICE_POLICY_RES: Result<PolicyRef<'static, LeafId, u8>, GateError> =
    PolicyRef::from_slices_const(
        CONST_POLICY_NODES,
        CONST_POLICY_RULES,
        99_u8,
        ValidationLimits::DEFAULT,
    );

const CONST_ARRAY_POLICY_RES: Result<ConstPolicy<LeafId, u8, 3, 2>, GateError> =
    ConstPolicy::from_arrays_const(
        [
            GateNode::Leaf(LeafId::new(0)),
            GateNode::Leaf(LeafId::new(1)),
            GateNode::Or(NodeIndex::new(0), NodeIndex::new(1)),
        ],
        [
            PolicyRule::new(NodeIndex::new(0), 1_u8),
            PolicyRule::new(NodeIndex::new(2), 2_u8),
        ],
        9_u8,
        ValidationLimits::DEFAULT,
    );

const CONST_POLICY_RULE_LIMIT_RES: Result<ConstPolicy<LeafId, u8, 2, 2>, GateError> =
    ConstPolicy::from_arrays_const(
        [GateNode::True, GateNode::False],
        [
            PolicyRule::new(NodeIndex::new(0), 1_u8),
            PolicyRule::new(NodeIndex::new(1), 2_u8),
        ],
        9_u8,
        ValidationLimits::DEFAULT.with_max_rules(1),
    );

const CONST_POLICY_EMPTY_CYCLIC_RES: Result<PolicyRef<'static, LeafId, u8>, GateError> =
    PolicyRef::from_slices_const(
        &[GateNode::Not(NodeIndex::new(0))],
        &[],
        0_u8,
        ValidationLimits::DEFAULT,
    );

/// Evaluates a `Result<PolicyRef<'_, LeafId, u8>, GateError>` via `select_first_with_source_const`.
const fn eval_slice_policy_const_res(
    policy_res: &Result<PolicyRef<'_, LeafId, u8>, GateError>,
    leaf_values: &[bool],
) -> Result<(u8, SelectionSource), GateError> {
    match policy_res {
        Ok(policy) => match policy.select_first_with_source_const(leaf_values) {
            Ok((outcome, source)) => Ok((*outcome, source)),
            Err(error) => Err(error),
        },
        Err(error) => Err(*error),
    }
}

/// Evaluates a `Result<ConstPolicy<LeafId, u8, N, R>, GateError>` via `select_first_const`.
const fn eval_array_policy_const_res<const NODES: usize, const RULES: usize>(
    policy_res: &Result<ConstPolicy<LeafId, u8, NODES, RULES>, GateError>,
    leaf_values: &[bool],
) -> Result<u8, GateError> {
    match policy_res {
        Ok(policy) => match policy.select_first_const(leaf_values) {
            Ok(outcome) => Ok(*outcome),
            Err(error) => Err(error),
        },
        Err(error) => Err(*error),
    }
}

const_assert_policy!(
    eval_slice_policy_const_res(&CONST_SLICE_POLICY_RES, &[true, true]),
    Ok((10, SelectionSource::Rule(0)))
);
const_assert_policy!(
    eval_slice_policy_const_res(&CONST_SLICE_POLICY_RES, &[false]),
    Ok((20, SelectionSource::Rule(1)))
);
const_assert_policy!(
    eval_slice_policy_const_res(&CONST_SLICE_POLICY_RES, &[true, false]),
    Ok((99, SelectionSource::Fallback))
);
const_assert_policy!(
    eval_slice_policy_const_res(&CONST_SLICE_POLICY_RES, &[true]),
    Err(GateError::MissingLeafBit { leaf_id: 1, bit_count: 1 })
);
const_assert_policy!(
    eval_array_policy_const_res(&CONST_ARRAY_POLICY_RES, &[false, true]),
    Ok(2)
);
const_assert_policy!(
    eval_array_policy_const_res(&CONST_ARRAY_POLICY_RES, &[false, false]),
    Ok(9)
);
const_assert_policy!(
    CONST_POLICY_RULE_LIMIT_RES,
    Err(GateError::RuleLimitExceeded { count: 2, max_rules: 1 })
);
const_assert_policy!(
    CONST_POLICY_EMPTY_CYCLIC_RES,
    Err(GateError::InvalidChildIndex { node_index: 0, child_index: 0 })
);

define_const_policy_selector!(
    const fn select_retry_const_with_source<'policy>(
        policy: &'policy gate_policy::PolicyRef<'policy, RetryCondition, RetryAction>,
        context: &RetryContext,
    ) -> Result<(&'policy RetryAction, gate_policy::SelectionSource), gate_policy::GateError>
    where
        |condition| match *condition {
            RetryCondition::TransientError => context.transient_error,
            RetryCondition::WithinBudget => context.attempts_used < context.max_attempts,
            RetryCondition::CircuitOpen => context.circuit_open,
            RetryCondition::UserCancelled => context.user_cancelled,
        }
);

define_const_policy_selector!(
    const fn select_retry_const_outcome<'policy>(
        policy: &'policy gate_policy::PolicyRef<'policy, RetryCondition, RetryAction>,
        context: &RetryContext,
    ) -> Result<&'policy RetryAction, gate_policy::GateError>
    where
        |condition| match *condition {
            RetryCondition::TransientError => context.transient_error,
            RetryCondition::WithinBudget => context.attempts_used < context.max_attempts,
            RetryCondition::CircuitOpen => context.circuit_open,
            RetryCondition::UserCancelled => context.user_cancelled,
        }
);

const RETRY_CONST_POLICY_RES: Result<PolicyRef<'static, RetryCondition, RetryAction>, GateError> =
    PolicyRef::from_slices_const(
        RETRY_POLICY_NODES,
        RETRY_POLICY_RULES,
        RetryAction::Abort,
        ValidationLimits::DEFAULT,
    );

/// Evaluates `RETRY_CONST_POLICY_RES` through `select_retry_const_with_source`.
const fn eval_retry_macro_source(
    policy_res: &Result<PolicyRef<'_, RetryCondition, RetryAction>, GateError>,
    context: RetryContext,
) -> Result<(RetryAction, SelectionSource), GateError> {
    match policy_res {
        Ok(policy) => match select_retry_const_with_source(policy, &context) {
            Ok((action, source)) => Ok((*action, source)),
            Err(error) => Err(error),
        },
        Err(error) => Err(*error),
    }
}

/// Evaluates `RETRY_CONST_POLICY_RES` through `select_retry_const_outcome`.
const fn eval_retry_macro_outcome(
    policy_res: &Result<PolicyRef<'_, RetryCondition, RetryAction>, GateError>,
    context: RetryContext,
) -> Result<RetryAction, GateError> {
    match policy_res {
        Ok(policy) => match select_retry_const_outcome(policy, &context) {
            Ok(action) => Ok(*action),
            Err(error) => Err(error),
        },
        Err(error) => Err(*error),
    }
}

const_assert_policy!(
    eval_retry_macro_source(&RETRY_CONST_POLICY_RES, CTX_CIRCUIT_OPEN),
    Ok((RetryAction::StopFast, SelectionSource::Rule(0)))
);
const_assert_policy!(
    eval_retry_macro_source(&RETRY_CONST_POLICY_RES, CTX_RETRY_OK),
    Ok((RetryAction::RetryImmediate, SelectionSource::Rule(1)))
);
const_assert_policy!(
    eval_retry_macro_outcome(&RETRY_CONST_POLICY_RES, CTX_FALLBACK_ABORT),
    Ok(RetryAction::Abort)
);

#[test]
fn const_policy_apis_and_macro_selector_match_runtime() {
    let slice_policy: PolicyRef<'static, LeafId, u8> = match CONST_SLICE_POLICY_RES {
        Ok(validated) => validated,
        Err(error) => {
            assert_eq!(Err::<(), GateError>(error), Ok(()));
            return;
        }
    };
    let array_policy: ConstPolicy<LeafId, u8, 3, 2> = match CONST_ARRAY_POLICY_RES {
        Ok(validated) => validated,
        Err(error) => {
            assert_eq!(Err::<(), GateError>(error), Ok(()));
            return;
        }
    };
    assert_eq!(slice_policy.select_first_const(&[true, true]), Ok(&10_u8));
    assert_eq!(array_policy.select_first_const(&[false, true]), Ok(&2_u8));
    assert_eq!(
        array_policy.select_first_with_source_const(&[false, false]),
        Ok((&9_u8, SelectionSource::Fallback))
    );

    let retry_policy: PolicyRef<'static, RetryCondition, RetryAction> = match RETRY_CONST_POLICY_RES
    {
        Ok(validated) => validated,
        Err(error) => {
            assert_eq!(Err::<(), GateError>(error), Ok(()));
            return;
        }
    };
    for context in [CTX_RETRY_OK, CTX_CIRCUIT_OPEN, CTX_FALLBACK_ABORT] {
        let macro_source: Result<(RetryAction, SelectionSource), GateError> =
            eval_retry_macro_source(&Ok(retry_policy), context);
        let macro_outcome: Result<RetryAction, GateError> =
            eval_retry_macro_outcome(&Ok(retry_policy), context);
        let runtime_source: Result<(RetryAction, SelectionSource), GateError> = retry_policy
            .select_first_with_source(|condition: &RetryCondition| match *condition {
                RetryCondition::TransientError => context.transient_error,
                RetryCondition::WithinBudget => context.attempts_used < context.max_attempts,
                RetryCondition::CircuitOpen => context.circuit_open,
                RetryCondition::UserCancelled => context.user_cancelled,
            })
            .map(|(action, source): (&RetryAction, SelectionSource)| (*action, source));
        assert_eq!(macro_source, runtime_source);
        assert_eq!(
            macro_outcome,
            runtime_source.map(|(action, _source): (RetryAction, SelectionSource)| action)
        );
    }
}

#[cfg(not(feature = "serde"))]
#[test]
fn serde_dev_dependencies_are_linkable() {
    let json_null: serde_json::Value = serde_json::Value::Null;
    assert!(json_null.is_null());
    let err_left: serde::de::value::Error = serde::de::Error::custom("a");
    let err_right: serde::de::value::Error = serde::de::Error::custom("a");
    assert_eq!(err_left, err_right);
}

#[cfg(all(feature = "serde", not(feature = "alloc")))]
#[test]
fn compact_gate_serialize_works_without_alloc() {
    use gate_policy::CompactGate;

    let nodes: [GateNode<LeafId>; 1] = [GateNode::Leaf(LeafId::new(0))];
    let gate: GateRef<'_, LeafId> =
        match GateRef::from_slice_const(&nodes, NodeIndex::new(0), ValidationLimits::DEFAULT) {
            Ok(validated) => validated,
            Err(error) => {
                assert_eq!(Err::<(), GateError>(error), Ok(()));
                return;
            }
        };
    let compact: CompactGate<LeafId, &[GateNode<LeafId>]> = CompactGate(gate);
    assert_eq!(compact.into_inner().evaluate_const(&[true]), Ok(true));
    let json_null: serde_json::Value = serde_json::Value::Null;
    assert!(json_null.is_null());
    let err_left: serde::de::value::Error = serde::de::Error::custom("a");
    let err_right: serde::de::value::Error = serde::de::Error::custom("a");
    assert_eq!(err_left, err_right);
}

#[cfg(all(feature = "serde", feature = "alloc"))]
mod serde_tests {
    use gate_policy::{
        CompactGate, CompactPolicy, DEFAULT_MAX_SERIALIZED_NODES, GateBuilder, GateError, GateNode,
        NodeIndex, OwnedGate, OwnedPolicy, PolicyBuilder, PolicyRule, SelectionSource,
        ValidationLimits, deserialize_compact_gate_with_limits,
        deserialize_compact_policy_with_limits,
    };

    use super::{
        DomainLeaf, FlagRow, build_all_non_constant_operators_gate, eval_domain_leaf, expect_ok,
    };

    /// Compact wire policy type alias for JSON deserialization tests.
    type DecodedCompactPolicy = CompactPolicy<
        SerdeLeaf,
        SerdeOutcome,
        Vec<GateNode<SerdeLeaf>>,
        Vec<PolicyRule<SerdeOutcome>>,
    >;

    /// Serde-enabled domain leaf enum for JSON round-trip tests.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    enum SerdeLeaf {
        /// First predicate.
        Alpha,
        /// Second predicate.
        Beta,
        /// Third predicate.
        Gamma,
        /// Fourth predicate.
        Delta,
    }

    /// Serde-enabled policy outcome enum for JSON round-trip tests.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    enum SerdeOutcome {
        /// Immediate approval outcome.
        Allow,
        /// Rate-limited outcome.
        Throttle,
        /// Explicit fallback rejection.
        Deny,
    }

    /// Evaluates `SerdeLeaf` against four truth-table flags.
    fn eval_serde_leaf(leaf: SerdeLeaf, flags: FlagRow) -> bool {
        let mapped: DomainLeaf = match leaf {
            SerdeLeaf::Alpha => DomainLeaf::Alpha,
            SerdeLeaf::Beta => DomainLeaf::Beta,
            SerdeLeaf::Gamma => DomainLeaf::Gamma,
            SerdeLeaf::Delta => DomainLeaf::Delta,
        };
        eval_domain_leaf(mapped, flags)
    }

    /// Converts an `OwnedGate<DomainLeaf>` into `OwnedGate<SerdeLeaf>` for serde testing.
    fn convert_gate_to_serde(source: &OwnedGate<DomainLeaf>) -> Option<OwnedGate<SerdeLeaf>> {
        let mut nodes: Vec<GateNode<SerdeLeaf>> = Vec::with_capacity(source.nodes().len());
        for node in source.nodes() {
            let converted: GateNode<SerdeLeaf> = match *node {
                GateNode::True => GateNode::True,
                GateNode::False => GateNode::False,
                GateNode::Leaf(DomainLeaf::Alpha) => GateNode::Leaf(SerdeLeaf::Alpha),
                GateNode::Leaf(DomainLeaf::Beta) => GateNode::Leaf(SerdeLeaf::Beta),
                GateNode::Leaf(DomainLeaf::Gamma) => GateNode::Leaf(SerdeLeaf::Gamma),
                GateNode::Leaf(DomainLeaf::Delta) => GateNode::Leaf(SerdeLeaf::Delta),
                GateNode::Not(child) => GateNode::Not(child),
                GateNode::And(left, right) => GateNode::And(left, right),
                GateNode::Or(left, right) => GateNode::Or(left, right),
                GateNode::Xor(left, right) => GateNode::Xor(left, right),
                GateNode::Nand(left, right) => GateNode::Nand(left, right),
                GateNode::Nor(left, right) => GateNode::Nor(left, right),
                GateNode::Implies(left, right) => GateNode::Implies(left, right),
                GateNode::Xnor(left, right) => GateNode::Xnor(left, right),
            };
            nodes.push(converted);
        }
        expect_ok(OwnedGate::from_parts(
            nodes,
            source.root(),
            ValidationLimits::DEFAULT,
        ))
    }

    /// Asserts full 16-row truth-table equivalence between two `OwnedGate<SerdeLeaf>` values.
    fn assert_same_serde_gate_truth_table(
        original: &OwnedGate<SerdeLeaf>,
        decoded: &OwnedGate<SerdeLeaf>,
    ) {
        for alpha in [false, true] {
            for beta in [false, true] {
                for gamma in [false, true] {
                    for delta in [false, true] {
                        let flags: FlagRow = [alpha, beta, gamma, delta];
                        let expected: Result<bool, GateError> =
                            original.evaluate(|leaf: &SerdeLeaf| eval_serde_leaf(*leaf, flags));
                        let actual: Result<bool, GateError> =
                            decoded.evaluate(|leaf: &SerdeLeaf| eval_serde_leaf(*leaf, flags));
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }

    /// Asserts full 16-row `select_first_with_source` equivalence between two serde policies.
    fn assert_same_serde_policy_truth_table(
        original: &OwnedPolicy<SerdeLeaf, SerdeOutcome>,
        decoded: &OwnedPolicy<SerdeLeaf, SerdeOutcome>,
    ) {
        for alpha in [false, true] {
            for beta in [false, true] {
                for gamma in [false, true] {
                    for delta in [false, true] {
                        let flags: FlagRow = [alpha, beta, gamma, delta];
                        let expected: Result<(&SerdeOutcome, SelectionSource), GateError> =
                            original.select_first_with_source(|leaf: &SerdeLeaf| {
                                eval_serde_leaf(*leaf, flags)
                            });
                        let actual: Result<(&SerdeOutcome, SelectionSource), GateError> = decoded
                            .select_first_with_source(|leaf: &SerdeLeaf| {
                                eval_serde_leaf(*leaf, flags)
                            });
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }

    /// Builds a multi-rule `OwnedPolicy<SerdeLeaf, SerdeOutcome>` with shared leaf nodes.
    fn build_serde_test_policy() -> Option<OwnedPolicy<SerdeLeaf, SerdeOutcome>> {
        let mut builder: PolicyBuilder<SerdeLeaf, SerdeOutcome> =
            PolicyBuilder::new(SerdeOutcome::Deny);
        let alpha: NodeIndex = expect_ok(builder.gates_mut().leaf(SerdeLeaf::Alpha))?;
        let beta: NodeIndex = expect_ok(builder.gates_mut().leaf(SerdeLeaf::Beta))?;
        let rule_one: NodeIndex = expect_ok(builder.gates_mut().implies(alpha, beta))?;
        builder.push_rule(rule_one, SerdeOutcome::Allow);
        builder.push_rule(beta, SerdeOutcome::Throttle);
        expect_ok(builder.build())
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn nested_gate_and_policy_json_round_trip() {
        let Some(domain_gate): Option<OwnedGate<DomainLeaf>> =
            build_all_non_constant_operators_gate()
        else {
            return;
        };
        let Some(gate): Option<OwnedGate<SerdeLeaf>> = convert_gate_to_serde(&domain_gate) else {
            return;
        };
        let Some(gate_json): Option<String> = expect_ok(serde_json::to_string(&gate)) else {
            return;
        };
        let Some(decoded_gate): Option<OwnedGate<SerdeLeaf>> =
            expect_ok(serde_json::from_str::<OwnedGate<SerdeLeaf>>(&gate_json))
        else {
            return;
        };
        let Some(reencoded_gate_json): Option<String> =
            expect_ok(serde_json::to_string(&decoded_gate))
        else {
            return;
        };
        assert_eq!(decoded_gate.depth(), gate.depth());
        assert_eq!(reencoded_gate_json, gate_json);
        assert_same_serde_gate_truth_table(&gate, &decoded_gate);

        let Some(policy): Option<OwnedPolicy<SerdeLeaf, SerdeOutcome>> = build_serde_test_policy()
        else {
            return;
        };
        let Some(policy_json): Option<String> = expect_ok(serde_json::to_string(&policy)) else {
            return;
        };
        let Some(decoded_policy): Option<OwnedPolicy<SerdeLeaf, SerdeOutcome>> =
            expect_ok(serde_json::from_str::<OwnedPolicy<SerdeLeaf, SerdeOutcome>>(&policy_json))
        else {
            return;
        };
        let Some(reencoded_policy_json): Option<String> =
            expect_ok(serde_json::to_string(&decoded_policy))
        else {
            return;
        };
        assert_eq!(decoded_policy.max_depth(), policy.max_depth());
        assert_eq!(reencoded_policy_json, policy_json);
        assert_same_serde_policy_truth_table(&policy, &decoded_policy);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn nested_all_and_any_sugar_deserializes_with_expected_semantics() {
        let sugar_json: &str = r#"{
            "rules": [
                {
                    "gate": {"all": [{"leaf": "Alpha"}, {"leaf": "Beta"}, {"not": {"leaf": "Gamma"}}]},
                    "outcome": "Allow"
                },
                {
                    "gate": {"any": [{"leaf": "Gamma"}, {"leaf": "Delta"}]},
                    "outcome": "Throttle"
                }
            ],
            "fallback": "Deny"
        }"#;
        let Some(policy): Option<OwnedPolicy<SerdeLeaf, SerdeOutcome>> =
            expect_ok(serde_json::from_str::<OwnedPolicy<SerdeLeaf, SerdeOutcome>>(sugar_json))
        else {
            return;
        };
        let allow_flags: FlagRow = [true, true, false, false];
        assert_eq!(
            policy.select_first_with_source(|leaf: &SerdeLeaf| eval_serde_leaf(*leaf, allow_flags)),
            Ok((&SerdeOutcome::Allow, SelectionSource::Rule(0)))
        );
        let throttle_flags: FlagRow = [false, false, true, false];
        assert_eq!(
            policy.select_first_with_source(|leaf: &SerdeLeaf| eval_serde_leaf(
                *leaf,
                throttle_flags
            )),
            Ok((&SerdeOutcome::Throttle, SelectionSource::Rule(1)))
        );
        let deny_flags: FlagRow = [true, false, false, false];
        assert_eq!(
            policy.select_first_with_source(|leaf: &SerdeLeaf| eval_serde_leaf(*leaf, deny_flags)),
            Ok((&SerdeOutcome::Deny, SelectionSource::Fallback))
        );

        let Some(empty_all): Option<OwnedGate<SerdeLeaf>> = expect_ok(serde_json::from_str::<
            OwnedGate<SerdeLeaf>,
        >(r#"{"all":[]}"#)) else {
            return;
        };
        let Some(empty_any): Option<OwnedGate<SerdeLeaf>> = expect_ok(serde_json::from_str::<
            OwnedGate<SerdeLeaf>,
        >(r#"{"any":[]}"#)) else {
            return;
        };
        assert_eq!(empty_all.nodes(), &[GateNode::True]);
        assert_eq!(empty_any.nodes(), &[GateNode::False]);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn compact_gate_json_round_trip() {
        let Some(domain_gate): Option<OwnedGate<DomainLeaf>> =
            build_all_non_constant_operators_gate()
        else {
            return;
        };
        let Some(gate): Option<OwnedGate<SerdeLeaf>> = convert_gate_to_serde(&domain_gate) else {
            return;
        };
        let compact_gate: CompactGate<SerdeLeaf, Vec<GateNode<SerdeLeaf>>> =
            CompactGate(gate.clone());
        let Some(gate_json): Option<String> = expect_ok(serde_json::to_string(&compact_gate))
        else {
            return;
        };
        assert!(gate_json.contains(r#""nodes""#));
        assert!(gate_json.contains(r#""root""#));
        let Some(decoded_gate): Option<CompactGate<SerdeLeaf, Vec<GateNode<SerdeLeaf>>>> =
            expect_ok(serde_json::from_str::<
                CompactGate<SerdeLeaf, Vec<GateNode<SerdeLeaf>>>,
            >(&gate_json))
        else {
            return;
        };
        assert_eq!(decoded_gate.into_inner(), gate);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn compact_policy_json_round_trip() {
        let mut builder: PolicyBuilder<SerdeLeaf, SerdeOutcome> =
            PolicyBuilder::new(SerdeOutcome::Deny);
        let Some(alpha): Option<NodeIndex> = expect_ok(builder.gates_mut().leaf(SerdeLeaf::Alpha))
        else {
            return;
        };
        let Some(beta): Option<NodeIndex> = expect_ok(builder.gates_mut().leaf(SerdeLeaf::Beta))
        else {
            return;
        };
        let Some(xnor_node): Option<NodeIndex> = expect_ok(builder.gates_mut().xnor(alpha, beta))
        else {
            return;
        };
        builder.push_rule(xnor_node, SerdeOutcome::Allow);
        let Some(policy): Option<OwnedPolicy<SerdeLeaf, SerdeOutcome>> = expect_ok(builder.build())
        else {
            return;
        };
        let compact_policy: DecodedCompactPolicy = CompactPolicy(policy.clone());
        let Some(policy_json): Option<String> = expect_ok(serde_json::to_string(&compact_policy))
        else {
            return;
        };
        let Some(decoded_policy): Option<DecodedCompactPolicy> =
            expect_ok(serde_json::from_str::<DecodedCompactPolicy>(&policy_json))
        else {
            return;
        };
        assert_eq!(decoded_policy.into_inner(), policy);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn compact_gate_json_rejects_cyclic_and_out_of_bounds_arenas() {
        let invalid_gate_cases: [&str; 4] = [
            r#"{"nodes":[{"Not":0}],"root":0}"#,
            r#"{"nodes":[{"And":[0,1]},{"Leaf":"Alpha"}],"root":0}"#,
            r#"{"nodes":[{"Leaf":"Alpha"},{"Not":5}],"root":1}"#,
            r#"{"nodes":[{"Leaf":"Alpha"}],"root":2}"#,
        ];
        for raw_json in invalid_gate_cases {
            let parsed: Result<
                CompactGate<SerdeLeaf, Vec<GateNode<SerdeLeaf>>>,
                serde_json::Error,
            > = serde_json::from_str(raw_json);
            match parsed {
                Ok(_unexpected_gate) => {
                    let failure_state: &str = "unexpected Ok";
                    assert_eq!(failure_state, "expected Err");
                }
                Err(error) => {
                    let message: String = alloc::format!("{error}");
                    assert!(!message.is_empty());
                }
            }
        }

        let empty_gate: Result<
            CompactGate<SerdeLeaf, Vec<GateNode<SerdeLeaf>>>,
            serde_json::Error,
        > = serde_json::from_str(r#"{"nodes":[],"root":0}"#);
        match empty_gate {
            Ok(_unexpected_gate) => {
                let failure_state: &str = "unexpected Ok";
                assert_eq!(failure_state, "expected Err");
            }
            Err(error) => {
                let empty_error: GateError = GateError::EmptyArena;
                let expected_fragment: String = alloc::format!("{empty_error}");
                let message: String = alloc::format!("{error}");
                assert!(message.contains(&expected_fragment));
            }
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn compact_policy_json_rejects_cyclic_and_out_of_bounds_rules() {
        let invalid_policy_cases: [&str; 2] = [
            r#"{"nodes":[{"True":null}],"rules":[{"gate_root":3,"outcome":"Allow"}],"fallback":"Deny"}"#,
            r#"{"nodes":[{"Xor":[0,0]}],"rules":[{"gate_root":0,"outcome":"Allow"}],"fallback":"Deny"}"#,
        ];
        for raw_json in invalid_policy_cases {
            let parsed: Result<DecodedCompactPolicy, serde_json::Error> =
                serde_json::from_str(raw_json);
            match parsed {
                Ok(_unexpected_policy) => {
                    let failure_state: &str = "unexpected Ok";
                    assert_eq!(failure_state, "expected Err");
                }
                Err(error) => {
                    let message: String = alloc::format!("{error}");
                    assert!(!message.is_empty());
                }
            }
        }
    }

    /// Builds a `len`-node diamond DAG `OwnedGate<SerdeLeaf>` for nested serialization tests.
    fn build_serde_diamond_gate(len: usize, alternating: bool) -> Option<OwnedGate<SerdeLeaf>> {
        let mut builder: GateBuilder<SerdeLeaf> = GateBuilder::new();
        let mut current: NodeIndex = expect_ok(builder.leaf(SerdeLeaf::Alpha))?;
        for step in 1_usize..len {
            let next_node: NodeIndex = if alternating && (step & 1) == 0 {
                expect_ok(builder.or(current, current))?
            } else {
                expect_ok(builder.and(current, current))?
            };
            current = next_node;
        }
        expect_ok(builder.build(current))
    }

    /// Asserts that serializing `value` in nested format fails with `ExpansionLimitExceeded`.
    fn assert_nested_expansion_limit_err<Value: serde::Serialize>(value: &Value) {
        let expected_err: GateError = GateError::ExpansionLimitExceeded {
            count: DEFAULT_MAX_SERIALIZED_NODES.saturating_add(1),
            max_expanded: DEFAULT_MAX_SERIALIZED_NODES,
        };
        let expected_fragment: String = alloc::format!("{expected_err}");
        match serde_json::to_string(value) {
            Ok(_unexpected_json) => {
                let failure_state: &str = "unexpected Ok";
                assert_eq!(failure_state, "expected Err");
            }
            Err(error) => {
                let message: String = alloc::format!("{error}");
                assert!(message.contains(&expected_fragment));
            }
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn nested_serde_diamond_dag_40_and_63_fail_fast_with_expansion_limit_exceeded() {
        let Some(gate_40): Option<OwnedGate<SerdeLeaf>> = build_serde_diamond_gate(40, false)
        else {
            return;
        };
        let Some(gate_63): Option<OwnedGate<SerdeLeaf>> = build_serde_diamond_gate(63, true) else {
            return;
        };
        assert_nested_expansion_limit_err(&gate_40);
        assert_nested_expansion_limit_err(&gate_63);

        let rules_40: Vec<PolicyRule<SerdeOutcome>> =
            [PolicyRule::new(NodeIndex::new(39), SerdeOutcome::Allow)].to_vec();
        let Some(policy_40): Option<OwnedPolicy<SerdeLeaf, SerdeOutcome>> =
            expect_ok(OwnedPolicy::from_parts(
                gate_40.nodes().to_vec(),
                rules_40,
                SerdeOutcome::Deny,
                ValidationLimits::DEFAULT,
            ))
        else {
            return;
        };
        assert_nested_expansion_limit_err(&policy_40);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn compact_policy_with_limits_enforces_max_rules() {
        let compact_policy_json: &str = r#"{
            "nodes":[{"Leaf":"Alpha"},{"Leaf":"Beta"}],
            "rules":[
                {"gate_root":0,"outcome":"Allow"},
                {"gate_root":1,"outcome":"Throttle"},
                {"gate_root":0,"outcome":"Deny"}
            ],
            "fallback":"Deny"
        }"#;
        let limits_two_rules: ValidationLimits = ValidationLimits::DEFAULT.with_max_rules(2);
        let parsed_over_rules: Result<OwnedPolicy<SerdeLeaf, SerdeOutcome>, serde_json::Error> =
            deserialize_compact_policy_with_limits(
                &mut serde_json::Deserializer::from_str(compact_policy_json),
                limits_two_rules,
            );
        let expected_rule_err: GateError = GateError::RuleLimitExceeded { count: 3, max_rules: 2 };
        let expected_rule_msg: String = alloc::format!("{expected_rule_err}");
        match parsed_over_rules {
            Ok(_unexpected_policy) => {
                let failure_state: &str = "unexpected Ok";
                assert_eq!(failure_state, "expected Err");
            }
            Err(error) => {
                let message: String = alloc::format!("{error}");
                assert!(message.contains(&expected_rule_msg));
            }
        }

        let limits_three_rules: ValidationLimits = ValidationLimits::DEFAULT.with_max_rules(3);
        let Some(parsed_ok_policy): Option<OwnedPolicy<SerdeLeaf, SerdeOutcome>> =
            expect_ok(deserialize_compact_policy_with_limits(
                &mut serde_json::Deserializer::from_str(compact_policy_json),
                limits_three_rules,
            ))
        else {
            return;
        };
        assert_eq!(parsed_ok_policy.rules().len(), 3);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn compact_gate_with_limits_enforces_max_nodes() {
        let compact_gate_json: &str =
            r#"{"nodes":[{"Leaf":"Alpha"},{"Leaf":"Beta"},{"And":[0,1]}],"root":2}"#;
        let parsed_over_nodes: Result<OwnedGate<SerdeLeaf>, serde_json::Error> =
            deserialize_compact_gate_with_limits(
                &mut serde_json::Deserializer::from_str(compact_gate_json),
                ValidationLimits::new(8, 2),
            );
        let expected_node_err: GateError = GateError::NodeLimitExceeded { count: 3, max_nodes: 2 };
        let expected_node_msg: String = alloc::format!("{expected_node_err}");
        match parsed_over_nodes {
            Ok(_unexpected_gate) => {
                let failure_state: &str = "unexpected Ok";
                assert_eq!(failure_state, "expected Err");
            }
            Err(error) => {
                let message: String = alloc::format!("{error}");
                assert!(message.contains(&expected_node_msg));
            }
        }
    }
}

#[cfg(feature = "codegen")]
mod codegen_tests {
    use core::fmt;

    use gate_policy::{
        GateBuilder, GateCodegenLeaf, GateNode, NodeIndex, OwnedGate, OwnedPolicy, PolicyBuilder,
        PolicyCodegenOutcome, PolicyRule, ValidationLimits, emit_gate_expr, emit_policy_fn,
    };

    use super::expect_ok;

    /// Codegen leaf enum mapping predicates to struct fields on the context parameter.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum CodegenLeaf {
        /// Admin flag field.
        IsAdmin,
        /// Active session token field.
        HasToken,
    }

    impl GateCodegenLeaf for CodegenLeaf {
        fn emit_expr(&self, input_ident: &str, output: &mut String) -> fmt::Result {
            let field_name: &str = match *self {
                CodegenLeaf::IsAdmin => ".is_admin",
                CodegenLeaf::HasToken => ".has_token",
            };
            output.push_str(input_ident);
            output.push_str(field_name);
            Ok(())
        }
    }

    /// Codegen outcome enum mapping policy outcomes to Rust enum paths.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum CodegenOutcome {
        /// Allow variant.
        Allow,
        /// Audit variant.
        Audit,
        /// Deny variant.
        Deny,
    }

    impl PolicyCodegenOutcome for CodegenOutcome {
        fn emit_outcome(&self, output: &mut String) -> fmt::Result {
            let variant_path: &str = match *self {
                CodegenOutcome::Allow => "Decision::Allow",
                CodegenOutcome::Audit => "Decision::Audit",
                CodegenOutcome::Deny => "Decision::Deny",
            };
            output.push_str(variant_path);
            Ok(())
        }
    }

    /// Builds a gate from `nodes`, emits a Rust expression, and checks `expected_expr`.
    fn assert_emitted_gate(nodes: &[GateNode<CodegenLeaf>], expected_expr: &str) {
        let Some(gate): Option<OwnedGate<CodegenLeaf>> =
            expect_ok(OwnedGate::from_nodes(nodes.to_vec()))
        else {
            return;
        };
        let Some(rendered): Option<String> = expect_ok(emit_gate_expr(&gate, "ctx")) else {
            return;
        };
        assert_eq!(rendered, expected_expr);
    }

    #[test]
    fn emit_gate_expr_covers_all_eleven_operators() {
        let single_cases: [(&[GateNode<CodegenLeaf>], &str); 4] = [
            (&[GateNode::True], "true"),
            (&[GateNode::False], "false"),
            (&[GateNode::Leaf(CodegenLeaf::IsAdmin)], "ctx.is_admin"),
            (
                &[
                    GateNode::Leaf(CodegenLeaf::IsAdmin),
                    GateNode::Not(NodeIndex::new(0)),
                ],
                "!(ctx.is_admin)",
            ),
        ];
        for (nodes, expected_expr) in single_cases {
            assert_emitted_gate(nodes, expected_expr);
        }

        let left: NodeIndex = NodeIndex::new(0);
        let right: NodeIndex = NodeIndex::new(1);
        let binary_cases: [(GateNode<CodegenLeaf>, &str); 7] = [
            (
                GateNode::And(left, right),
                "(ctx.is_admin && ctx.has_token)",
            ),
            (GateNode::Or(left, right), "(ctx.is_admin || ctx.has_token)"),
            (GateNode::Xor(left, right), "(ctx.is_admin ^ ctx.has_token)"),
            (
                GateNode::Nand(left, right),
                "(!(ctx.is_admin && ctx.has_token))",
            ),
            (
                GateNode::Nor(left, right),
                "(!(ctx.is_admin || ctx.has_token))",
            ),
            (
                GateNode::Implies(left, right),
                "(!(ctx.is_admin) || ctx.has_token)",
            ),
            (
                GateNode::Xnor(left, right),
                "(ctx.is_admin == ctx.has_token)",
            ),
        ];
        for (binary_node, expected_expr) in binary_cases {
            let nodes: [GateNode<CodegenLeaf>; 3] = [
                GateNode::Leaf(CodegenLeaf::IsAdmin),
                GateNode::Leaf(CodegenLeaf::HasToken),
                binary_node,
            ];
            assert_emitted_gate(&nodes, expected_expr);
        }
    }

    #[test]
    fn emit_policy_fn_produces_flat_early_returns_and_fallback() {
        let mut builder: PolicyBuilder<CodegenLeaf, CodegenOutcome> =
            PolicyBuilder::new(CodegenOutcome::Deny);
        let Some(admin): Option<NodeIndex> =
            expect_ok(builder.gates_mut().leaf(CodegenLeaf::IsAdmin))
        else {
            return;
        };
        let Some(token): Option<NodeIndex> =
            expect_ok(builder.gates_mut().leaf(CodegenLeaf::HasToken))
        else {
            return;
        };
        let Some(allow_gate): Option<NodeIndex> = expect_ok(builder.gates_mut().and(admin, token))
        else {
            return;
        };
        let Some(audit_gate): Option<NodeIndex> =
            expect_ok(builder.gates_mut().implies(admin, token))
        else {
            return;
        };
        builder.push_rule(allow_gate, CodegenOutcome::Allow);
        builder.push_rule(audit_gate, CodegenOutcome::Audit);
        let Some(policy): Option<OwnedPolicy<CodegenLeaf, CodegenOutcome>> =
            expect_ok(builder.build())
        else {
            return;
        };

        let Some(generated): Option<String> = expect_ok(emit_policy_fn(
            &policy,
            "evaluate_access",
            "ctx",
            "&AuthContext",
            "Decision",
        )) else {
            return;
        };
        let expected_fn: &str = "pub fn evaluate_access(ctx: &AuthContext) -> Decision {\n    if ctx.is_admin && ctx.has_token {\n        return Decision::Allow;\n    }\n    if !(ctx.is_admin) || ctx.has_token {\n        return Decision::Audit;\n    }\n    Decision::Deny\n}";
        assert_eq!(generated, expected_fn);
        assert!(!generated.contains("else"));
    }

    /// Builds a `len`-node diamond DAG `OwnedGate<CodegenLeaf>` for codegen sharing tests.
    fn build_codegen_diamond_gate(len: usize, alternating: bool) -> Option<OwnedGate<CodegenLeaf>> {
        let mut builder: GateBuilder<CodegenLeaf> = GateBuilder::new();
        let mut current: NodeIndex = expect_ok(builder.leaf(CodegenLeaf::IsAdmin))?;
        for step in 1_usize..len {
            let next_node: NodeIndex = if alternating && (step & 1) == 0 {
                expect_ok(builder.or(current, current))?
            } else {
                expect_ok(builder.and(current, current))?
            };
            current = next_node;
        }
        expect_ok(builder.build(current))
    }

    #[test]
    fn codegen_diamond_dag_40_and_63_emit_linear_shared_bindings() {
        let Some(gate_40): Option<OwnedGate<CodegenLeaf>> = build_codegen_diamond_gate(40, false)
        else {
            return;
        };
        let Some(gate_63): Option<OwnedGate<CodegenLeaf>> = build_codegen_diamond_gate(63, true)
        else {
            return;
        };
        let Some(expr_40): Option<String> = expect_ok(emit_gate_expr(&gate_40, "ctx")) else {
            return;
        };
        assert!(expr_40.starts_with("{ let gate_node_1: bool = ctx.is_admin && ctx.is_admin; "));
        assert!(expr_40.contains("let gate_node_38: bool = gate_node_37 && gate_node_37; "));
        assert!(expr_40.ends_with("gate_node_38 && gate_node_38 }"));
        assert!(!expr_40.contains("gate_node_39"));
        assert!(!expr_40.contains("gate_node_0"));

        let Some(expr_63): Option<String> = expect_ok(emit_gate_expr(&gate_63, "ctx")) else {
            return;
        };
        assert!(expr_63.contains("let gate_node_1: bool = ctx.is_admin && ctx.is_admin; "));
        assert!(expr_63.contains("let gate_node_2: bool = gate_node_1 || gate_node_1; "));
        assert!(expr_63.contains("let gate_node_61: bool = gate_node_60 && gate_node_60; "));
        assert!(expr_63.ends_with("gate_node_61 || gate_node_61 }"));
        assert!(expr_63.len() < 4096);

        let rules_63: Vec<PolicyRule<CodegenOutcome>> =
            [PolicyRule::new(NodeIndex::new(62), CodegenOutcome::Allow)].to_vec();
        let Some(policy_63): Option<OwnedPolicy<CodegenLeaf, CodegenOutcome>> =
            expect_ok(OwnedPolicy::from_parts(
                gate_63.nodes().to_vec(),
                rules_63,
                CodegenOutcome::Deny,
                ValidationLimits::DEFAULT,
            ))
        else {
            return;
        };
        let Some(fn_63): Option<String> = expect_ok(emit_policy_fn(
            &policy_63,
            "evaluate_diamond",
            "ctx",
            "&AuthContext",
            "Decision",
        )) else {
            return;
        };
        assert!(fn_63.contains("    let gate_node_61: bool = gate_node_60 && gate_node_60;\n"));
        assert!(fn_63.contains("    if gate_node_61 || gate_node_61 {\n"));
        assert!(fn_63.len() < 4096);
    }

    /// Operator-containing and atomic leaf variants verifying `leaf_needs_parens` rules.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ExprCodegenLeaf {
        /// Comparison leaf without outer parens (`ctx.count < 5`).
        CountLtFive,
        /// Simple field leaf (`ctx.active`).
        Active,
        /// Already parenthesized comparison leaf (`(ctx.limit > 0)`).
        AlreadyParen,
    }

    impl GateCodegenLeaf for ExprCodegenLeaf {
        fn emit_expr(&self, input_ident: &str, output: &mut String) -> fmt::Result {
            match *self {
                ExprCodegenLeaf::CountLtFive => {
                    output.push_str(input_ident);
                    output.push_str(".count < 5");
                }
                ExprCodegenLeaf::Active => {
                    output.push_str(input_ident);
                    output.push_str(".active");
                }
                ExprCodegenLeaf::AlreadyParen => {
                    output.push('(');
                    output.push_str(input_ident);
                    output.push_str(".limit > 0)");
                }
            }
            Ok(())
        }
    }

    #[test]
    fn codegen_operator_leaf_parenthesizes_xor_and_xnor_operands() {
        let xor_nodes: [GateNode<ExprCodegenLeaf>; 3] = [
            GateNode::Leaf(ExprCodegenLeaf::CountLtFive),
            GateNode::Leaf(ExprCodegenLeaf::Active),
            GateNode::Xor(NodeIndex::new(0), NodeIndex::new(1)),
        ];
        let Some(xor_gate): Option<OwnedGate<ExprCodegenLeaf>> =
            expect_ok(OwnedGate::from_nodes(xor_nodes.to_vec()))
        else {
            return;
        };
        assert_eq!(
            emit_gate_expr(&xor_gate, "ctx"),
            Ok(String::from("((ctx.count < 5) ^ ctx.active)"))
        );

        let xnor_nodes: [GateNode<ExprCodegenLeaf>; 3] = [
            GateNode::Leaf(ExprCodegenLeaf::Active),
            GateNode::Leaf(ExprCodegenLeaf::CountLtFive),
            GateNode::Xnor(NodeIndex::new(0), NodeIndex::new(1)),
        ];
        let Some(xnor_gate): Option<OwnedGate<ExprCodegenLeaf>> =
            expect_ok(OwnedGate::from_nodes(xnor_nodes.to_vec()))
        else {
            return;
        };
        assert_eq!(
            emit_gate_expr(&xnor_gate, "ctx"),
            Ok(String::from("(ctx.active == (ctx.count < 5))"))
        );

        let already_paren_nodes: [GateNode<ExprCodegenLeaf>; 3] = [
            GateNode::Leaf(ExprCodegenLeaf::CountLtFive),
            GateNode::Leaf(ExprCodegenLeaf::AlreadyParen),
            GateNode::Xor(NodeIndex::new(0), NodeIndex::new(1)),
        ];
        let Some(already_paren_gate): Option<OwnedGate<ExprCodegenLeaf>> =
            expect_ok(OwnedGate::from_nodes(already_paren_nodes.to_vec()))
        else {
            return;
        };
        assert_eq!(
            emit_gate_expr(&already_paren_gate, "ctx"),
            Ok(String::from("((ctx.count < 5) ^ (ctx.limit > 0))"))
        );
    }

    #[test]
    fn codegen_empty_policy_prefixes_unused_input_ident_once() {
        let Some(empty_policy): Option<OwnedPolicy<CodegenLeaf, CodegenOutcome>> =
            expect_ok(PolicyBuilder::new(CodegenOutcome::Deny).build())
        else {
            return;
        };
        let expected_empty: &str =
            "pub fn evaluate_empty(_ctx: &AuthContext) -> Decision {\n    Decision::Deny\n}";
        assert_eq!(
            emit_policy_fn(
                &empty_policy,
                "evaluate_empty",
                "ctx",
                "&AuthContext",
                "Decision",
            ),
            Ok(String::from(expected_empty))
        );
        assert_eq!(
            emit_policy_fn(
                &empty_policy,
                "evaluate_empty",
                "_ctx",
                "&AuthContext",
                "Decision",
            ),
            Ok(String::from(expected_empty))
        );
    }
}
