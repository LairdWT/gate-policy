//! Integration tests for `gate-policy` arenas, iterative evaluation, policies, and traces.

use core::cell::Cell;

#[cfg(feature = "alloc")]
use gate_policy::arena::OwnedGate;
#[cfg(feature = "alloc")]
use gate_policy::policy::OwnedPolicy;
use gate_policy::{
    ConstGate, ConstPolicy, EvalFrame, Gate, GateError, GateNode, GateRef, NodeIndex, Policy,
    PolicyRef, PolicyRule, SelectionSource, SliceTraceSink, TraceEvent, TraceEventKind,
    ValidationLimits,
};
#[cfg(feature = "alloc")]
use gate_policy::{GateBuilder, HARD_STACK_CAP, PolicyBuilder, VecTraceSink};
use serde as _;
use serde_json as _;

/// Two-input symbolic leaf used across truth-table, short-circuit, and policy tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TwoLeaf {
    Left,
    Right,
}

/// All seven binary operators supported by `GateNode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinaryOpKind {
    And,
    Or,
    Xor,
    Nand,
    Nor,
    Implies,
    Xnor,
}

/// Fallible leaf error used to verify error propagation and short-circuiting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LeafEvalError {
    LeftFailed,
    RightFailed,
}

/// Counts leaf evaluations during short-circuit witness tests.
#[derive(Debug)]
struct WitnessCounters {
    left_calls: Cell<usize>,
    right_calls: Cell<usize>,
}

impl WitnessCounters {
    /// Creates zeroed invocation counters.
    fn new() -> Self {
        Self { left_calls: Cell::new(0), right_calls: Cell::new(0) }
    }

    /// Increments the counter for `leaf` and returns the corresponding test boolean.
    fn record(&self, leaf: TwoLeaf, left_value: bool, right_value: bool) -> bool {
        match leaf {
            TwoLeaf::Left => {
                self.left_calls.set(self.left_calls.get().saturating_add(1));
                left_value
            }
            TwoLeaf::Right => {
                self.right_calls
                    .set(self.right_calls.get().saturating_add(1));
                right_value
            }
        }
    }
}

/// Evaluates `TwoLeaf` against a `(left_value, right_value)` pair.
fn eval_two_leaf(leaf: TwoLeaf, left_value: bool, right_value: bool) -> bool {
    match leaf {
        TwoLeaf::Left => left_value,
        TwoLeaf::Right => right_value,
    }
}

/// Builds a binary `GateNode` combining `left` and `right` for `operator`.
fn build_binary_node(
    left: NodeIndex,
    right: NodeIndex,
    operator: BinaryOpKind,
) -> GateNode<TwoLeaf> {
    match operator {
        BinaryOpKind::And => GateNode::And(left, right),
        BinaryOpKind::Or => GateNode::Or(left, right),
        BinaryOpKind::Xor => GateNode::Xor(left, right),
        BinaryOpKind::Nand => GateNode::Nand(left, right),
        BinaryOpKind::Nor => GateNode::Nor(left, right),
        BinaryOpKind::Implies => GateNode::Implies(left, right),
        BinaryOpKind::Xnor => GateNode::Xnor(left, right),
    }
}

/// Computes the reference truth-table result for `operator`.
fn expected_binary_value(operator: BinaryOpKind, left_value: bool, right_value: bool) -> bool {
    match operator {
        BinaryOpKind::And => left_value && right_value,
        BinaryOpKind::Or => left_value || right_value,
        BinaryOpKind::Xor => left_value ^ right_value,
        BinaryOpKind::Nand => !(left_value && right_value),
        BinaryOpKind::Nor => !(left_value || right_value),
        BinaryOpKind::Implies => !left_value || right_value,
        BinaryOpKind::Xnor => left_value == right_value,
    }
}

/// All seven binary operators in canonical order.
const ALL_BINARY_OPERATORS: [BinaryOpKind; 7] = [
    BinaryOpKind::And,
    BinaryOpKind::Or,
    BinaryOpKind::Xor,
    BinaryOpKind::Nand,
    BinaryOpKind::Nor,
    BinaryOpKind::Implies,
    BinaryOpKind::Xnor,
];

/// Full 2-input boolean truth table pairs.
const TWO_INPUT_ROWS: [(bool, bool); 4] =
    [(false, false), (false, true), (true, false), (true, true)];

#[test]
fn truth_table_all_eleven_operators_via_arena() -> Result<(), GateError> {
    let true_gate: ConstGate<TwoLeaf, 1> = Gate::from_nodes([GateNode::True])?;
    let false_gate: ConstGate<TwoLeaf, 1> = Gate::from_nodes([GateNode::False])?;
    let leaf_gate: ConstGate<TwoLeaf, 1> = Gate::from_nodes([GateNode::Leaf(TwoLeaf::Left)])?;
    let not_gate: ConstGate<TwoLeaf, 2> = Gate::from_nodes([
        GateNode::Leaf(TwoLeaf::Left),
        GateNode::Not(NodeIndex::new(0)),
    ])?;
    assert!(true_gate.evaluate(|_leaf: &TwoLeaf| false)?);
    assert!(!false_gate.evaluate(|_leaf: &TwoLeaf| true)?);
    for input_value in [false, true] {
        assert_eq!(
            leaf_gate.evaluate(|_leaf: &TwoLeaf| input_value)?,
            input_value
        );
        assert_eq!(
            not_gate.evaluate(|_leaf: &TwoLeaf| input_value)?,
            !input_value
        );
    }
    for operator in ALL_BINARY_OPERATORS {
        let root_node: GateNode<TwoLeaf> =
            build_binary_node(NodeIndex::new(0), NodeIndex::new(1), operator);
        let binary_gate: ConstGate<TwoLeaf, 3> = Gate::from_nodes([
            GateNode::Leaf(TwoLeaf::Left),
            GateNode::Leaf(TwoLeaf::Right),
            root_node,
        ])?;
        for (left_value, right_value) in TWO_INPUT_ROWS {
            let actual: bool = binary_gate
                .evaluate(|leaf: &TwoLeaf| eval_two_leaf(*leaf, left_value, right_value))?;
            let expected: bool = expected_binary_value(operator, left_value, right_value);
            assert_eq!(actual, expected);
        }
    }
    Ok(())
}

#[test]
fn short_circuit_witnesses_via_arena() -> Result<(), GateError> {
    let cases: [(BinaryOpKind, bool, bool, bool, usize, usize); 14] = [
        (BinaryOpKind::And, false, true, false, 1, 0),
        (BinaryOpKind::And, true, false, false, 1, 1),
        (BinaryOpKind::Or, true, false, true, 1, 0),
        (BinaryOpKind::Or, false, true, true, 1, 1),
        (BinaryOpKind::Nand, false, true, true, 1, 0),
        (BinaryOpKind::Nand, true, true, false, 1, 1),
        (BinaryOpKind::Nor, true, false, false, 1, 0),
        (BinaryOpKind::Nor, false, false, true, 1, 1),
        (BinaryOpKind::Implies, false, false, true, 1, 0),
        (BinaryOpKind::Implies, true, false, false, 1, 1),
        (BinaryOpKind::Xor, false, true, true, 1, 1),
        (BinaryOpKind::Xor, true, false, true, 1, 1),
        (BinaryOpKind::Xnor, false, false, true, 1, 1),
        (BinaryOpKind::Xnor, true, false, false, 1, 1),
    ];
    for (operator, left_val, right_val, expected_out, expected_left, expected_right) in cases {
        let root_node: GateNode<TwoLeaf> =
            build_binary_node(NodeIndex::new(0), NodeIndex::new(1), operator);
        let gate: ConstGate<TwoLeaf, 3> = Gate::from_nodes([
            GateNode::Leaf(TwoLeaf::Left),
            GateNode::Leaf(TwoLeaf::Right),
            root_node,
        ])?;
        let counters: WitnessCounters = WitnessCounters::new();
        let outcome: bool =
            gate.evaluate(|leaf: &TwoLeaf| counters.record(*leaf, left_val, right_val))?;
        assert_eq!(outcome, expected_out);
        assert_eq!(counters.left_calls.get(), expected_left);
        assert_eq!(counters.right_calls.get(), expected_right);
    }
    Ok(())
}

#[test]
fn validation_errors_empty_node_limit_and_depth_limit() {
    let empty_array: Result<ConstGate<TwoLeaf, 0>, GateError> = Gate::from_nodes([]);
    assert_eq!(empty_array, Err(GateError::EmptyArena));

    let empty_slice: &[GateNode<TwoLeaf>] = &[];
    let empty_ref: Result<GateRef<'_, TwoLeaf>, GateError> =
        Gate::from_parts(empty_slice, NodeIndex::new(0), ValidationLimits::DEFAULT);
    assert_eq!(empty_ref, Err(GateError::EmptyArena));

    let over_node_limit: Result<ConstGate<TwoLeaf, 3>, GateError> = Gate::from_parts(
        [GateNode::True, GateNode::False, GateNode::True],
        NodeIndex::new(2),
        ValidationLimits::new(64, 2),
    );
    assert_eq!(
        over_node_limit,
        Err(GateError::NodeLimitExceeded { count: 3, max_nodes: 2 })
    );

    let chain_nodes: [GateNode<TwoLeaf>; 3] = [
        GateNode::Leaf(TwoLeaf::Left),
        GateNode::Not(NodeIndex::new(0)),
        GateNode::Not(NodeIndex::new(1)),
    ];
    let over_depth_limit: Result<ConstGate<TwoLeaf, 3>, GateError> =
        Gate::from_parts(chain_nodes, NodeIndex::new(2), ValidationLimits::new(2, 64));
    assert_eq!(
        over_depth_limit,
        Err(GateError::DepthLimitExceeded { depth: 3, max_depth: 2 })
    );

    let zero_depth_limit: Result<ConstGate<TwoLeaf, 1>, GateError> = Gate::from_parts(
        [GateNode::True],
        NodeIndex::new(0),
        ValidationLimits::new(0, 64),
    );
    assert_eq!(
        zero_depth_limit,
        Err(GateError::DepthLimitExceeded { depth: 1, max_depth: 0 })
    );
}

#[test]
fn validation_errors_invalid_child_and_root_indices() {
    let self_index_gate: Result<ConstGate<TwoLeaf, 1>, GateError> =
        Gate::from_nodes([GateNode::Not(NodeIndex::new(0))]);
    assert_eq!(
        self_index_gate,
        Err(GateError::InvalidChildIndex { node_index: 0, child_index: 0 })
    );

    let forward_unary_gate: Result<ConstGate<TwoLeaf, 2>, GateError> =
        Gate::from_nodes([GateNode::Not(NodeIndex::new(1)), GateNode::True]);
    assert_eq!(
        forward_unary_gate,
        Err(GateError::InvalidChildIndex { node_index: 0, child_index: 1 })
    );

    let forward_binary_gate: Result<ConstGate<TwoLeaf, 3>, GateError> = Gate::from_nodes([
        GateNode::True,
        GateNode::And(NodeIndex::new(0), NodeIndex::new(2)),
        GateNode::False,
    ]);
    assert_eq!(
        forward_binary_gate,
        Err(GateError::InvalidChildIndex { node_index: 1, child_index: 2 })
    );

    let invalid_root_gate: Result<ConstGate<TwoLeaf, 2>, GateError> = Gate::from_parts(
        [GateNode::True, GateNode::False],
        NodeIndex::new(2),
        ValidationLimits::DEFAULT,
    );
    assert_eq!(
        invalid_root_gate,
        Err(GateError::InvalidRootIndex { root_index: 2, node_count: 2 })
    );
}

#[test]
fn try_evaluate_propagates_leaf_errors() -> Result<(), GateError> {
    let and_gate: ConstGate<TwoLeaf, 3> = Gate::from_nodes([
        GateNode::Leaf(TwoLeaf::Left),
        GateNode::Leaf(TwoLeaf::Right),
        GateNode::And(NodeIndex::new(0), NodeIndex::new(1)),
    ])?;
    let right_calls: Cell<usize> = Cell::new(0);
    let left_err: Result<Result<bool, GateError>, LeafEvalError> =
        and_gate.try_evaluate(|leaf: &TwoLeaf| match leaf {
            TwoLeaf::Left => Err(LeafEvalError::LeftFailed),
            TwoLeaf::Right => {
                right_calls.set(right_calls.get().saturating_add(1));
                Ok(true)
            }
        });
    assert_eq!(left_err, Err(LeafEvalError::LeftFailed));
    assert_eq!(right_calls.get(), 0);

    let right_err: Result<Result<bool, GateError>, LeafEvalError> =
        and_gate.try_evaluate(|leaf: &TwoLeaf| match leaf {
            TwoLeaf::Left => Ok(true),
            TwoLeaf::Right => Err(LeafEvalError::RightFailed),
        });
    assert_eq!(right_err, Err(LeafEvalError::RightFailed));

    for (operator, left_value) in [(BinaryOpKind::Xor, true), (BinaryOpKind::Xnor, false)] {
        let non_short_gate: ConstGate<TwoLeaf, 3> = Gate::from_nodes([
            GateNode::Leaf(TwoLeaf::Left),
            GateNode::Leaf(TwoLeaf::Right),
            build_binary_node(NodeIndex::new(0), NodeIndex::new(1), operator),
        ])?;
        let xor_err: Result<Result<bool, GateError>, LeafEvalError> =
            non_short_gate.try_evaluate(|leaf: &TwoLeaf| match leaf {
                TwoLeaf::Left => Ok(left_value),
                TwoLeaf::Right => Err(LeafEvalError::RightFailed),
            });
        assert_eq!(xor_err, Err(LeafEvalError::RightFailed));
    }
    Ok(())
}

#[test]
fn try_evaluate_skips_short_circuited_failing_leaves() -> Result<(), GateError> {
    let cases: [(BinaryOpKind, bool, bool); 5] = [
        (BinaryOpKind::And, false, false),
        (BinaryOpKind::Or, true, true),
        (BinaryOpKind::Nand, false, true),
        (BinaryOpKind::Nor, true, false),
        (BinaryOpKind::Implies, false, true),
    ];
    for (operator, left_value, expected_outcome) in cases {
        let gate: ConstGate<TwoLeaf, 3> = Gate::from_nodes([
            GateNode::Leaf(TwoLeaf::Left),
            GateNode::Leaf(TwoLeaf::Right),
            build_binary_node(NodeIndex::new(0), NodeIndex::new(1), operator),
        ])?;
        let right_calls: Cell<usize> = Cell::new(0);
        let outcome: Result<Result<bool, GateError>, LeafEvalError> =
            gate.try_evaluate(|leaf: &TwoLeaf| match leaf {
                TwoLeaf::Left => Ok(left_value),
                TwoLeaf::Right => {
                    right_calls.set(right_calls.get().saturating_add(1));
                    Err(LeafEvalError::RightFailed)
                }
            });
        assert_eq!(outcome, Ok(Ok(expected_outcome)));
        assert_eq!(right_calls.get(), 0);
    }
    Ok(())
}

#[test]
fn slice_trace_sink_records_and_counts_overflow() -> Result<(), GateError> {
    let gate: ConstGate<TwoLeaf, 3> = Gate::from_nodes([
        GateNode::Leaf(TwoLeaf::Left),
        GateNode::Leaf(TwoLeaf::Right),
        GateNode::And(NodeIndex::new(0), NodeIndex::new(1)),
    ])?;
    let empty_event: TraceEvent = TraceEvent {
        node_index: NodeIndex::new(0),
        outcome: false,
        kind: TraceEventKind::Evaluated,
    };

    let mut full_buffer: [TraceEvent; 4] = [empty_event; 4];
    let mut full_sink: SliceTraceSink<'_> = SliceTraceSink::new(&mut full_buffer);
    let outcome: bool = gate.evaluate_trace(
        |leaf: &TwoLeaf| eval_two_leaf(*leaf, false, true),
        &mut full_sink,
    )?;
    assert!(!outcome);
    assert_eq!(full_sink.dropped(), 0);
    let expected_events: [TraceEvent; 2] = [
        TraceEvent {
            node_index: NodeIndex::new(0),
            outcome: false,
            kind: TraceEventKind::Evaluated,
        },
        TraceEvent {
            node_index: NodeIndex::new(2),
            outcome: false,
            kind: TraceEventKind::ShortCircuited,
        },
    ];
    assert_eq!(full_sink.events(), &expected_events);

    let mut small_buffer: [TraceEvent; 1] = [empty_event; 1];
    let mut small_sink: SliceTraceSink<'_> = SliceTraceSink::new(&mut small_buffer);
    let small_outcome: bool = gate.evaluate_trace(
        |leaf: &TwoLeaf| eval_two_leaf(*leaf, false, true),
        &mut small_sink,
    )?;
    assert!(!small_outcome);
    assert_eq!(small_sink.dropped(), 1);
    assert_eq!(small_sink.events().len(), 1);
    assert_eq!(small_sink.events().first(), expected_events.first());

    let mut zero_sink: SliceTraceSink<'_> = SliceTraceSink::new(&mut []);
    let zero_outcome: bool = gate.evaluate_trace(
        |leaf: &TwoLeaf| eval_two_leaf(*leaf, false, true),
        &mut zero_sink,
    )?;
    assert!(!zero_outcome);
    assert_eq!(zero_sink.dropped(), 2);
    assert!(zero_sink.events().is_empty());
    Ok(())
}

#[test]
fn slice_trace_sink_with_policy_select_first_trace() -> Result<(), GateError> {
    let nodes: [GateNode<TwoLeaf>; 3] = [
        GateNode::Leaf(TwoLeaf::Left),
        GateNode::Leaf(TwoLeaf::Right),
        GateNode::And(NodeIndex::new(0), NodeIndex::new(1)),
    ];
    let rules: [PolicyRule<u8>; 1] = [PolicyRule::new(NodeIndex::new(2), 7)];
    let policy: PolicyRef<'_, TwoLeaf, u8> = Policy::from_parts(
        nodes.as_slice(),
        rules.as_slice(),
        99,
        ValidationLimits::DEFAULT,
    )?;
    let empty_event: TraceEvent = TraceEvent {
        node_index: NodeIndex::new(0),
        outcome: false,
        kind: TraceEventKind::Evaluated,
    };
    let mut policy_buffer: [TraceEvent; 4] = [empty_event; 4];
    let mut policy_sink: SliceTraceSink<'_> = SliceTraceSink::new(&mut policy_buffer);
    let selected: (&u8, SelectionSource) = policy.select_first_trace(
        |leaf: &TwoLeaf| eval_two_leaf(*leaf, false, true),
        &mut policy_sink,
    )?;
    let expected_events: [TraceEvent; 2] = [
        TraceEvent {
            node_index: NodeIndex::new(0),
            outcome: false,
            kind: TraceEventKind::Evaluated,
        },
        TraceEvent {
            node_index: NodeIndex::new(2),
            outcome: false,
            kind: TraceEventKind::ShortCircuited,
        },
    ];
    assert_eq!(selected, (&99, SelectionSource::Fallback));
    assert_eq!(policy_sink.events(), &expected_events);
    assert_eq!(policy_sink.dropped(), 0);
    Ok(())
}

/// Builds a `LEN`-node diamond DAG where each internal node references `prev` twice.
fn build_diamond_nodes<const LEN: usize>(alternating: bool) -> [GateNode<TwoLeaf>; LEN] {
    core::array::from_fn(|node_index: usize| {
        if node_index == 0 {
            return GateNode::Leaf(TwoLeaf::Left);
        }
        let prev_usize: usize = node_index.saturating_sub(1);
        let prev_u32: u32 = u32::try_from(prev_usize).unwrap_or(0);
        let child: NodeIndex = NodeIndex::new(prev_u32);
        if alternating && (node_index & 1) == 0 {
            GateNode::Or(child, child)
        } else {
            GateNode::And(child, child)
        }
    })
}

/// Verifies `Copy` trait bounds for core `Gate` and `Policy` types.
fn assert_copy_value<Item: Copy>(_item: Item) {}

#[test]
fn diamond_dag_40_and_63_validation_in_arena_and_policy() -> Result<(), GateError> {
    let nodes_40_and: [GateNode<TwoLeaf>; 40] = build_diamond_nodes::<40>(false);
    let nodes_40_alt: [GateNode<TwoLeaf>; 40] = build_diamond_nodes::<40>(true);
    let nodes_63_and: [GateNode<TwoLeaf>; 63] = build_diamond_nodes::<63>(false);
    let nodes_63_alt: [GateNode<TwoLeaf>; 63] = build_diamond_nodes::<63>(true);

    let gate_40_and: ConstGate<TwoLeaf, 40> = Gate::from_nodes(nodes_40_and)?;
    let gate_40_alt: ConstGate<TwoLeaf, 40> = Gate::from_nodes(nodes_40_alt)?;
    let gate_63_and: ConstGate<TwoLeaf, 63> = Gate::from_nodes(nodes_63_and)?;
    let gate_63_alt: ConstGate<TwoLeaf, 63> = Gate::from_nodes(nodes_63_alt)?;

    assert_eq!(gate_40_and.depth(), 40);
    assert_eq!(gate_40_alt.depth(), 40);
    assert_eq!(gate_63_and.depth(), 63);
    assert_eq!(gate_63_alt.depth(), 63);
    assert!(!gate_40_and.evaluate(|_leaf: &TwoLeaf| false)?);
    assert!(!gate_63_and.evaluate(|_leaf: &TwoLeaf| false)?);

    let rules_63: [PolicyRule<u8>; 1] = [PolicyRule::new(NodeIndex::new(62), 1_u8)];
    let policy_63: PolicyRef<'_, TwoLeaf, u8> = Policy::from_parts(
        nodes_63_alt.as_slice(),
        rules_63.as_slice(),
        0_u8,
        ValidationLimits::DEFAULT,
    )?;
    assert_eq!(policy_63.max_depth(), 63);
    Ok(())
}

#[test]
fn empty_rules_policy_validates_topology_and_node_limit() -> Result<(), GateError> {
    let empty_rules: [PolicyRule<u8>; 0] = [];
    let self_cycle: [GateNode<TwoLeaf>; 1] = [GateNode::Not(NodeIndex::new(0))];
    assert_eq!(
        Policy::from_parts(
            self_cycle.as_slice(),
            empty_rules.as_slice(),
            9_u8,
            ValidationLimits::DEFAULT,
        ),
        Err(GateError::InvalidChildIndex { node_index: 0, child_index: 0 })
    );

    let forward_ref: [GateNode<TwoLeaf>; 2] = [GateNode::Not(NodeIndex::new(1)), GateNode::True];
    assert_eq!(
        Policy::from_parts(
            forward_ref.as_slice(),
            empty_rules.as_slice(),
            9_u8,
            ValidationLimits::DEFAULT,
        ),
        Err(GateError::InvalidChildIndex { node_index: 0, child_index: 1 })
    );

    let two_nodes: [GateNode<TwoLeaf>; 2] = [GateNode::True, GateNode::False];
    assert_eq!(
        Policy::from_parts(
            two_nodes.as_slice(),
            empty_rules.as_slice(),
            9_u8,
            ValidationLimits::new(64, 1),
        ),
        Err(GateError::NodeLimitExceeded { count: 2, max_nodes: 1 })
    );

    let single_node: [GateNode<TwoLeaf>; 1] = [GateNode::True];
    let valid_empty: PolicyRef<'_, TwoLeaf, u8> = Policy::from_parts(
        single_node.as_slice(),
        empty_rules.as_slice(),
        9_u8,
        ValidationLimits::DEFAULT,
    )?;
    assert_eq!(valid_empty.max_depth(), 0);
    assert_eq!(valid_empty.select_first(|_leaf: &TwoLeaf| true), Ok(&9_u8));
    Ok(())
}

#[test]
fn policy_from_parts_enforces_max_rules_limit() -> Result<(), GateError> {
    let nodes: [GateNode<TwoLeaf>; 2] = [
        GateNode::Leaf(TwoLeaf::Left),
        GateNode::Leaf(TwoLeaf::Right),
    ];
    let three_rules: [PolicyRule<u8>; 3] = [
        PolicyRule::new(NodeIndex::new(0), 1_u8),
        PolicyRule::new(NodeIndex::new(1), 2_u8),
        PolicyRule::new(NodeIndex::new(0), 3_u8),
    ];
    let limits_two: ValidationLimits = ValidationLimits::DEFAULT.with_max_rules(2);
    assert_eq!(
        Policy::from_parts(nodes.as_slice(), three_rules.as_slice(), 99_u8, limits_two),
        Err(GateError::RuleLimitExceeded { count: 3, max_rules: 2 })
    );

    let limits_zero: ValidationLimits = ValidationLimits::DEFAULT.with_max_rules(0);
    let one_rule: [PolicyRule<u8>; 1] = [PolicyRule::new(NodeIndex::new(0), 1_u8)];
    assert_eq!(
        Policy::from_parts(nodes.as_slice(), one_rule.as_slice(), 99_u8, limits_zero),
        Err(GateError::RuleLimitExceeded { count: 1, max_rules: 0 })
    );

    let two_rules: [PolicyRule<u8>; 2] = [
        PolicyRule::new(NodeIndex::new(0), 1_u8),
        PolicyRule::new(NodeIndex::new(1), 2_u8),
    ];
    let valid_policy: PolicyRef<'_, TwoLeaf, u8> =
        Policy::from_parts(nodes.as_slice(), two_rules.as_slice(), 99_u8, limits_two)?;
    assert_eq!(valid_policy.rules().len(), 2);
    Ok(())
}

#[test]
fn policy_copy_as_ref_and_scratch_selection() -> Result<(), GateError> {
    let nodes: [GateNode<TwoLeaf>; 3] = [
        GateNode::Leaf(TwoLeaf::Left),
        GateNode::Not(NodeIndex::new(0)),
        GateNode::Not(NodeIndex::new(1)),
    ];
    let rules: [PolicyRule<u8>; 1] = [PolicyRule::new(NodeIndex::new(2), 42_u8)];
    let const_policy: ConstPolicy<TwoLeaf, u8, 3, 1> =
        Policy::from_parts(nodes, rules, 99_u8, ValidationLimits::DEFAULT)?;
    assert_copy_value(const_policy);

    let borrowed: PolicyRef<'_, TwoLeaf, u8> = const_policy.as_ref_policy();
    assert_copy_value(borrowed);
    assert_eq!(borrowed.nodes(), const_policy.nodes());
    assert_eq!(borrowed.rules(), const_policy.rules());
    assert_eq!(borrowed.fallback(), const_policy.fallback());
    assert_eq!(borrowed.max_depth(), 3);

    let mut small_scratch: [EvalFrame; 2] = [EvalFrame::EMPTY; 2];
    assert_eq!(
        borrowed.select_first_with_scratch(&mut small_scratch, |_leaf: &TwoLeaf| true),
        Err(GateError::StackCapacityExceeded { required_depth: 3, capacity: 2 })
    );

    let mut exact_scratch: [EvalFrame; 3] = [EvalFrame::EMPTY; 3];
    assert_eq!(
        borrowed.select_first_with_scratch(&mut exact_scratch, |_leaf: &TwoLeaf| true),
        Ok(&42_u8)
    );
    assert_eq!(
        const_policy.select_first_with_scratch(&mut exact_scratch, |_leaf: &TwoLeaf| false),
        Ok(&99_u8)
    );
    Ok(())
}

#[test]
fn policy_try_select_first_propagates_and_short_circuits_errors() -> Result<(), GateError> {
    let nodes: [GateNode<TwoLeaf>; 4] = [
        GateNode::Leaf(TwoLeaf::Left),
        GateNode::Leaf(TwoLeaf::Right),
        GateNode::And(NodeIndex::new(0), NodeIndex::new(1)),
        GateNode::Not(NodeIndex::new(0)),
    ];
    let rules: [PolicyRule<u8>; 2] = [
        PolicyRule::new(NodeIndex::new(2), 10_u8),
        PolicyRule::new(NodeIndex::new(3), 20_u8),
    ];
    let policy: PolicyRef<'_, TwoLeaf, u8> = Policy::from_parts(
        nodes.as_slice(),
        rules.as_slice(),
        99_u8,
        ValidationLimits::DEFAULT,
    )?;

    let propagated: Result<Result<&u8, GateError>, LeafEvalError> =
        policy.try_select_first(|leaf: &TwoLeaf| match leaf {
            TwoLeaf::Left => Err(LeafEvalError::LeftFailed),
            TwoLeaf::Right => Ok(true),
        });
    assert_eq!(propagated, Err(LeafEvalError::LeftFailed));

    let skipped_right: Result<Result<&u8, GateError>, LeafEvalError> =
        policy.try_select_first(|leaf: &TwoLeaf| match leaf {
            TwoLeaf::Left => Ok(false),
            TwoLeaf::Right => Err(LeafEvalError::RightFailed),
        });
    assert_eq!(skipped_right, Ok(Ok(&20_u8)));

    let early_match: Result<Result<&u8, GateError>, LeafEvalError> =
        policy.try_select_first(|leaf: &TwoLeaf| match leaf {
            TwoLeaf::Left | TwoLeaf::Right => Ok(true),
        });
    assert_eq!(early_match, Ok(Ok(&10_u8)));
    Ok(())
}

#[cfg(feature = "alloc")]
mod alloc_tests {
    use super::{
        ALL_BINARY_OPERATORS, BinaryOpKind, Cell, EvalFrame, GateBuilder, GateError,
        HARD_STACK_CAP, NodeIndex, OwnedGate, OwnedPolicy, Policy, PolicyBuilder, PolicyRule,
        SelectionSource, TWO_INPUT_ROWS, TraceEvent, TraceEventKind, TwoLeaf, ValidationLimits,
        VecTraceSink, build_diamond_nodes, eval_two_leaf, expected_binary_value,
    };

    /// Typed outcome used by `PolicyBuilder` and `Policy` integration tests.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum PolicyOutcome {
        FirstMatch,
        SecondMatch,
        ThirdMatch,
        DefaultFallback,
    }

    /// Indexed symbolic predicate leaf used for balanced 256-leaf folding tests.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct IndexedLeaf(usize);

    /// Pushes one binary operator node onto `builder` using the matching builder method.
    fn push_binary_via_builder(
        builder: &mut GateBuilder<TwoLeaf>,
        left: NodeIndex,
        right: NodeIndex,
        operator: BinaryOpKind,
    ) -> Result<NodeIndex, GateError> {
        match operator {
            BinaryOpKind::And => builder.and(left, right),
            BinaryOpKind::Or => builder.or(left, right),
            BinaryOpKind::Xor => builder.xor(left, right),
            BinaryOpKind::Nand => builder.nand(left, right),
            BinaryOpKind::Nor => builder.nor(left, right),
            BinaryOpKind::Implies => builder.implies(left, right),
            BinaryOpKind::Xnor => builder.xnor(left, right),
        }
    }

    #[test]
    fn builder_all_eleven_operators_truth_tables() -> Result<(), GateError> {
        let mut const_builder: GateBuilder<TwoLeaf> = GateBuilder::new();
        let true_idx: NodeIndex = const_builder.constant_true()?;
        let false_idx: NodeIndex = const_builder.constant_false()?;
        let const_gate: OwnedGate<TwoLeaf> = const_builder.build(true_idx)?;
        assert!(const_gate.evaluate(|_leaf: &TwoLeaf| false)?);

        let mut false_builder: GateBuilder<TwoLeaf> = GateBuilder::new();
        let only_false: NodeIndex = false_builder.constant_false()?;
        let false_gate: OwnedGate<TwoLeaf> = false_builder.build(only_false)?;
        assert!(!false_gate.evaluate(|_leaf: &TwoLeaf| true)?);
        assert_ne!(true_idx, false_idx);

        let mut not_builder: GateBuilder<TwoLeaf> = GateBuilder::new();
        let leaf_idx: NodeIndex = not_builder.leaf(TwoLeaf::Left)?;
        let not_idx: NodeIndex = not_builder.not(leaf_idx)?;
        let not_gate: OwnedGate<TwoLeaf> = not_builder.build(not_idx)?;
        assert!(not_gate.evaluate(|_leaf: &TwoLeaf| false)?);
        assert!(!not_gate.evaluate(|_leaf: &TwoLeaf| true)?);

        for operator in ALL_BINARY_OPERATORS {
            let mut builder: GateBuilder<TwoLeaf> = GateBuilder::new();
            let left_idx: NodeIndex = builder.leaf(TwoLeaf::Left)?;
            let right_idx: NodeIndex = builder.leaf(TwoLeaf::Right)?;
            let root_idx: NodeIndex =
                push_binary_via_builder(&mut builder, left_idx, right_idx, operator)?;
            let gate: OwnedGate<TwoLeaf> = builder.build(root_idx)?;
            for (left_val, right_val) in TWO_INPUT_ROWS {
                let actual: bool =
                    gate.evaluate(|leaf: &TwoLeaf| eval_two_leaf(*leaf, left_val, right_val))?;
                let expected: bool = expected_binary_value(operator, left_val, right_val);
                assert_eq!(actual, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn builder_enforces_node_limit_and_child_bounds() -> Result<(), GateError> {
        let mut limited_builder: GateBuilder<TwoLeaf> =
            GateBuilder::with_limits(ValidationLimits::new(64, 2));
        let _first: NodeIndex = limited_builder.constant_true()?;
        let _second: NodeIndex = limited_builder.constant_false()?;
        let third_result: Result<NodeIndex, GateError> = limited_builder.constant_true();
        assert_eq!(
            third_result,
            Err(GateError::NodeLimitExceeded { count: 3, max_nodes: 2 })
        );

        let mut empty_builder: GateBuilder<TwoLeaf> = GateBuilder::new();
        let bad_child: Result<NodeIndex, GateError> = empty_builder.not(NodeIndex::new(0));
        assert_eq!(
            bad_child,
            Err(GateError::InvalidChildIndex { node_index: 0, child_index: 0 })
        );
        Ok(())
    }

    #[test]
    fn deep_gate_exceeds_fast_stack_cap_and_succeeds_with_scratch() -> Result<(), GateError> {
        let mut builder: GateBuilder<TwoLeaf> =
            GateBuilder::with_limits(ValidationLimits::new(128, 256));
        let mut current_root: NodeIndex = builder.leaf(TwoLeaf::Left)?;
        for _step in 0_usize..69_usize {
            current_root = builder.not(current_root)?;
        }
        let deep_gate: OwnedGate<TwoLeaf> = builder.build(current_root)?;
        assert_eq!(deep_gate.depth(), 70);

        let expected_err: GateError =
            GateError::StackCapacityExceeded { required_depth: 70, capacity: 64 };
        assert_eq!(
            deep_gate.evaluate(|_leaf: &TwoLeaf| true),
            Err(expected_err)
        );
        assert_eq!(
            deep_gate.try_evaluate(|_leaf: &TwoLeaf| -> Result<bool, u8> { Ok(true) }),
            Ok(Err(expected_err))
        );
        let mut trace_sink: VecTraceSink = VecTraceSink::new();
        assert_eq!(
            deep_gate.evaluate_trace(|_leaf: &TwoLeaf| true, &mut trace_sink),
            Err(expected_err)
        );
        assert!(trace_sink.events().is_empty());

        let mut small_scratch: [EvalFrame; HARD_STACK_CAP] = [EvalFrame::EMPTY; HARD_STACK_CAP];
        assert_eq!(
            deep_gate.evaluate_with_scratch(&mut small_scratch, |_leaf: &TwoLeaf| true),
            Err(expected_err)
        );

        let mut large_scratch: [EvalFrame; 70] = [EvalFrame::EMPTY; 70];
        assert!(!deep_gate.evaluate_with_scratch(&mut large_scratch, |_leaf: &TwoLeaf| true)?);
        assert!(deep_gate.evaluate_with_scratch(&mut large_scratch, |_leaf: &TwoLeaf| false)?);
        Ok(())
    }

    #[test]
    fn balanced_all_and_any_empty_and_256_leaves() -> Result<(), GateError> {
        let mut empty_all_builder: GateBuilder<IndexedLeaf> = GateBuilder::new();
        let empty_all_root: NodeIndex = empty_all_builder.all(&[])?;
        let empty_all_gate: OwnedGate<IndexedLeaf> = empty_all_builder.build(empty_all_root)?;
        assert_eq!(empty_all_gate.depth(), 1);
        assert!(empty_all_gate.evaluate(|_leaf: &IndexedLeaf| false)?);

        let mut empty_any_builder: GateBuilder<IndexedLeaf> = GateBuilder::new();
        let empty_any_root: NodeIndex = empty_any_builder.any(&[])?;
        let empty_any_gate: OwnedGate<IndexedLeaf> = empty_any_builder.build(empty_any_root)?;
        assert_eq!(empty_any_gate.depth(), 1);
        assert!(!empty_any_gate.evaluate(|_leaf: &IndexedLeaf| true)?);

        let mut all_builder: GateBuilder<IndexedLeaf> = GateBuilder::new();
        let mut any_builder: GateBuilder<IndexedLeaf> = GateBuilder::new();
        let mut all_leaves: Vec<NodeIndex> = Vec::with_capacity(256);
        let mut any_leaves: Vec<NodeIndex> = Vec::with_capacity(256);
        for leaf_index in 0_usize..256_usize {
            all_leaves.push(all_builder.leaf(IndexedLeaf(leaf_index))?);
            any_leaves.push(any_builder.leaf(IndexedLeaf(leaf_index))?);
        }
        let all_root: NodeIndex = all_builder.all(&all_leaves)?;
        let any_root: NodeIndex = any_builder.any(&any_leaves)?;
        let all_gate: OwnedGate<IndexedLeaf> = all_builder.build(all_root)?;
        let any_gate: OwnedGate<IndexedLeaf> = any_builder.build(any_root)?;
        assert!(all_gate.depth() <= 10);
        assert!(any_gate.depth() <= 10);

        verify_256_leaf_pattern(&all_gate, &any_gate, [true; 256])?;
        verify_256_leaf_pattern(&all_gate, &any_gate, [false; 256])?;
        let single_false: [bool; 256] = core::array::from_fn(|index: usize| index != 255);
        verify_256_leaf_pattern(&all_gate, &any_gate, single_false)?;
        let single_true: [bool; 256] = core::array::from_fn(|index: usize| index == 173);
        verify_256_leaf_pattern(&all_gate, &any_gate, single_true)?;
        let alternating: [bool; 256] = core::array::from_fn(|index: usize| (index & 1) == 0);
        verify_256_leaf_pattern(&all_gate, &any_gate, alternating)?;
        Ok(())
    }

    /// Checks balanced `all` and `any` gates against linear boolean scans over `values`.
    fn verify_256_leaf_pattern(
        all_gate: &OwnedGate<IndexedLeaf>,
        any_gate: &OwnedGate<IndexedLeaf>,
        values: [bool; 256],
    ) -> Result<(), GateError> {
        let expected_all: bool = values.iter().copied().all(|flag: bool| flag);
        let expected_any: bool = values.iter().copied().any(|flag: bool| flag);
        let actual_all: bool =
            all_gate.evaluate(|leaf: &IndexedLeaf| values.get(leaf.0).copied().unwrap_or(false))?;
        let actual_any: bool =
            any_gate.evaluate(|leaf: &IndexedLeaf| values.get(leaf.0).copied().unwrap_or(false))?;
        assert_eq!(actual_all, expected_all);
        assert_eq!(actual_any, expected_any);
        Ok(())
    }

    #[test]
    fn policy_builder_select_first_with_source_and_fallback() -> Result<(), GateError> {
        let mut builder: PolicyBuilder<TwoLeaf, PolicyOutcome> =
            PolicyBuilder::new(PolicyOutcome::DefaultFallback);
        let left_node: NodeIndex = builder.gates_mut().leaf(TwoLeaf::Left)?;
        let right_node: NodeIndex = builder.gates_mut().leaf(TwoLeaf::Right)?;
        let rule_zero_root: NodeIndex = builder.gates_mut().and(left_node, right_node)?;
        let rule_one_root: NodeIndex = builder.gates_mut().or(left_node, right_node)?;
        let rule_two_root: NodeIndex = builder.gates_mut().not(left_node)?;
        builder.push_rule(rule_zero_root, PolicyOutcome::FirstMatch);
        builder.push_rule(rule_one_root, PolicyOutcome::SecondMatch);
        builder.push_rule(rule_two_root, PolicyOutcome::ThirdMatch);
        let policy: OwnedPolicy<TwoLeaf, PolicyOutcome> = builder.build()?;

        assert_eq!(
            policy.select_first(|leaf: &TwoLeaf| eval_two_leaf(*leaf, true, true)),
            Ok(&PolicyOutcome::FirstMatch)
        );
        assert_eq!(
            policy.select_first_with_source(|leaf: &TwoLeaf| eval_two_leaf(*leaf, true, true)),
            Ok((&PolicyOutcome::FirstMatch, SelectionSource::Rule(0)))
        );
        assert_eq!(
            policy.select_first_with_source(|leaf: &TwoLeaf| eval_two_leaf(*leaf, true, false)),
            Ok((&PolicyOutcome::SecondMatch, SelectionSource::Rule(1)))
        );
        assert_eq!(
            policy.select_first_with_source(|leaf: &TwoLeaf| eval_two_leaf(*leaf, false, false)),
            Ok((&PolicyOutcome::ThirdMatch, SelectionSource::Rule(2)))
        );

        let mut fallback_builder: PolicyBuilder<TwoLeaf, PolicyOutcome> =
            PolicyBuilder::new(PolicyOutcome::DefaultFallback);
        let only_left: NodeIndex = fallback_builder.gates_mut().leaf(TwoLeaf::Left)?;
        fallback_builder.push_rule(only_left, PolicyOutcome::FirstMatch);
        let fallback_policy: OwnedPolicy<TwoLeaf, PolicyOutcome> = fallback_builder.build()?;
        assert_eq!(
            fallback_policy.select_first(|leaf: &TwoLeaf| eval_two_leaf(*leaf, false, true)),
            Ok(&PolicyOutcome::DefaultFallback)
        );
        assert_eq!(
            fallback_policy
                .select_first_with_source(|leaf: &TwoLeaf| eval_two_leaf(*leaf, false, true)),
            Ok((&PolicyOutcome::DefaultFallback, SelectionSource::Fallback))
        );
        Ok(())
    }

    #[test]
    fn policy_select_all_and_empty_fallback_only_policy() -> Result<(), GateError> {
        let mut builder: PolicyBuilder<TwoLeaf, PolicyOutcome> =
            PolicyBuilder::new(PolicyOutcome::DefaultFallback);
        let left_node: NodeIndex = builder.gates_mut().leaf(TwoLeaf::Left)?;
        let right_node: NodeIndex = builder.gates_mut().leaf(TwoLeaf::Right)?;
        let not_right: NodeIndex = builder.gates_mut().not(right_node)?;
        builder.push_rule(left_node, PolicyOutcome::FirstMatch);
        builder.push_rule(right_node, PolicyOutcome::SecondMatch);
        builder.push_rule(not_right, PolicyOutcome::ThirdMatch);
        let policy: OwnedPolicy<TwoLeaf, PolicyOutcome> = builder.build()?;

        let mut matched: Vec<(usize, PolicyOutcome)> = Vec::new();
        let count: usize = policy.select_all(
            |leaf: &TwoLeaf| eval_two_leaf(*leaf, true, false),
            |rule_index: usize, outcome: &PolicyOutcome| {
                matched.push((rule_index, *outcome));
            },
        )?;
        assert_eq!(count, 2);
        assert_eq!(
            matched,
            [
                (0, PolicyOutcome::FirstMatch),
                (2, PolicyOutcome::ThirdMatch)
            ]
        );

        let empty_policy: OwnedPolicy<TwoLeaf, PolicyOutcome> =
            PolicyBuilder::new(PolicyOutcome::DefaultFallback).build()?;
        assert!(empty_policy.rules().is_empty());
        assert_eq!(empty_policy.max_depth(), 0);
        assert_eq!(
            empty_policy.select_first(|_leaf: &TwoLeaf| true),
            Ok(&PolicyOutcome::DefaultFallback)
        );
        assert_eq!(
            empty_policy.select_first_with_source(|_leaf: &TwoLeaf| true),
            Ok((&PolicyOutcome::DefaultFallback, SelectionSource::Fallback))
        );
        let callback_calls: Cell<usize> = Cell::new(0);
        let empty_matches: usize = empty_policy.select_all(
            |_leaf: &TwoLeaf| true,
            |_rule_index: usize, _outcome: &PolicyOutcome| {
                callback_calls.set(callback_calls.get().saturating_add(1));
            },
        )?;
        assert_eq!(empty_matches, 0);
        assert_eq!(callback_calls.get(), 0);
        Ok(())
    }

    #[test]
    fn vec_trace_sink_on_gate_evaluate_trace() -> Result<(), GateError> {
        let mut gate_builder: GateBuilder<TwoLeaf> = GateBuilder::new();
        let gate_left: NodeIndex = gate_builder.leaf(TwoLeaf::Left)?;
        let gate_right: NodeIndex = gate_builder.leaf(TwoLeaf::Right)?;
        let xor_root: NodeIndex = gate_builder.xor(gate_left, gate_right)?;
        let xor_gate: OwnedGate<TwoLeaf> = gate_builder.build(xor_root)?;

        let mut xor_sink: VecTraceSink = VecTraceSink::new();
        let xor_outcome: bool = xor_gate.evaluate_trace(
            |leaf: &TwoLeaf| eval_two_leaf(*leaf, false, true),
            &mut xor_sink,
        )?;
        assert!(xor_outcome);
        let expected_xor_trace: [TraceEvent; 3] = [
            TraceEvent {
                node_index: NodeIndex::new(0),
                outcome: false,
                kind: TraceEventKind::Evaluated,
            },
            TraceEvent {
                node_index: NodeIndex::new(1),
                outcome: true,
                kind: TraceEventKind::Evaluated,
            },
            TraceEvent {
                node_index: NodeIndex::new(2),
                outcome: true,
                kind: TraceEventKind::Evaluated,
            },
        ];
        assert_eq!(xor_sink.events(), &expected_xor_trace);
        assert_eq!(xor_sink.into_events().len(), 3);

        let mut implies_builder: GateBuilder<TwoLeaf> = GateBuilder::new();
        let implies_left: NodeIndex = implies_builder.leaf(TwoLeaf::Left)?;
        let implies_right: NodeIndex = implies_builder.leaf(TwoLeaf::Right)?;
        let implies_root: NodeIndex = implies_builder.implies(implies_left, implies_right)?;
        let implies_gate: OwnedGate<TwoLeaf> = implies_builder.build(implies_root)?;
        let mut implies_sink: VecTraceSink = VecTraceSink::new();
        let implies_outcome: bool = implies_gate.evaluate_trace(
            |leaf: &TwoLeaf| eval_two_leaf(*leaf, false, false),
            &mut implies_sink,
        )?;
        assert!(implies_outcome);
        let expected_implies_trace: [TraceEvent; 2] = [
            TraceEvent {
                node_index: NodeIndex::new(0),
                outcome: false,
                kind: TraceEventKind::Evaluated,
            },
            TraceEvent {
                node_index: NodeIndex::new(2),
                outcome: true,
                kind: TraceEventKind::ShortCircuited,
            },
        ];
        assert_eq!(implies_sink.events(), &expected_implies_trace);
        Ok(())
    }

    #[test]
    fn vec_trace_sink_on_policy_select_first_trace() -> Result<(), GateError> {
        let mut policy_builder: PolicyBuilder<TwoLeaf, PolicyOutcome> =
            PolicyBuilder::new(PolicyOutcome::DefaultFallback);
        let left_node: NodeIndex = policy_builder.gates_mut().leaf(TwoLeaf::Left)?;
        let right_node: NodeIndex = policy_builder.gates_mut().leaf(TwoLeaf::Right)?;
        let rule_zero_and: NodeIndex = policy_builder.gates_mut().and(left_node, right_node)?;
        let rule_one_or: NodeIndex = policy_builder.gates_mut().or(right_node, left_node)?;
        let rule_two_not: NodeIndex = policy_builder.gates_mut().not(left_node)?;
        policy_builder.push_rule(rule_zero_and, PolicyOutcome::FirstMatch);
        policy_builder.push_rule(rule_one_or, PolicyOutcome::SecondMatch);
        policy_builder.push_rule(rule_two_not, PolicyOutcome::ThirdMatch);
        let policy: OwnedPolicy<TwoLeaf, PolicyOutcome> = policy_builder.build()?;

        let mut policy_sink: VecTraceSink = VecTraceSink::new();
        let selection: (&PolicyOutcome, SelectionSource) = policy.select_first_trace(
            |leaf: &TwoLeaf| eval_two_leaf(*leaf, false, true),
            &mut policy_sink,
        )?;
        assert_eq!(
            selection,
            (&PolicyOutcome::SecondMatch, SelectionSource::Rule(1))
        );
        let expected_policy_trace: [TraceEvent; 4] = [
            TraceEvent {
                node_index: NodeIndex::new(0),
                outcome: false,
                kind: TraceEventKind::Evaluated,
            },
            TraceEvent {
                node_index: NodeIndex::new(2),
                outcome: false,
                kind: TraceEventKind::ShortCircuited,
            },
            TraceEvent {
                node_index: NodeIndex::new(1),
                outcome: true,
                kind: TraceEventKind::Evaluated,
            },
            TraceEvent {
                node_index: NodeIndex::new(3),
                outcome: true,
                kind: TraceEventKind::ShortCircuited,
            },
        ];
        assert_eq!(policy_sink.events(), &expected_policy_trace);
        Ok(())
    }

    #[test]
    fn alloc_diamond_dag_40_and_63_validation() -> Result<(), GateError> {
        let nodes_40: Vec<super::GateNode<TwoLeaf>> = build_diamond_nodes::<40>(false).to_vec();
        let nodes_63_alt: Vec<super::GateNode<TwoLeaf>> = build_diamond_nodes::<63>(true).to_vec();

        let owned_40: OwnedGate<TwoLeaf> = OwnedGate::from_nodes(nodes_40)?;
        let owned_63: OwnedGate<TwoLeaf> = OwnedGate::from_nodes(nodes_63_alt.clone())?;
        assert_eq!(owned_40.depth(), 40);
        assert_eq!(owned_63.depth(), 63);
        assert!(!owned_40.evaluate(|_leaf: &TwoLeaf| false)?);

        let policy_rules: Vec<PolicyRule<PolicyOutcome>> = [PolicyRule::new(
            NodeIndex::new(62),
            PolicyOutcome::FirstMatch,
        )]
        .to_vec();
        let owned_policy: OwnedPolicy<TwoLeaf, PolicyOutcome> = Policy::from_parts(
            nodes_63_alt,
            policy_rules,
            PolicyOutcome::DefaultFallback,
            ValidationLimits::DEFAULT,
        )?;
        assert_eq!(owned_policy.max_depth(), 63);
        Ok(())
    }

    #[test]
    fn alloc_deep_policy_select_first_with_scratch() -> Result<(), GateError> {
        let mut builder: PolicyBuilder<TwoLeaf, PolicyOutcome> = PolicyBuilder::with_limits(
            PolicyOutcome::DefaultFallback,
            ValidationLimits::new(128, 256),
        );
        let mut current: NodeIndex = builder.gates_mut().leaf(TwoLeaf::Left)?;
        for _step in 0_usize..69_usize {
            current = builder.gates_mut().not(current)?;
        }
        builder.push_rule(current, PolicyOutcome::FirstMatch);
        let deep_policy: OwnedPolicy<TwoLeaf, PolicyOutcome> = builder.build()?;
        assert_eq!(deep_policy.max_depth(), 70);

        let expected_err: GateError =
            GateError::StackCapacityExceeded { required_depth: 70, capacity: 64 };
        assert_eq!(
            deep_policy.select_first(|_leaf: &TwoLeaf| false),
            Err(expected_err)
        );
        assert_eq!(
            deep_policy.try_select_first(|_leaf: &TwoLeaf| -> Result<bool, u8> { Ok(false) }),
            Ok(Err(expected_err))
        );

        let mut large_scratch: [EvalFrame; 70] = [EvalFrame::EMPTY; 70];
        assert_eq!(
            deep_policy.select_first_with_scratch(&mut large_scratch, |_leaf: &TwoLeaf| false),
            Ok(&PolicyOutcome::FirstMatch)
        );
        assert_eq!(
            deep_policy.select_first_with_scratch(&mut large_scratch, |_leaf: &TwoLeaf| true),
            Ok(&PolicyOutcome::DefaultFallback)
        );
        Ok(())
    }

    #[test]
    fn alloc_policy_builder_enforces_max_rules_limit() -> Result<(), GateError> {
        let mut builder: PolicyBuilder<TwoLeaf, PolicyOutcome> = PolicyBuilder::with_limits(
            PolicyOutcome::DefaultFallback,
            ValidationLimits::DEFAULT.with_max_rules(1),
        );
        let left: NodeIndex = builder.gates_mut().leaf(TwoLeaf::Left)?;
        let right: NodeIndex = builder.gates_mut().leaf(TwoLeaf::Right)?;
        builder.push_rule(left, PolicyOutcome::FirstMatch);
        builder.push_rule(right, PolicyOutcome::SecondMatch);
        assert_eq!(
            builder.build(),
            Err(GateError::RuleLimitExceeded { count: 2, max_rules: 1 })
        );
        Ok(())
    }
}
