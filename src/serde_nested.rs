//! Human-readable nested expression `serde` format validating directly into flat arenas.

use core::num::TryFromIntError;

use serde::ser::{Error as SerError, SerializeMap, SerializeSeq, SerializeStruct};
use serde::{Serialize, Serializer};

use crate::arena::Gate;
use crate::models::{DEFAULT_MAX_SERIALIZED_NODES, GateError, GateNode, HARD_STACK_CAP, NodeIndex};
use crate::policy::{Policy, PolicyRule};

/// Serializes any [`Gate`] as a human-readable nested expression tree (iterative, zero recursion).
impl<P, Storage> Serialize for Gate<P, Storage>
where
    P: Serialize,
    Storage: AsRef<[GateNode<P>]>,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if usize::from(self.depth()) > HARD_STACK_CAP {
            return Err(SerError::custom(stack_capacity_error(self.depth())));
        }
        let _expanded_count: u32 =
            count_expanded_nodes(self.nodes(), self.root(), 0, DEFAULT_MAX_SERIALIZED_NODES)
                .map_err(SerError::custom)?;
        let root_node: NestedNode<'_, P> = NestedNode { nodes: self.nodes(), index: self.root() };
        root_node.serialize(serializer)
    }
}

/// Serializes any [`Policy`] as a human-readable list of `(gate, outcome)` rules plus explicit `fallback`.
impl<P, O, NodeStorage, RuleStorage> Serialize for Policy<P, O, NodeStorage, RuleStorage>
where
    P: Serialize,
    O: Serialize,
    NodeStorage: AsRef<[GateNode<P>]>,
    RuleStorage: AsRef<[PolicyRule<O>]>,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if usize::from(self.max_depth()) > HARD_STACK_CAP {
            return Err(SerError::custom(stack_capacity_error(self.max_depth())));
        }
        let _expanded_count: u32 =
            count_policy_expanded_nodes(self.nodes(), self.rules(), DEFAULT_MAX_SERIALIZED_NODES)
                .map_err(SerError::custom)?;
        let mut state: S::SerializeStruct = serializer.serialize_struct("Policy", 2)?;
        let rules_slice: NestedRulesSlice<'_, P, O> =
            NestedRulesSlice { nodes: self.nodes(), rules: self.rules() };
        state.serialize_field("rules", &rules_slice)?;
        state.serialize_field("fallback", self.fallback())?;
        state.end()
    }
}

fn count_policy_expanded_nodes<P, O>(
    nodes: &[GateNode<P>],
    rules: &[PolicyRule<O>],
    max_expanded: u32,
) -> Result<u32, GateError> {
    let mut total_expanded: u32 = 0;
    for rule in rules {
        total_expanded = count_expanded_nodes(nodes, rule.gate_root, total_expanded, max_expanded)?;
    }
    Ok(total_expanded)
}

fn count_expanded_nodes<P>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
    initial_count: u32,
    max_expanded: u32,
) -> Result<u32, GateError> {
    let mut stack: [NodeIndex; HARD_STACK_CAP] = [NodeIndex::new(0); HARD_STACK_CAP];
    let mut stack_len: usize = 0;
    push_count_frame(&mut stack, &mut stack_len, root)?;
    let mut expanded_count: u32 = initial_count;
    while let Some(next_len) = stack_len.checked_sub(1) {
        stack_len = next_len;
        let current: NodeIndex = *stack.get(stack_len).ok_or(GateError::InternalInvariant)?;
        expanded_count = expanded_count
            .checked_add(1)
            .ok_or(GateError::CountOverflow)?;
        if expanded_count > max_expanded {
            return Err(GateError::ExpansionLimitExceeded { count: expanded_count, max_expanded });
        }
        let Ok(raw_index): Result<usize, TryFromIntError> = usize::try_from(current.get()) else {
            return Err(invalid_root_error(current, nodes.len()));
        };
        let Some(node): Option<&GateNode<P>> = nodes.get(raw_index) else {
            return Err(invalid_root_error(current, nodes.len()));
        };
        push_node_children(&mut stack, &mut stack_len, node)?;
    }
    Ok(expanded_count)
}

fn push_node_children<P>(
    stack: &mut [NodeIndex; HARD_STACK_CAP],
    stack_len: &mut usize,
    node: &GateNode<P>,
) -> Result<(), GateError> {
    match *node {
        GateNode::True | GateNode::False | GateNode::Leaf(_) => Ok(()),
        GateNode::Not(child) => push_count_frame(stack, stack_len, child),
        GateNode::And(left, right)
        | GateNode::Or(left, right)
        | GateNode::Xor(left, right)
        | GateNode::Nand(left, right)
        | GateNode::Nor(left, right)
        | GateNode::Implies(left, right)
        | GateNode::Xnor(left, right) => {
            push_count_frame(stack, stack_len, right)?;
            push_count_frame(stack, stack_len, left)
        }
    }
}

fn push_count_frame(
    stack: &mut [NodeIndex; HARD_STACK_CAP],
    stack_len: &mut usize,
    index: NodeIndex,
) -> Result<(), GateError> {
    let Some(slot): Option<&mut NodeIndex> = stack.get_mut(*stack_len) else {
        let required_depth: u16 = u16::try_from(stack_len.saturating_add(1)).unwrap_or(u16::MAX);
        return Err(stack_capacity_error(required_depth));
    };
    *slot = index;
    *stack_len = stack_len.checked_add(1).ok_or(GateError::CountOverflow)?;
    Ok(())
}

fn stack_capacity_error(required_depth: u16) -> GateError {
    let capacity: u16 = u16::try_from(HARD_STACK_CAP).unwrap_or(u16::MAX);
    GateError::StackCapacityExceeded { required_depth, capacity }
}

fn invalid_root_error(index: NodeIndex, len: usize) -> GateError {
    let node_count: u32 = u32::try_from(len).unwrap_or(u32::MAX);
    GateError::InvalidRootIndex { root_index: index.get(), node_count }
}

struct NestedNode<'arena, P> {
    nodes: &'arena [GateNode<P>],
    index: NodeIndex,
}

impl<P> Serialize for NestedNode<'_, P>
where
    P: Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let Ok(raw_index): Result<usize, TryFromIntError> = usize::try_from(self.index.get())
        else {
            return Err(SerError::custom(invalid_root_error(
                self.index,
                self.nodes.len(),
            )));
        };
        let Some(node): Option<&GateNode<P>> = self.nodes.get(raw_index) else {
            return Err(SerError::custom(invalid_root_error(
                self.index,
                self.nodes.len(),
            )));
        };
        let mut map: S::SerializeMap = serializer.serialize_map(Some(1))?;
        serialize_nested_node_entry(self.nodes, node, &mut map)?;
        map.end()
    }
}

fn serialize_nested_node_entry<P, Map>(
    nodes: &[GateNode<P>],
    node: &GateNode<P>,
    map: &mut Map,
) -> Result<(), Map::Error>
where
    P: Serialize,
    Map: SerializeMap,
{
    match *node {
        GateNode::True => map.serialize_entry("true", &()),
        GateNode::False => map.serialize_entry("false", &()),
        GateNode::Leaf(ref leaf) => map.serialize_entry("leaf", leaf),
        GateNode::Not(child) => {
            let child_node: NestedNode<'_, P> = NestedNode { nodes, index: child };
            map.serialize_entry("not", &child_node)
        }
        GateNode::And(left, right)
        | GateNode::Or(left, right)
        | GateNode::Xor(left, right)
        | GateNode::Nand(left, right)
        | GateNode::Nor(left, right)
        | GateNode::Implies(left, right)
        | GateNode::Xnor(left, right) => {
            let Some(key): Option<&'static str> = binary_op_key(node) else {
                return Err(SerError::custom("unexpected non-binary gate node"));
            };
            let pair: [NestedNode<'_, P>; 2] = [
                NestedNode { nodes, index: left },
                NestedNode { nodes, index: right },
            ];
            map.serialize_entry(key, pair.as_slice())
        }
    }
}

fn binary_op_key<P>(node: &GateNode<P>) -> Option<&'static str> {
    match *node {
        GateNode::And(_, _) => Some("and"),
        GateNode::Or(_, _) => Some("or"),
        GateNode::Xor(_, _) => Some("xor"),
        GateNode::Nand(_, _) => Some("nand"),
        GateNode::Nor(_, _) => Some("nor"),
        GateNode::Implies(_, _) => Some("implies"),
        GateNode::Xnor(_, _) => Some("xnor"),
        GateNode::True | GateNode::False | GateNode::Leaf(_) | GateNode::Not(_) => None,
    }
}

struct NestedRulesSlice<'arena, P, O> {
    nodes: &'arena [GateNode<P>],
    rules: &'arena [PolicyRule<O>],
}

impl<P, O> Serialize for NestedRulesSlice<'_, P, O>
where
    P: Serialize,
    O: Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut seq: S::SerializeSeq = serializer.serialize_seq(Some(self.rules.len()))?;
        for rule in self.rules {
            let rule_ref: NestedRuleRef<'_, P, O> = NestedRuleRef { nodes: self.nodes, rule };
            seq.serialize_element(&rule_ref)?;
        }
        seq.end()
    }
}

struct NestedRuleRef<'arena, P, O> {
    nodes: &'arena [GateNode<P>],
    rule: &'arena PolicyRule<O>,
}

impl<P, O> Serialize for NestedRuleRef<'_, P, O>
where
    P: Serialize,
    O: Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state: S::SerializeStruct = serializer.serialize_struct("PolicyRule", 2)?;
        let gate_node: NestedNode<'_, P> =
            NestedNode { nodes: self.nodes, index: self.rule.gate_root };
        state.serialize_field("gate", &gate_node)?;
        state.serialize_field("outcome", &self.rule.outcome)?;
        state.end()
    }
}

#[cfg(feature = "alloc")]
pub use nested_de::{deserialize_nested_gate_with_limits, deserialize_nested_policy_with_limits};

#[cfg(feature = "alloc")]
mod nested_de {
    use alloc::vec::Vec;
    use core::fmt;
    use core::marker::PhantomData;

    use serde::de::{DeserializeSeed, Error as DeError, IgnoredAny, MapAccess, SeqAccess, Visitor};
    use serde::{Deserialize, Deserializer};

    use crate::arena::OwnedGate;
    use crate::builder::GateBuilder;
    use crate::models::{GateError, GateNode, NodeIndex, ValidationLimits};
    use crate::policy::{OwnedPolicy, PolicyRule};

    /// Deserializes a human-readable nested expression (including `all`/`any` sugar) into a validated [`OwnedGate`] under `limits`.
    ///
    /// # Parameters
    ///
    /// - `deserializer`: any `serde` [`Deserializer`] producing the nested gate wire format.
    /// - `limits`: structural depth and node-count bounds enforced during deserialization.
    ///
    /// # Returns
    ///
    /// A validated [`OwnedGate`] decoded under `limits`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if decoding fails or `limits` are violated.
    pub fn deserialize_nested_gate_with_limits<'de, D, P>(
        deserializer: D,
        limits: ValidationLimits,
    ) -> Result<OwnedGate<P>, D::Error>
    where
        D: Deserializer<'de>,
        P: Deserialize<'de>,
    {
        let mut builder: GateBuilder<P> = GateBuilder::with_limits(limits);
        let root: NodeIndex =
            NestedExprSeed { builder: &mut builder, limits, depth: 1 }.deserialize(deserializer)?;
        builder.build(root).map_err(DeError::custom)
    }

    /// Deserializes a human-readable policy document into a validated shared-arena [`OwnedPolicy`] under `limits`.
    ///
    /// # Parameters
    ///
    /// - `deserializer`: any `serde` [`Deserializer`] producing the nested policy wire format.
    /// - `limits`: structural depth, node-count, and rule-count bounds enforced during deserialization.
    ///
    /// # Returns
    ///
    /// A validated [`OwnedPolicy`] decoded under `limits`.
    ///
    /// # Errors
    ///
    /// Returns `D::Error` if decoding fails or `limits` are violated.
    pub fn deserialize_nested_policy_with_limits<'de, D, P, O>(
        deserializer: D,
        limits: ValidationLimits,
    ) -> Result<OwnedPolicy<P, O>, D::Error>
    where
        D: Deserializer<'de>,
        P: Deserialize<'de>,
        O: Deserialize<'de>,
    {
        deserializer.deserialize_struct(
            "Policy",
            NESTED_POLICY_FIELDS,
            NestedPolicyVisitor::<P, O> { limits, _marker: PhantomData },
        )
    }

    /// Deserializes a human-readable nested expression (including `all`/`any` sugar) directly into a validated [`OwnedGate`].
    impl<'de, P> Deserialize<'de> for OwnedGate<P>
    where
        P: Deserialize<'de>,
    {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserialize_nested_gate_with_limits(deserializer, ValidationLimits::DEFAULT)
        }
    }

    /// Deserializes a human-readable policy document directly into a validated shared-arena [`OwnedPolicy`].
    impl<'de, P, O> Deserialize<'de> for OwnedPolicy<P, O>
    where
        P: Deserialize<'de>,
        O: Deserialize<'de>,
    {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserialize_nested_policy_with_limits(deserializer, ValidationLimits::DEFAULT)
        }
    }

    const NESTED_OP_KEYS: &[&str] = &[
        "true", "false", "leaf", "not", "and", "or", "xor", "nand", "nor", "implies", "xnor",
        "all", "any",
    ];

    const NESTED_RULE_FIELDS: &[&str] = &["gate", "outcome"];

    const NESTED_POLICY_FIELDS: &[&str] = &["rules", "fallback"];

    #[derive(Clone, Copy)]
    enum NestedOpKey {
        True,
        False,
        Leaf,
        Not,
        And,
        Or,
        Xor,
        Nand,
        Nor,
        Implies,
        Xnor,
        All,
        Any,
    }

    impl<'de> Deserialize<'de> for NestedOpKey {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_identifier(NestedOpKeyVisitor)
        }
    }

    struct NestedOpKeyVisitor;

    impl Visitor<'_> for NestedOpKeyVisitor {
        type Value = NestedOpKey;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a gate expression operator key")
        }

        fn visit_str<ErrType>(self, value: &str) -> Result<Self::Value, ErrType>
        where
            ErrType: DeError,
        {
            match value {
                "true" => Ok(NestedOpKey::True),
                "false" => Ok(NestedOpKey::False),
                "leaf" => Ok(NestedOpKey::Leaf),
                "not" => Ok(NestedOpKey::Not),
                "and" => Ok(NestedOpKey::And),
                "or" => Ok(NestedOpKey::Or),
                "xor" => Ok(NestedOpKey::Xor),
                "nand" => Ok(NestedOpKey::Nand),
                "nor" => Ok(NestedOpKey::Nor),
                "implies" => Ok(NestedOpKey::Implies),
                "xnor" => Ok(NestedOpKey::Xnor),
                "all" => Ok(NestedOpKey::All),
                "any" => Ok(NestedOpKey::Any),
                other => Err(ErrType::unknown_field(other, NESTED_OP_KEYS)),
            }
        }
    }

    struct NestedExprSeed<'builder, P> {
        builder: &'builder mut GateBuilder<P>,
        limits: ValidationLimits,
        depth: u16,
    }

    impl<'de, P> DeserializeSeed<'de> for NestedExprSeed<'_, P>
    where
        P: Deserialize<'de>,
    {
        type Value = NodeIndex;

        fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            if self.depth > self.limits.max_depth {
                return Err(DeError::custom(GateError::DepthLimitExceeded {
                    depth: self.depth,
                    max_depth: self.limits.max_depth,
                }));
            }
            deserializer.deserialize_map(NestedExprVisitor {
                builder: self.builder,
                limits: self.limits,
                depth: self.depth,
            })
        }
    }

    struct NestedExprVisitor<'builder, P> {
        builder: &'builder mut GateBuilder<P>,
        limits: ValidationLimits,
        depth: u16,
    }

    impl<'de, P> Visitor<'de> for NestedExprVisitor<'_, P>
    where
        P: Deserialize<'de>,
    {
        type Value = NodeIndex;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a single-entry nested gate expression map")
        }

        fn visit_map<Map>(self, mut map: Map) -> Result<Self::Value, Map::Error>
        where
            Map: MapAccess<'de>,
        {
            let Some(key): Option<NestedOpKey> = map.next_key()? else {
                return Err(DeError::custom("gate expression map cannot be empty"));
            };
            let node: NodeIndex =
                decode_nested_expr(self.builder, self.limits, self.depth, key, &mut map)?;
            let trailing: Option<IgnoredAny> = map.next_key()?;
            if trailing.is_some() {
                return Err(DeError::custom(
                    "gate expression map must contain exactly one operator key",
                ));
            }
            Ok(node)
        }
    }

    fn decode_nested_expr<'de, P, Map>(
        builder: &mut GateBuilder<P>,
        limits: ValidationLimits,
        depth: u16,
        key: NestedOpKey,
        map: &mut Map,
    ) -> Result<NodeIndex, Map::Error>
    where
        P: Deserialize<'de>,
        Map: MapAccess<'de>,
    {
        match key {
            NestedOpKey::True => {
                let (): () = map.next_value()?;
                builder.constant_true().map_err(DeError::custom)
            }
            NestedOpKey::False => {
                let (): () = map.next_value()?;
                builder.constant_false().map_err(DeError::custom)
            }
            NestedOpKey::Leaf => {
                let leaf: P = map.next_value()?;
                builder.leaf(leaf).map_err(DeError::custom)
            }
            NestedOpKey::Not => {
                let next_depth: u16 =
                    increment_depth(depth, limits.max_depth).map_err(DeError::custom)?;
                let child: NodeIndex = map.next_value_seed(NestedExprSeed {
                    builder: &mut *builder,
                    limits,
                    depth: next_depth,
                })?;
                builder.not(child).map_err(DeError::custom)
            }
            NestedOpKey::And
            | NestedOpKey::Or
            | NestedOpKey::Xor
            | NestedOpKey::Nand
            | NestedOpKey::Nor
            | NestedOpKey::Implies
            | NestedOpKey::Xnor => {
                let next_depth: u16 =
                    increment_depth(depth, limits.max_depth).map_err(DeError::custom)?;
                let (left, right): (NodeIndex, NodeIndex) =
                    map.next_value_seed(BinaryOperandsSeed {
                        builder: &mut *builder,
                        limits,
                        depth: next_depth,
                    })?;
                push_binary_node(builder, key, left, right).map_err(DeError::custom)
            }
            NestedOpKey::All | NestedOpKey::Any => {
                let operands: Vec<NodeIndex> = map.next_value_seed(ListOperandsSeed {
                    builder: &mut *builder,
                    limits,
                    parent_depth: depth,
                })?;
                push_list_node(builder, key, &operands).map_err(DeError::custom)
            }
        }
    }

    fn increment_depth(current: u16, max_depth: u16) -> Result<u16, GateError> {
        let Some(next_depth): Option<u16> = current.checked_add(1) else {
            return Err(GateError::CountOverflow);
        };
        if next_depth > max_depth {
            return Err(GateError::DepthLimitExceeded { depth: next_depth, max_depth });
        }
        Ok(next_depth)
    }

    fn push_binary_node<P>(
        builder: &mut GateBuilder<P>,
        key: NestedOpKey,
        left: NodeIndex,
        right: NodeIndex,
    ) -> Result<NodeIndex, GateError> {
        match key {
            NestedOpKey::And => builder.and(left, right),
            NestedOpKey::Or => builder.or(left, right),
            NestedOpKey::Xor => builder.xor(left, right),
            NestedOpKey::Nand => builder.nand(left, right),
            NestedOpKey::Nor => builder.nor(left, right),
            NestedOpKey::Implies => builder.implies(left, right),
            NestedOpKey::Xnor => builder.xnor(left, right),
            NestedOpKey::True
            | NestedOpKey::False
            | NestedOpKey::Leaf
            | NestedOpKey::Not
            | NestedOpKey::All
            | NestedOpKey::Any => Err(GateError::InternalInvariant),
        }
    }

    fn push_list_node<P>(
        builder: &mut GateBuilder<P>,
        key: NestedOpKey,
        operands: &[NodeIndex],
    ) -> Result<NodeIndex, GateError> {
        match key {
            NestedOpKey::All => builder.all(operands),
            NestedOpKey::Any => builder.any(operands),
            NestedOpKey::True
            | NestedOpKey::False
            | NestedOpKey::Leaf
            | NestedOpKey::Not
            | NestedOpKey::And
            | NestedOpKey::Or
            | NestedOpKey::Xor
            | NestedOpKey::Nand
            | NestedOpKey::Nor
            | NestedOpKey::Implies
            | NestedOpKey::Xnor => Err(GateError::InternalInvariant),
        }
    }

    struct BinaryOperandsSeed<'builder, P> {
        builder: &'builder mut GateBuilder<P>,
        limits: ValidationLimits,
        depth: u16,
    }

    impl<'de, P> DeserializeSeed<'de> for BinaryOperandsSeed<'_, P>
    where
        P: Deserialize<'de>,
    {
        type Value = (NodeIndex, NodeIndex);

        fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_seq(BinaryOperandsVisitor {
                builder: self.builder,
                limits: self.limits,
                depth: self.depth,
            })
        }
    }

    struct BinaryOperandsVisitor<'builder, P> {
        builder: &'builder mut GateBuilder<P>,
        limits: ValidationLimits,
        depth: u16,
    }

    impl<'de, P> Visitor<'de> for BinaryOperandsVisitor<'_, P>
    where
        P: Deserialize<'de>,
    {
        type Value = (NodeIndex, NodeIndex);

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a 2-element operand sequence")
        }

        fn visit_seq<Seq>(self, mut seq: Seq) -> Result<Self::Value, Seq::Error>
        where
            Seq: SeqAccess<'de>,
        {
            let builder: &mut GateBuilder<P> = self.builder;
            let Some(left): Option<NodeIndex> = seq.next_element_seed(NestedExprSeed {
                builder: &mut *builder,
                limits: self.limits,
                depth: self.depth,
            })?
            else {
                return Err(DeError::invalid_length(0, &"a 2-element operand sequence"));
            };
            let Some(right): Option<NodeIndex> = seq.next_element_seed(NestedExprSeed {
                builder: &mut *builder,
                limits: self.limits,
                depth: self.depth,
            })?
            else {
                return Err(DeError::invalid_length(1, &"a 2-element operand sequence"));
            };
            let extra: Option<IgnoredAny> = seq.next_element()?;
            if extra.is_some() {
                return Err(DeError::invalid_length(3, &"a 2-element operand sequence"));
            }
            Ok((left, right))
        }
    }

    struct ListOperandsSeed<'builder, P> {
        builder: &'builder mut GateBuilder<P>,
        limits: ValidationLimits,
        parent_depth: u16,
    }

    impl<'de, P> DeserializeSeed<'de> for ListOperandsSeed<'_, P>
    where
        P: Deserialize<'de>,
    {
        type Value = Vec<NodeIndex>;

        fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_seq(ListOperandsVisitor {
                builder: self.builder,
                limits: self.limits,
                parent_depth: self.parent_depth,
            })
        }
    }

    struct ListOperandsVisitor<'builder, P> {
        builder: &'builder mut GateBuilder<P>,
        limits: ValidationLimits,
        parent_depth: u16,
    }

    /// Checks that a sequence has no trailing element, returning `error` if one is present.
    fn reject_extra_element<'de, Seq: SeqAccess<'de>>(
        seq: &mut Seq,
        error: GateError,
    ) -> Result<(), Seq::Error> {
        let extra: Option<IgnoredAny> = seq.next_element()?;
        if extra.is_some() {
            return Err(DeError::custom(error));
        }
        Ok(())
    }

    impl<'de, P> Visitor<'de> for ListOperandsVisitor<'_, P>
    where
        P: Deserialize<'de>,
    {
        type Value = Vec<NodeIndex>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a sequence of nested gate expressions")
        }

        fn visit_seq<Seq>(self, mut seq: Seq) -> Result<Self::Value, Seq::Error>
        where
            Seq: SeqAccess<'de>,
        {
            let builder: &mut GateBuilder<P> = self.builder;
            let max_nodes_usize: usize =
                usize::try_from(self.limits.max_nodes).unwrap_or(usize::MAX);
            let initial_cap: usize = seq.size_hint().unwrap_or(0).min(max_nodes_usize);
            let mut operands: Vec<NodeIndex> = Vec::with_capacity(initial_cap);
            if max_nodes_usize == 0 {
                reject_extra_element(
                    &mut seq,
                    GateError::NodeLimitExceeded { count: 1, max_nodes: self.limits.max_nodes },
                )?;
                return Ok(operands);
            }
            let Some(first): Option<NodeIndex> = seq.next_element_seed(NestedExprSeed {
                builder: &mut *builder,
                limits: self.limits,
                depth: self.parent_depth,
            })?
            else {
                return Ok(operands);
            };
            operands.push(first);
            if self.parent_depth >= self.limits.max_depth {
                let depth_error: GateError =
                    match increment_depth(self.parent_depth, self.limits.max_depth) {
                        Ok(_depth) => GateError::DepthLimitExceeded {
                            depth: self.parent_depth,
                            max_depth: self.limits.max_depth,
                        },
                        Err(err) => err,
                    };
                reject_extra_element(&mut seq, depth_error)?;
                return Ok(operands);
            }
            let child_depth: u16 = increment_depth(self.parent_depth, self.limits.max_depth)
                .map_err(DeError::custom)?;
            while let Some(node) = {
                if operands.len() >= max_nodes_usize {
                    let count: u32 = u32::try_from(operands.len())
                        .ok()
                        .and_then(|len_u32: u32| len_u32.checked_add(1))
                        .unwrap_or(u32::MAX);
                    reject_extra_element(
                        &mut seq,
                        GateError::NodeLimitExceeded { count, max_nodes: self.limits.max_nodes },
                    )?;
                    None
                } else {
                    seq.next_element_seed(NestedExprSeed {
                        builder: &mut *builder,
                        limits: self.limits,
                        depth: child_depth,
                    })?
                }
            } {
                operands.push(node);
            }
            Ok(operands)
        }
    }

    enum NestedRuleField {
        Gate,
        Outcome,
    }

    impl<'de> Deserialize<'de> for NestedRuleField {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_identifier(NestedRuleFieldVisitor)
        }
    }

    struct NestedRuleFieldVisitor;

    impl Visitor<'_> for NestedRuleFieldVisitor {
        type Value = NestedRuleField;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("`gate` or `outcome`")
        }

        fn visit_str<ErrType>(self, value: &str) -> Result<Self::Value, ErrType>
        where
            ErrType: DeError,
        {
            match value {
                "gate" => Ok(NestedRuleField::Gate),
                "outcome" => Ok(NestedRuleField::Outcome),
                other => Err(ErrType::unknown_field(other, NESTED_RULE_FIELDS)),
            }
        }
    }

    struct NestedRuleSeed<'builder, P, O> {
        builder: &'builder mut GateBuilder<P>,
        limits: ValidationLimits,
        _outcome_marker: PhantomData<fn() -> O>,
    }

    impl<'de, P, O> DeserializeSeed<'de> for NestedRuleSeed<'_, P, O>
    where
        P: Deserialize<'de>,
        O: Deserialize<'de>,
    {
        type Value = PolicyRule<O>;

        fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_struct(
                "PolicyRule",
                NESTED_RULE_FIELDS,
                NestedRuleVisitor {
                    builder: self.builder,
                    limits: self.limits,
                    _outcome_marker: PhantomData,
                },
            )
        }
    }

    struct NestedRuleVisitor<'builder, P, O> {
        builder: &'builder mut GateBuilder<P>,
        limits: ValidationLimits,
        _outcome_marker: PhantomData<fn() -> O>,
    }

    impl<'de, P, O> Visitor<'de> for NestedRuleVisitor<'_, P, O>
    where
        P: Deserialize<'de>,
        O: Deserialize<'de>,
    {
        type Value = PolicyRule<O>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("policy rule with `gate` and `outcome`")
        }

        fn visit_seq<Seq>(self, mut seq: Seq) -> Result<Self::Value, Seq::Error>
        where
            Seq: SeqAccess<'de>,
        {
            let Some(gate_root): Option<NodeIndex> = seq.next_element_seed(NestedExprSeed {
                builder: self.builder,
                limits: self.limits,
                depth: 1,
            })?
            else {
                return Err(DeError::invalid_length(
                    0,
                    &"policy rule with `gate` and `outcome`",
                ));
            };
            let Some(outcome): Option<O> = seq.next_element()? else {
                return Err(DeError::invalid_length(
                    1,
                    &"policy rule with `gate` and `outcome`",
                ));
            };
            let extra: Option<IgnoredAny> = seq.next_element()?;
            if extra.is_some() {
                return Err(DeError::invalid_length(
                    3,
                    &"policy rule with `gate` and `outcome`",
                ));
            }
            Ok(PolicyRule::new(gate_root, outcome))
        }

        fn visit_map<Map>(self, mut map: Map) -> Result<Self::Value, Map::Error>
        where
            Map: MapAccess<'de>,
        {
            let builder: &mut GateBuilder<P> = self.builder;
            let mut gate_root: Option<NodeIndex> = None;
            let mut outcome: Option<O> = None;
            while let Some(field) = map.next_key::<NestedRuleField>()? {
                match field {
                    NestedRuleField::Gate => {
                        if gate_root.is_some() {
                            return Err(DeError::duplicate_field("gate"));
                        }
                        let root: NodeIndex = map.next_value_seed(NestedExprSeed {
                            builder: &mut *builder,
                            limits: self.limits,
                            depth: 1,
                        })?;
                        gate_root = Some(root);
                    }
                    NestedRuleField::Outcome => {
                        if outcome.is_some() {
                            return Err(DeError::duplicate_field("outcome"));
                        }
                        outcome = Some(map.next_value()?);
                    }
                }
            }
            let Some(final_root): Option<NodeIndex> = gate_root else {
                return Err(DeError::missing_field("gate"));
            };
            let Some(final_outcome): Option<O> = outcome else {
                return Err(DeError::missing_field("outcome"));
            };
            Ok(PolicyRule::new(final_root, final_outcome))
        }
    }

    struct NestedRulesSeed<'builder, P, O> {
        builder: &'builder mut GateBuilder<P>,
        limits: ValidationLimits,
        _outcome_marker: PhantomData<fn() -> O>,
    }

    impl<'de, P, O> DeserializeSeed<'de> for NestedRulesSeed<'_, P, O>
    where
        P: Deserialize<'de>,
        O: Deserialize<'de>,
    {
        type Value = Vec<PolicyRule<O>>;

        fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_seq(NestedRulesVisitor {
                builder: self.builder,
                limits: self.limits,
                _outcome_marker: PhantomData,
            })
        }
    }

    struct NestedRulesVisitor<'builder, P, O> {
        builder: &'builder mut GateBuilder<P>,
        limits: ValidationLimits,
        _outcome_marker: PhantomData<fn() -> O>,
    }

    impl<'de, P, O> Visitor<'de> for NestedRulesVisitor<'_, P, O>
    where
        P: Deserialize<'de>,
        O: Deserialize<'de>,
    {
        type Value = Vec<PolicyRule<O>>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a sequence of nested policy rules")
        }

        fn visit_seq<Seq>(self, mut seq: Seq) -> Result<Self::Value, Seq::Error>
        where
            Seq: SeqAccess<'de>,
        {
            let builder: &mut GateBuilder<P> = self.builder;
            let max_rules_usize: usize =
                usize::try_from(self.limits.max_rules).unwrap_or(usize::MAX);
            let initial_cap: usize = seq.size_hint().unwrap_or(0).min(max_rules_usize);
            let mut rules: Vec<PolicyRule<O>> = Vec::with_capacity(initial_cap);
            loop {
                if rules.len() >= max_rules_usize {
                    let extra: Option<IgnoredAny> = seq.next_element()?;
                    if extra.is_some() {
                        let count: u32 = u32::try_from(rules.len())
                            .ok()
                            .and_then(|len_u32: u32| len_u32.checked_add(1))
                            .unwrap_or(u32::MAX);
                        return Err(DeError::custom(GateError::RuleLimitExceeded {
                            count,
                            max_rules: self.limits.max_rules,
                        }));
                    }
                    break;
                }
                let Some(rule): Option<PolicyRule<O>> = seq.next_element_seed(NestedRuleSeed {
                    builder: &mut *builder,
                    limits: self.limits,
                    _outcome_marker: PhantomData,
                })?
                else {
                    break;
                };
                rules.push(rule);
            }
            Ok(rules)
        }
    }

    enum NestedPolicyField {
        Rules,
        Fallback,
    }

    impl<'de> Deserialize<'de> for NestedPolicyField {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_identifier(NestedPolicyFieldVisitor)
        }
    }

    struct NestedPolicyFieldVisitor;

    impl Visitor<'_> for NestedPolicyFieldVisitor {
        type Value = NestedPolicyField;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("`rules` or `fallback`")
        }

        fn visit_str<ErrType>(self, value: &str) -> Result<Self::Value, ErrType>
        where
            ErrType: DeError,
        {
            match value {
                "rules" => Ok(NestedPolicyField::Rules),
                "fallback" => Ok(NestedPolicyField::Fallback),
                other => Err(ErrType::unknown_field(other, NESTED_POLICY_FIELDS)),
            }
        }
    }

    struct NestedPolicyVisitor<P, O> {
        limits: ValidationLimits,
        _marker: PhantomData<fn() -> (P, O)>,
    }

    impl<'de, P, O> Visitor<'de> for NestedPolicyVisitor<P, O>
    where
        P: Deserialize<'de>,
        O: Deserialize<'de>,
    {
        type Value = OwnedPolicy<P, O>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("policy struct with `rules` and `fallback`")
        }

        fn visit_seq<Seq>(self, mut seq: Seq) -> Result<Self::Value, Seq::Error>
        where
            Seq: SeqAccess<'de>,
        {
            let limits: ValidationLimits = self.limits;
            let mut builder: GateBuilder<P> = GateBuilder::with_limits(limits);
            let Some(rules): Option<Vec<PolicyRule<O>>> =
                seq.next_element_seed(NestedRulesSeed {
                    builder: &mut builder,
                    limits,
                    _outcome_marker: PhantomData,
                })?
            else {
                return Err(DeError::invalid_length(0, &self));
            };
            let Some(fallback): Option<O> = seq.next_element()? else {
                return Err(DeError::invalid_length(1, &self));
            };
            let extra: Option<IgnoredAny> = seq.next_element()?;
            if extra.is_some() {
                return Err(DeError::invalid_length(3, &self));
            }
            let (nodes, final_limits): (Vec<GateNode<P>>, ValidationLimits) = builder.into_parts();
            OwnedPolicy::from_parts(nodes, rules, fallback, final_limits).map_err(DeError::custom)
        }

        fn visit_map<Map>(self, mut map: Map) -> Result<Self::Value, Map::Error>
        where
            Map: MapAccess<'de>,
        {
            let limits: ValidationLimits = self.limits;
            let mut builder: GateBuilder<P> = GateBuilder::with_limits(limits);
            let mut rules: Option<Vec<PolicyRule<O>>> = None;
            let mut fallback: Option<O> = None;
            while let Some(field) = map.next_key::<NestedPolicyField>()? {
                match field {
                    NestedPolicyField::Rules => {
                        if rules.is_some() {
                            return Err(DeError::duplicate_field("rules"));
                        }
                        let parsed: Vec<PolicyRule<O>> = map.next_value_seed(NestedRulesSeed {
                            builder: &mut builder,
                            limits,
                            _outcome_marker: PhantomData,
                        })?;
                        rules = Some(parsed);
                    }
                    NestedPolicyField::Fallback => {
                        if fallback.is_some() {
                            return Err(DeError::duplicate_field("fallback"));
                        }
                        fallback = Some(map.next_value()?);
                    }
                }
            }
            finalize_nested_policy(builder, rules, fallback)
        }
    }

    fn finalize_nested_policy<P, O, ErrType>(
        builder: GateBuilder<P>,
        rules: Option<Vec<PolicyRule<O>>>,
        fallback: Option<O>,
    ) -> Result<OwnedPolicy<P, O>, ErrType>
    where
        ErrType: DeError,
    {
        let Some(final_rules): Option<Vec<PolicyRule<O>>> = rules else {
            return Err(DeError::missing_field("rules"));
        };
        let Some(final_fallback): Option<O> = fallback else {
            return Err(DeError::missing_field("fallback"));
        };
        let (nodes, limits): (Vec<GateNode<P>>, ValidationLimits) = builder.into_parts();
        OwnedPolicy::from_parts(nodes, final_rules, final_fallback, limits).map_err(DeError::custom)
    }
}
