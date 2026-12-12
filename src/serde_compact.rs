//! Compact flat-arena `serde` wire wrappers (`CompactGate`, `CompactPolicy`) for cooked assets.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::error::Error;
use core::fmt;
#[cfg(feature = "alloc")]
use core::marker::PhantomData;

#[cfg(feature = "alloc")]
use serde::de::{DeserializeSeed, Error as DeError, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::ser::{Error as SerError, SerializeMap, SerializeSeq, SerializeStruct};
#[cfg(feature = "alloc")]
use serde::{Deserialize, Deserializer};
use serde::{Serialize, Serializer};

use crate::arena::Gate;
#[cfg(feature = "alloc")]
use crate::arena::OwnedGate;
#[cfg(feature = "alloc")]
use crate::models::ValidationLimits;
use crate::models::{GateError, GateNode, NodeIndex};
#[cfg(feature = "alloc")]
use crate::policy::OwnedPolicy;
use crate::policy::{Policy, PolicyRule};

/// Typed error returned by two-phase compact deserialization and structural validation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CompactDecodeError<E> {
    /// Wire deserialization failed before or during payload decoding.
    Deserialize(E),
    /// Structural gate or policy validation failed after decoding wire parts.
    Validation(GateError),
}

impl<E> fmt::Display for CompactDecodeError<E>
where
    E: fmt::Display,
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Deserialize(error) => fmt::Display::fmt(error, formatter),
            Self::Validation(error) => fmt::Display::fmt(error, formatter),
        }
    }
}

impl<E> Error for CompactDecodeError<E>
where
    E: Error + 'static,
{
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Deserialize(error) => Some(error),
            Self::Validation(error) => Some(error),
        }
    }
}

/// Serializes or deserializes a [`Gate`] directly as a flat topological node array plus root index.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct CompactGate<P, Storage>(pub Gate<P, Storage>);

impl<P, Storage> Clone for CompactGate<P, Storage>
where
    Gate<P, Storage>: Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<P, Storage> Copy for CompactGate<P, Storage> where Gate<P, Storage>: Copy {}

impl<P, Storage> From<Gate<P, Storage>> for CompactGate<P, Storage> {
    #[inline]
    fn from(gate: Gate<P, Storage>) -> Self {
        Self(gate)
    }
}

impl<P, Storage> CompactGate<P, Storage> {
    /// Unwraps the inner validated [`Gate`].
    ///
    /// # Returns
    ///
    /// The wrapped [`Gate`].
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> Gate<P, Storage> {
        self.0
    }
}

/// Serializes a [`Gate`] directly in the compact flat-arena wire format.
///
/// # Parameters
///
/// - `gate`: validated gate arena to serialize.
/// - `serializer`: target `serde` [`Serializer`].
///
/// # Returns
///
/// The serializer's success value `S::Ok`.
///
/// # Errors
///
/// Returns `S::Error` if `serializer` fails to emit the compact gate structure.
pub fn serialize_compact_gate<P, Storage, S>(
    gate: &Gate<P, Storage>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    P: Serialize,
    Storage: AsRef<[GateNode<P>]>,
    S: Serializer,
{
    let mut state: S::SerializeStruct = serializer.serialize_struct("CompactGate", 2)?;
    let nodes_slice: CompactNodesSlice<'_, P> = CompactNodesSlice(gate.nodes());
    state.serialize_field("nodes", &nodes_slice)?;
    state.serialize_field("root", &gate.root().get())?;
    state.end()
}

impl<P, Storage> Serialize for CompactGate<P, Storage>
where
    P: Serialize,
    Storage: AsRef<[GateNode<P>]>,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serialize_compact_gate(&self.0, serializer)
    }
}

#[cfg(feature = "alloc")]
impl<'de, P> Deserialize<'de> for CompactGate<P, Vec<GateNode<P>>>
where
    P: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let gate: OwnedGate<P> =
            deserialize_compact_gate_with_limits(deserializer, ValidationLimits::DEFAULT)?;
        Ok(Self(gate))
    }
}

/// Serializes or deserializes a [`Policy`] directly as a flat node array, rule table, and fallback.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct CompactPolicy<P, O, NodeStorage, RuleStorage>(
    pub Policy<P, O, NodeStorage, RuleStorage>,
);

impl<P, O, NodeStorage, RuleStorage> Clone for CompactPolicy<P, O, NodeStorage, RuleStorage>
where
    Policy<P, O, NodeStorage, RuleStorage>: Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<P, O, NodeStorage, RuleStorage> Copy for CompactPolicy<P, O, NodeStorage, RuleStorage> where
    Policy<P, O, NodeStorage, RuleStorage>: Copy
{
}

impl<P, O, NodeStorage, RuleStorage> From<Policy<P, O, NodeStorage, RuleStorage>>
    for CompactPolicy<P, O, NodeStorage, RuleStorage>
{
    #[inline]
    fn from(policy: Policy<P, O, NodeStorage, RuleStorage>) -> Self {
        Self(policy)
    }
}

impl<P, O, NodeStorage, RuleStorage> CompactPolicy<P, O, NodeStorage, RuleStorage> {
    /// Unwraps the inner validated [`Policy`].
    ///
    /// # Returns
    ///
    /// The wrapped [`Policy`].
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> Policy<P, O, NodeStorage, RuleStorage> {
        self.0
    }
}

/// Serializes a [`Policy`] directly in the compact flat-arena wire format.
///
/// # Parameters
///
/// - `policy`: validated policy to serialize.
/// - `serializer`: target `serde` [`Serializer`].
///
/// # Returns
///
/// The serializer's success value `S::Ok`.
///
/// # Errors
///
/// Returns `S::Error` if `serializer` fails to emit the compact policy structure.
pub fn serialize_compact_policy<P, O, NodeStorage, RuleStorage, S>(
    policy: &Policy<P, O, NodeStorage, RuleStorage>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    P: Serialize,
    O: Serialize,
    NodeStorage: AsRef<[GateNode<P>]>,
    RuleStorage: AsRef<[PolicyRule<O>]>,
    S: Serializer,
{
    let mut state: S::SerializeStruct = serializer.serialize_struct("CompactPolicy", 3)?;
    let nodes_slice: CompactNodesSlice<'_, P> = CompactNodesSlice(policy.nodes());
    let rules_slice: CompactRulesSlice<'_, O> = CompactRulesSlice(policy.rules());
    state.serialize_field("nodes", &nodes_slice)?;
    state.serialize_field("rules", &rules_slice)?;
    state.serialize_field("fallback", policy.fallback())?;
    state.end()
}

impl<P, O, NodeStorage, RuleStorage> Serialize for CompactPolicy<P, O, NodeStorage, RuleStorage>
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
        serialize_compact_policy(&self.0, serializer)
    }
}

#[cfg(feature = "alloc")]
impl<'de, P, O> Deserialize<'de> for CompactPolicy<P, O, Vec<GateNode<P>>, Vec<PolicyRule<O>>>
where
    P: Deserialize<'de>,
    O: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let policy: OwnedPolicy<P, O> =
            deserialize_compact_policy_with_limits(deserializer, ValidationLimits::DEFAULT)?;
        Ok(Self(policy))
    }
}

struct CompactNodesSlice<'slice, P>(&'slice [GateNode<P>]);

impl<P> Serialize for CompactNodesSlice<'_, P>
where
    P: Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut seq: S::SerializeSeq = serializer.serialize_seq(Some(self.0.len()))?;
        for node in self.0 {
            let node_ref: CompactNodeRef<'_, P> = CompactNodeRef(node);
            seq.serialize_element(&node_ref)?;
        }
        seq.end()
    }
}

struct CompactNodeRef<'node, P>(&'node GateNode<P>);

impl<P> Serialize for CompactNodeRef<'_, P>
where
    P: Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map: S::SerializeMap = serializer.serialize_map(Some(1))?;
        match *self.0 {
            GateNode::True => map.serialize_entry("True", &())?,
            GateNode::False => map.serialize_entry("False", &())?,
            GateNode::Leaf(ref leaf) => map.serialize_entry("Leaf", leaf)?,
            GateNode::Not(child) => map.serialize_entry("Not", &child.get())?,
            GateNode::And(_, _)
            | GateNode::Or(_, _)
            | GateNode::Xor(_, _)
            | GateNode::Nand(_, _)
            | GateNode::Nor(_, _)
            | GateNode::Implies(_, _)
            | GateNode::Xnor(_, _) => {
                let Some((tag, left, right)): Option<(&'static str, NodeIndex, NodeIndex)> =
                    binary_variant_parts(self.0)
                else {
                    return Err(SerError::custom("unexpected non-binary compact gate node"));
                };
                let pair: [u32; 2] = [left.get(), right.get()];
                map.serialize_entry(tag, &pair)?;
            }
        }
        map.end()
    }
}

fn binary_variant_parts<P>(node: &GateNode<P>) -> Option<(&'static str, NodeIndex, NodeIndex)> {
    match *node {
        GateNode::And(left, right) => Some(("And", left, right)),
        GateNode::Or(left, right) => Some(("Or", left, right)),
        GateNode::Xor(left, right) => Some(("Xor", left, right)),
        GateNode::Nand(left, right) => Some(("Nand", left, right)),
        GateNode::Nor(left, right) => Some(("Nor", left, right)),
        GateNode::Implies(left, right) => Some(("Implies", left, right)),
        GateNode::Xnor(left, right) => Some(("Xnor", left, right)),
        GateNode::True | GateNode::False | GateNode::Leaf(_) | GateNode::Not(_) => None,
    }
}

struct CompactRulesSlice<'slice, O>(&'slice [PolicyRule<O>]);

impl<O> Serialize for CompactRulesSlice<'_, O>
where
    O: Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut seq: S::SerializeSeq = serializer.serialize_seq(Some(self.0.len()))?;
        for rule in self.0 {
            let rule_ref: CompactRuleRef<'_, O> = CompactRuleRef(rule);
            seq.serialize_element(&rule_ref)?;
        }
        seq.end()
    }
}

struct CompactRuleRef<'rule, O>(&'rule PolicyRule<O>);

impl<O> Serialize for CompactRuleRef<'_, O>
where
    O: Serialize,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state: S::SerializeStruct = serializer.serialize_struct("PolicyRule", 2)?;
        state.serialize_field("gate_root", &self.0.gate_root.get())?;
        state.serialize_field("outcome", &self.0.outcome)?;
        state.end()
    }
}

#[cfg(feature = "alloc")]
const COMPACT_GATE_FIELDS: &[&str] = &["nodes", "root"];

#[cfg(feature = "alloc")]
const COMPACT_POLICY_FIELDS: &[&str] = &["nodes", "rules", "fallback"];

#[cfg(feature = "alloc")]
const COMPACT_RULE_FIELDS: &[&str] = &["gate_root", "outcome"];

#[cfg(feature = "alloc")]
const COMPACT_NODE_VARIANTS: &[&str] = &[
    "True", "False", "Leaf", "Not", "And", "Or", "Xor", "Nand", "Nor", "Implies", "Xnor",
];

#[cfg(feature = "alloc")]
#[derive(Clone, Copy)]
enum CompactNodeKey {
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
}

#[cfg(feature = "alloc")]
impl<'de> Deserialize<'de> for CompactNodeKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_identifier(CompactNodeKeyVisitor)
    }
}

#[cfg(feature = "alloc")]
struct CompactNodeKeyVisitor;

#[cfg(feature = "alloc")]
impl Visitor<'_> for CompactNodeKeyVisitor {
    type Value = CompactNodeKey;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a compact gate node variant name")
    }

    fn visit_str<ErrType>(self, value: &str) -> Result<Self::Value, ErrType>
    where
        ErrType: DeError,
    {
        match value {
            "True" => Ok(CompactNodeKey::True),
            "False" => Ok(CompactNodeKey::False),
            "Leaf" => Ok(CompactNodeKey::Leaf),
            "Not" => Ok(CompactNodeKey::Not),
            "And" => Ok(CompactNodeKey::And),
            "Or" => Ok(CompactNodeKey::Or),
            "Xor" => Ok(CompactNodeKey::Xor),
            "Nand" => Ok(CompactNodeKey::Nand),
            "Nor" => Ok(CompactNodeKey::Nor),
            "Implies" => Ok(CompactNodeKey::Implies),
            "Xnor" => Ok(CompactNodeKey::Xnor),
            other => Err(ErrType::unknown_field(other, COMPACT_NODE_VARIANTS)),
        }
    }
}

#[cfg(feature = "alloc")]
struct CompactNodeOwned<P>(GateNode<P>);

#[cfg(feature = "alloc")]
impl<'de, P> Deserialize<'de> for CompactNodeOwned<P>
where
    P: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(CompactNodeVisitor::<P>(PhantomData))
    }
}

#[cfg(feature = "alloc")]
struct CompactNodeVisitor<P>(PhantomData<fn() -> P>);

#[cfg(feature = "alloc")]
impl<'de, P> Visitor<'de> for CompactNodeVisitor<P>
where
    P: Deserialize<'de>,
{
    type Value = CompactNodeOwned<P>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a single-entry tagged compact gate node map")
    }

    fn visit_map<Map>(self, mut map: Map) -> Result<Self::Value, Map::Error>
    where
        Map: MapAccess<'de>,
    {
        let Some(key): Option<CompactNodeKey> = map.next_key()? else {
            return Err(DeError::custom("compact gate node map cannot be empty"));
        };
        let node: GateNode<P> = decode_compact_node(key, &mut map)?;
        let trailing: Option<IgnoredAny> = map.next_key()?;
        if trailing.is_some() {
            return Err(DeError::custom(
                "compact gate node map must contain exactly one entry",
            ));
        }
        Ok(CompactNodeOwned(node))
    }
}

#[cfg(feature = "alloc")]
fn decode_compact_node<'de, P, Map>(
    key: CompactNodeKey,
    map: &mut Map,
) -> Result<GateNode<P>, Map::Error>
where
    P: Deserialize<'de>,
    Map: MapAccess<'de>,
{
    match key {
        CompactNodeKey::True => {
            let (): () = map.next_value()?;
            Ok(GateNode::True)
        }
        CompactNodeKey::False => {
            let (): () = map.next_value()?;
            Ok(GateNode::False)
        }
        CompactNodeKey::Leaf => {
            let leaf: P = map.next_value()?;
            Ok(GateNode::Leaf(leaf))
        }
        CompactNodeKey::Not => {
            let child: u32 = map.next_value()?;
            Ok(GateNode::Not(NodeIndex::new(child)))
        }
        CompactNodeKey::And
        | CompactNodeKey::Or
        | CompactNodeKey::Xor
        | CompactNodeKey::Nand
        | CompactNodeKey::Nor
        | CompactNodeKey::Implies
        | CompactNodeKey::Xnor => {
            let [left, right]: [u32; 2] = map.next_value()?;
            let left_index: NodeIndex = NodeIndex::new(left);
            let right_index: NodeIndex = NodeIndex::new(right);
            let Some(node): Option<GateNode<P>> = build_binary_node(key, left_index, right_index)
            else {
                return Err(DeError::custom("unexpected non-binary compact node key"));
            };
            Ok(node)
        }
    }
}

#[cfg(feature = "alloc")]
fn build_binary_node<P>(
    key: CompactNodeKey,
    left: NodeIndex,
    right: NodeIndex,
) -> Option<GateNode<P>> {
    match key {
        CompactNodeKey::And => Some(GateNode::And(left, right)),
        CompactNodeKey::Or => Some(GateNode::Or(left, right)),
        CompactNodeKey::Xor => Some(GateNode::Xor(left, right)),
        CompactNodeKey::Nand => Some(GateNode::Nand(left, right)),
        CompactNodeKey::Nor => Some(GateNode::Nor(left, right)),
        CompactNodeKey::Implies => Some(GateNode::Implies(left, right)),
        CompactNodeKey::Xnor => Some(GateNode::Xnor(left, right)),
        CompactNodeKey::True
        | CompactNodeKey::False
        | CompactNodeKey::Leaf
        | CompactNodeKey::Not => None,
    }
}

#[cfg(feature = "alloc")]
const COMPACT_GATE_EXPECTED: &str = "compact gate struct with `nodes` and `root`";

#[cfg(feature = "alloc")]
const COMPACT_POLICY_EXPECTED: &str = "compact policy struct with `nodes`, `rules`, and `fallback`";

#[cfg(feature = "alloc")]
struct CompactNodesSeed<'err, P> {
    limits: ValidationLimits,
    limit_error: &'err mut Option<GateError>,
    _marker: PhantomData<fn() -> P>,
}

#[cfg(feature = "alloc")]
impl<'de, P> DeserializeSeed<'de> for CompactNodesSeed<'_, P>
where
    P: Deserialize<'de>,
{
    type Value = Vec<GateNode<P>>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(CompactNodesVisitor::<P> {
            limits: self.limits,
            limit_error: self.limit_error,
            _marker: PhantomData,
        })
    }
}

#[cfg(feature = "alloc")]
struct CompactNodesVisitor<'err, P> {
    limits: ValidationLimits,
    limit_error: &'err mut Option<GateError>,
    _marker: PhantomData<fn() -> P>,
}

#[cfg(feature = "alloc")]
impl<'de, P> Visitor<'de> for CompactNodesVisitor<'_, P>
where
    P: Deserialize<'de>,
{
    type Value = Vec<GateNode<P>>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a sequence of compact gate nodes")
    }

    fn visit_seq<Seq>(self, mut seq: Seq) -> Result<Self::Value, Seq::Error>
    where
        Seq: SeqAccess<'de>,
    {
        let max_nodes_usize: usize = usize::try_from(self.limits.max_nodes).unwrap_or(usize::MAX);
        let initial_cap: usize = seq.size_hint().unwrap_or(0).min(max_nodes_usize);
        let mut nodes: Vec<GateNode<P>> = Vec::with_capacity(initial_cap);
        loop {
            if nodes.len() >= max_nodes_usize {
                let extra: Option<IgnoredAny> = seq.next_element()?;
                if extra.is_some() {
                    let count: u32 = u32::try_from(nodes.len())
                        .ok()
                        .and_then(|len_u32: u32| len_u32.checked_add(1))
                        .unwrap_or(u32::MAX);
                    let gate_error: GateError =
                        GateError::NodeLimitExceeded { count, max_nodes: self.limits.max_nodes };
                    *self.limit_error = Some(gate_error);
                    return Err(DeError::custom(gate_error));
                }
                break;
            }
            let Some(owned): Option<CompactNodeOwned<P>> = seq.next_element()? else {
                break;
            };
            nodes.push(owned.0);
        }
        Ok(nodes)
    }
}

#[cfg(feature = "alloc")]
enum CompactGateField {
    Nodes,
    Root,
}

#[cfg(feature = "alloc")]
impl<'de> Deserialize<'de> for CompactGateField {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_identifier(CompactGateFieldVisitor)
    }
}

#[cfg(feature = "alloc")]
struct CompactGateFieldVisitor;

#[cfg(feature = "alloc")]
impl Visitor<'_> for CompactGateFieldVisitor {
    type Value = CompactGateField;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("`nodes` or `root`")
    }

    fn visit_str<ErrType>(self, value: &str) -> Result<Self::Value, ErrType>
    where
        ErrType: DeError,
    {
        match value {
            "nodes" => Ok(CompactGateField::Nodes),
            "root" => Ok(CompactGateField::Root),
            other => Err(ErrType::unknown_field(other, COMPACT_GATE_FIELDS)),
        }
    }
}

#[cfg(feature = "alloc")]
struct RawCompactGate<P> {
    nodes: Vec<GateNode<P>>,
    root: u32,
}

#[cfg(feature = "alloc")]
struct RawCompactGateVisitor<'err, P> {
    limits: ValidationLimits,
    limit_error: &'err mut Option<GateError>,
    _marker: PhantomData<fn() -> P>,
}

#[cfg(feature = "alloc")]
impl<'de, P> Visitor<'de> for RawCompactGateVisitor<'_, P>
where
    P: Deserialize<'de>,
{
    type Value = RawCompactGate<P>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(COMPACT_GATE_EXPECTED)
    }

    fn visit_seq<Seq>(self, mut seq: Seq) -> Result<Self::Value, Seq::Error>
    where
        Seq: SeqAccess<'de>,
    {
        let limits: ValidationLimits = self.limits;
        let Some(nodes): Option<Vec<GateNode<P>>> = seq.next_element_seed(CompactNodesSeed {
            limits,
            limit_error: self.limit_error,
            _marker: PhantomData,
        })?
        else {
            return Err(DeError::invalid_length(0, &COMPACT_GATE_EXPECTED));
        };
        let Some(root): Option<u32> = seq.next_element()? else {
            return Err(DeError::invalid_length(1, &COMPACT_GATE_EXPECTED));
        };
        if seq.next_element::<IgnoredAny>()?.is_some() {
            return Err(DeError::invalid_length(3, &COMPACT_GATE_EXPECTED));
        }
        Ok(RawCompactGate { nodes, root })
    }

    fn visit_map<Map>(self, mut map: Map) -> Result<Self::Value, Map::Error>
    where
        Map: MapAccess<'de>,
    {
        let limits: ValidationLimits = self.limits;
        let mut nodes: Option<Vec<GateNode<P>>> = None;
        let mut root: Option<u32> = None;
        while let Some(field) = map.next_key::<CompactGateField>()? {
            match field {
                CompactGateField::Nodes => {
                    if nodes.is_some() {
                        return Err(DeError::duplicate_field("nodes"));
                    }
                    let parsed: Vec<GateNode<P>> = map.next_value_seed(CompactNodesSeed {
                        limits,
                        limit_error: self.limit_error,
                        _marker: PhantomData,
                    })?;
                    nodes = Some(parsed);
                }
                CompactGateField::Root => {
                    if root.is_some() {
                        return Err(DeError::duplicate_field("root"));
                    }
                    root = Some(map.next_value()?);
                }
            }
        }
        let Some(final_nodes): Option<Vec<GateNode<P>>> = nodes else {
            return Err(DeError::missing_field("nodes"));
        };
        let Some(final_root): Option<u32> = root else {
            return Err(DeError::missing_field("root"));
        };
        Ok(RawCompactGate { nodes: final_nodes, root: final_root })
    }
}

#[cfg(feature = "alloc")]
enum CompactRuleField {
    GateRoot,
    Outcome,
}

#[cfg(feature = "alloc")]
impl<'de> Deserialize<'de> for CompactRuleField {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_identifier(CompactRuleFieldVisitor)
    }
}

#[cfg(feature = "alloc")]
struct CompactRuleFieldVisitor;

#[cfg(feature = "alloc")]
impl Visitor<'_> for CompactRuleFieldVisitor {
    type Value = CompactRuleField;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("`gate_root` or `outcome`")
    }

    fn visit_str<ErrType>(self, value: &str) -> Result<Self::Value, ErrType>
    where
        ErrType: DeError,
    {
        match value {
            "gate_root" => Ok(CompactRuleField::GateRoot),
            "outcome" => Ok(CompactRuleField::Outcome),
            other => Err(ErrType::unknown_field(other, COMPACT_RULE_FIELDS)),
        }
    }
}

#[cfg(feature = "alloc")]
struct CompactRuleOwned<O>(PolicyRule<O>);

#[cfg(feature = "alloc")]
impl<'de, O> Deserialize<'de> for CompactRuleOwned<O>
where
    O: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_struct(
            "PolicyRule",
            COMPACT_RULE_FIELDS,
            CompactRuleVisitor::<O>(PhantomData),
        )
    }
}

#[cfg(feature = "alloc")]
struct CompactRuleVisitor<O>(PhantomData<fn() -> O>);

#[cfg(feature = "alloc")]
impl<'de, O> Visitor<'de> for CompactRuleVisitor<O>
where
    O: Deserialize<'de>,
{
    type Value = CompactRuleOwned<O>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("policy rule with `gate_root` and `outcome`")
    }

    fn visit_seq<Seq>(self, mut seq: Seq) -> Result<Self::Value, Seq::Error>
    where
        Seq: SeqAccess<'de>,
    {
        let Some(gate_root): Option<u32> = seq.next_element()? else {
            return Err(DeError::invalid_length(0, &self));
        };
        let Some(outcome): Option<O> = seq.next_element()? else {
            return Err(DeError::invalid_length(1, &self));
        };
        if seq.next_element::<IgnoredAny>()?.is_some() {
            return Err(DeError::invalid_length(3, &self));
        }
        Ok(CompactRuleOwned(PolicyRule::new(
            NodeIndex::new(gate_root),
            outcome,
        )))
    }

    fn visit_map<Map>(self, mut map: Map) -> Result<Self::Value, Map::Error>
    where
        Map: MapAccess<'de>,
    {
        let mut gate_root: Option<u32> = None;
        let mut outcome: Option<O> = None;
        while let Some(field) = map.next_key::<CompactRuleField>()? {
            match field {
                CompactRuleField::GateRoot => {
                    if gate_root.is_some() {
                        return Err(DeError::duplicate_field("gate_root"));
                    }
                    gate_root = Some(map.next_value()?);
                }
                CompactRuleField::Outcome => {
                    if outcome.is_some() {
                        return Err(DeError::duplicate_field("outcome"));
                    }
                    outcome = Some(map.next_value()?);
                }
            }
        }
        let Some(final_root): Option<u32> = gate_root else {
            return Err(DeError::missing_field("gate_root"));
        };
        let Some(final_outcome): Option<O> = outcome else {
            return Err(DeError::missing_field("outcome"));
        };
        Ok(CompactRuleOwned(PolicyRule::new(
            NodeIndex::new(final_root),
            final_outcome,
        )))
    }
}

#[cfg(feature = "alloc")]
struct CompactRulesSeed<'err, O> {
    limits: ValidationLimits,
    limit_error: &'err mut Option<GateError>,
    _marker: PhantomData<fn() -> O>,
}

#[cfg(feature = "alloc")]
impl<'de, O> DeserializeSeed<'de> for CompactRulesSeed<'_, O>
where
    O: Deserialize<'de>,
{
    type Value = Vec<PolicyRule<O>>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(CompactRulesVisitor::<O> {
            limits: self.limits,
            limit_error: self.limit_error,
            _marker: PhantomData,
        })
    }
}

#[cfg(feature = "alloc")]
struct CompactRulesVisitor<'err, O> {
    limits: ValidationLimits,
    limit_error: &'err mut Option<GateError>,
    _marker: PhantomData<fn() -> O>,
}

#[cfg(feature = "alloc")]
impl<'de, O> Visitor<'de> for CompactRulesVisitor<'_, O>
where
    O: Deserialize<'de>,
{
    type Value = Vec<PolicyRule<O>>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a sequence of compact policy rules")
    }

    fn visit_seq<Seq>(self, mut seq: Seq) -> Result<Self::Value, Seq::Error>
    where
        Seq: SeqAccess<'de>,
    {
        let max_rules_usize: usize = usize::try_from(self.limits.max_rules).unwrap_or(usize::MAX);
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
                    let gate_error: GateError =
                        GateError::RuleLimitExceeded { count, max_rules: self.limits.max_rules };
                    *self.limit_error = Some(gate_error);
                    return Err(DeError::custom(gate_error));
                }
                break;
            }
            let Some(owned): Option<CompactRuleOwned<O>> = seq.next_element()? else {
                break;
            };
            rules.push(owned.0);
        }
        Ok(rules)
    }
}

#[cfg(feature = "alloc")]
enum CompactPolicyField {
    Nodes,
    Rules,
    Fallback,
}

#[cfg(feature = "alloc")]
impl<'de> Deserialize<'de> for CompactPolicyField {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_identifier(CompactPolicyFieldVisitor)
    }
}

#[cfg(feature = "alloc")]
struct CompactPolicyFieldVisitor;

#[cfg(feature = "alloc")]
impl Visitor<'_> for CompactPolicyFieldVisitor {
    type Value = CompactPolicyField;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("`nodes`, `rules`, or `fallback`")
    }

    fn visit_str<ErrType>(self, value: &str) -> Result<Self::Value, ErrType>
    where
        ErrType: DeError,
    {
        match value {
            "nodes" => Ok(CompactPolicyField::Nodes),
            "rules" => Ok(CompactPolicyField::Rules),
            "fallback" => Ok(CompactPolicyField::Fallback),
            other => Err(ErrType::unknown_field(other, COMPACT_POLICY_FIELDS)),
        }
    }
}

#[cfg(feature = "alloc")]
struct RawCompactPolicy<P, O> {
    nodes: Vec<GateNode<P>>,
    rules: Vec<PolicyRule<O>>,
    fallback: O,
}

#[cfg(feature = "alloc")]
struct RawCompactPolicyVisitor<'err, P, O> {
    limits: ValidationLimits,
    limit_error: &'err mut Option<GateError>,
    _marker: PhantomData<fn() -> (P, O)>,
}

#[cfg(feature = "alloc")]
impl<'de, P, O> Visitor<'de> for RawCompactPolicyVisitor<'_, P, O>
where
    P: Deserialize<'de>,
    O: Deserialize<'de>,
{
    type Value = RawCompactPolicy<P, O>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(COMPACT_POLICY_EXPECTED)
    }

    fn visit_seq<Seq>(self, mut seq: Seq) -> Result<Self::Value, Seq::Error>
    where
        Seq: SeqAccess<'de>,
    {
        let limits: ValidationLimits = self.limits;
        let Some(nodes): Option<Vec<GateNode<P>>> = seq.next_element_seed(CompactNodesSeed {
            limits,
            limit_error: self.limit_error,
            _marker: PhantomData,
        })?
        else {
            return Err(DeError::invalid_length(0, &COMPACT_POLICY_EXPECTED));
        };
        let Some(rules): Option<Vec<PolicyRule<O>>> = seq.next_element_seed(CompactRulesSeed {
            limits,
            limit_error: self.limit_error,
            _marker: PhantomData,
        })?
        else {
            return Err(DeError::invalid_length(1, &COMPACT_POLICY_EXPECTED));
        };
        let Some(fallback): Option<O> = seq.next_element()? else {
            return Err(DeError::invalid_length(2, &COMPACT_POLICY_EXPECTED));
        };
        if seq.next_element::<IgnoredAny>()?.is_some() {
            return Err(DeError::invalid_length(4, &COMPACT_POLICY_EXPECTED));
        }
        Ok(RawCompactPolicy { nodes, rules, fallback })
    }

    fn visit_map<Map>(self, mut map: Map) -> Result<Self::Value, Map::Error>
    where
        Map: MapAccess<'de>,
    {
        let limits: ValidationLimits = self.limits;
        let mut nodes: Option<Vec<GateNode<P>>> = None;
        let mut rules: Option<Vec<PolicyRule<O>>> = None;
        let mut fallback: Option<O> = None;
        while let Some(field) = map.next_key::<CompactPolicyField>()? {
            match field {
                CompactPolicyField::Nodes => {
                    if nodes.is_some() {
                        return Err(DeError::duplicate_field("nodes"));
                    }
                    let parsed: Vec<GateNode<P>> = map.next_value_seed(CompactNodesSeed {
                        limits,
                        limit_error: self.limit_error,
                        _marker: PhantomData,
                    })?;
                    nodes = Some(parsed);
                }
                CompactPolicyField::Rules => {
                    if rules.is_some() {
                        return Err(DeError::duplicate_field("rules"));
                    }
                    let parsed: Vec<PolicyRule<O>> = map.next_value_seed(CompactRulesSeed {
                        limits,
                        limit_error: self.limit_error,
                        _marker: PhantomData,
                    })?;
                    rules = Some(parsed);
                }
                CompactPolicyField::Fallback => {
                    if fallback.is_some() {
                        return Err(DeError::duplicate_field("fallback"));
                    }
                    fallback = Some(map.next_value()?);
                }
            }
        }
        extract_raw_compact_policy(nodes, rules, fallback)
    }
}

#[cfg(feature = "alloc")]
fn extract_raw_compact_policy<P, O, ErrType>(
    nodes: Option<Vec<GateNode<P>>>,
    rules: Option<Vec<PolicyRule<O>>>,
    fallback: Option<O>,
) -> Result<RawCompactPolicy<P, O>, ErrType>
where
    ErrType: DeError,
{
    let Some(final_nodes): Option<Vec<GateNode<P>>> = nodes else {
        return Err(DeError::missing_field("nodes"));
    };
    let Some(final_rules): Option<Vec<PolicyRule<O>>> = rules else {
        return Err(DeError::missing_field("rules"));
    };
    let Some(final_fallback): Option<O> = fallback else {
        return Err(DeError::missing_field("fallback"));
    };
    Ok(RawCompactPolicy { nodes: final_nodes, rules: final_rules, fallback: final_fallback })
}

/// Decodes and validates a compact [`OwnedGate`] from `deserializer`, preserving typed validation errors.
///
/// # Parameters
///
/// - `deserializer`: any `serde` [`Deserializer`] producing the compact gate wire format.
/// - `limits`: structural depth and node-count bounds enforced during deserialization and validation.
///
/// # Returns
///
/// A validated [`OwnedGate`] decoded under `limits`.
///
/// # Errors
///
/// Returns [`CompactDecodeError::Deserialize`] on wire syntax errors, or
/// [`CompactDecodeError::Validation`] on structural or limit violations.
#[cfg(feature = "alloc")]
pub fn decode_compact_gate_with_limits<'de, D, P>(
    deserializer: D,
    limits: ValidationLimits,
) -> Result<OwnedGate<P>, CompactDecodeError<D::Error>>
where
    D: Deserializer<'de>,
    P: Deserialize<'de>,
{
    let mut limit_error: Option<GateError> = None;
    let raw_result: Result<RawCompactGate<P>, D::Error> = deserializer.deserialize_struct(
        "CompactGate",
        COMPACT_GATE_FIELDS,
        RawCompactGateVisitor::<P> { limits, limit_error: &mut limit_error, _marker: PhantomData },
    );
    let raw: RawCompactGate<P> = match raw_result {
        Ok(parsed) => parsed,
        Err(error) => {
            if let Some(gate_error) = limit_error {
                return Err(CompactDecodeError::Validation(gate_error));
            }
            return Err(CompactDecodeError::Deserialize(error));
        }
    };
    OwnedGate::from_parts(raw.nodes, NodeIndex::new(raw.root), limits)
        .map_err(CompactDecodeError::Validation)
}

/// Decodes and validates a compact [`OwnedPolicy`] from `deserializer`, preserving typed validation errors.
///
/// # Parameters
///
/// - `deserializer`: any `serde` [`Deserializer`] producing the compact policy wire format.
/// - `limits`: structural depth, node-count, and rule-count bounds enforced during deserialization and validation.
///
/// # Returns
///
/// A validated [`OwnedPolicy`] decoded under `limits`.
///
/// # Errors
///
/// Returns [`CompactDecodeError::Deserialize`] on wire syntax errors, or
/// [`CompactDecodeError::Validation`] on structural or limit violations.
#[cfg(feature = "alloc")]
pub fn decode_compact_policy_with_limits<'de, D, P, O>(
    deserializer: D,
    limits: ValidationLimits,
) -> Result<OwnedPolicy<P, O>, CompactDecodeError<D::Error>>
where
    D: Deserializer<'de>,
    P: Deserialize<'de>,
    O: Deserialize<'de>,
{
    let mut limit_error: Option<GateError> = None;
    let raw_result: Result<RawCompactPolicy<P, O>, D::Error> = deserializer.deserialize_struct(
        "CompactPolicy",
        COMPACT_POLICY_FIELDS,
        RawCompactPolicyVisitor::<P, O> {
            limits,
            limit_error: &mut limit_error,
            _marker: PhantomData,
        },
    );
    let raw: RawCompactPolicy<P, O> = match raw_result {
        Ok(parsed) => parsed,
        Err(error) => {
            if let Some(gate_error) = limit_error {
                return Err(CompactDecodeError::Validation(gate_error));
            }
            return Err(CompactDecodeError::Deserialize(error));
        }
    };
    OwnedPolicy::from_parts(raw.nodes, raw.rules, raw.fallback, limits)
        .map_err(CompactDecodeError::Validation)
}

/// Deserializes a compact [`OwnedGate`] from `deserializer` while enforcing explicit `limits`.
///
/// # Parameters
///
/// - `deserializer`: any `serde` [`Deserializer`] producing the compact gate wire format.
/// - `limits`: structural depth and node-count bounds enforced during deserialization.
///
/// # Returns
///
/// A validated [`OwnedGate`] decoded under `limits`.
///
/// # Errors
///
/// Returns `D::Error` if decoding fails or `limits` are violated.
#[cfg(feature = "alloc")]
pub fn deserialize_compact_gate_with_limits<'de, P, D>(
    deserializer: D,
    limits: ValidationLimits,
) -> Result<OwnedGate<P>, D::Error>
where
    P: Deserialize<'de>,
    D: Deserializer<'de>,
{
    match decode_compact_gate_with_limits(deserializer, limits) {
        Ok(gate) => Ok(gate),
        Err(CompactDecodeError::Deserialize(error)) => Err(error),
        Err(CompactDecodeError::Validation(gate_error)) => Err(DeError::custom(gate_error)),
    }
}

/// Deserializes a compact [`OwnedPolicy`] from `deserializer` while enforcing explicit `limits`.
///
/// # Parameters
///
/// - `deserializer`: any `serde` [`Deserializer`] producing the compact policy wire format.
/// - `limits`: structural depth, node-count, and rule-count bounds enforced during deserialization.
///
/// # Returns
///
/// A validated [`OwnedPolicy`] decoded under `limits`.
///
/// # Errors
///
/// Returns `D::Error` if decoding fails or `limits` are violated.
#[cfg(feature = "alloc")]
pub fn deserialize_compact_policy_with_limits<'de, P, O, D>(
    deserializer: D,
    limits: ValidationLimits,
) -> Result<OwnedPolicy<P, O>, D::Error>
where
    P: Deserialize<'de>,
    O: Deserialize<'de>,
    D: Deserializer<'de>,
{
    match decode_compact_policy_with_limits(deserializer, limits) {
        Ok(policy) => Ok(policy),
        Err(CompactDecodeError::Deserialize(error)) => Err(error),
        Err(CompactDecodeError::Validation(gate_error)) => Err(DeError::custom(gate_error)),
    }
}
