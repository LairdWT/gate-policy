//! Zero-dependency Rust source emitter lowering [`Gate`] and [`Policy`] arenas to native expressions.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::arena::Gate;
use crate::models::{DEFAULT_MAX_CODEGEN_BYTES, GateError, GateNode, NodeIndex};
use crate::policy::{Policy, PolicyRule};

/// Emits a valid Rust boolean expression for one symbolic leaf `P` during code generation.
pub trait GateCodegenLeaf {
    /// Writes a parenthesized or atomic Rust boolean expression for this leaf into `output`.
    ///
    /// # Parameters
    ///
    /// - `input_ident`: identifier name of the consumer context argument in generated code.
    /// - `output`: formatting sink receiving the generated Rust expression.
    ///
    /// # Errors
    ///
    /// Returns [`fmt::Error`] if writing to `output` fails.
    fn emit_expr(&self, input_ident: &str, output: &mut String) -> fmt::Result;
}

/// Emits a valid Rust outcome expression for one policy outcome `O` during code generation.
pub trait PolicyCodegenOutcome {
    /// Writes the Rust expression constructing or naming this outcome into `output`.
    ///
    /// # Parameters
    ///
    /// - `output`: formatting sink receiving the generated Rust outcome expression.
    ///
    /// # Errors
    ///
    /// Returns [`fmt::Error`] if writing to `output` fails.
    fn emit_outcome(&self, output: &mut String) -> fmt::Result;
}

/// Configuration controlling Rust source emission for [`Gate`] and [`Policy`] arenas.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CodegenConfig {
    /// Maximum permitted byte length of the emitted Rust source string.
    pub max_bytes: usize,
    /// Visibility qualifier emitted before `fn` in generated policy functions (e.g. `"pub"` or `""`).
    pub visibility: &'static str,
    /// When `true`, hoists all shared compound DAG nodes eagerly at entry, even across short-circuiting branches.
    ///
    /// Defaults to `false`, which hoists only nodes on the unconditional entry evaluation spine so
    /// strict left-to-right short-circuiting and policy rule ordering are preserved.
    pub hoist_shared_eagerly: bool,
}

impl CodegenConfig {
    /// Default codegen configuration (`max_bytes = DEFAULT_MAX_CODEGEN_BYTES`, `visibility = "pub"`, `hoist_shared_eagerly = false`).
    pub const DEFAULT: Self = Self {
        max_bytes: DEFAULT_MAX_CODEGEN_BYTES,
        visibility: "pub",
        hoist_shared_eagerly: false,
    };

    /// Creates a new [`CodegenConfig`] initialized to [`CodegenConfig::DEFAULT`].
    ///
    /// # Returns
    ///
    /// The default [`CodegenConfig`] value.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::DEFAULT
    }

    /// Returns a copy of this configuration with an explicit maximum emitted byte budget.
    ///
    /// # Parameters
    ///
    /// - `max_bytes`: maximum permitted byte length of generated source output.
    ///
    /// # Returns
    ///
    /// A [`CodegenConfig`] value using `max_bytes`.
    #[inline]
    #[must_use]
    pub const fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Returns a copy of this configuration with an explicit Rust function visibility qualifier.
    ///
    /// # Parameters
    ///
    /// - `visibility`: visibility prefix such as `"pub"`, `"pub(crate)"`, or `""` for private.
    ///
    /// # Returns
    ///
    /// A [`CodegenConfig`] value using `visibility`.
    #[inline]
    #[must_use]
    pub const fn with_visibility(mut self, visibility: &'static str) -> Self {
        self.visibility = visibility;
        self
    }

    /// Returns a copy of this configuration controlling eager hoisting of shared compound nodes.
    ///
    /// # Parameters
    ///
    /// - `hoist`: when `true`, hoist all shared compound nodes eagerly; when `false`, hoist only
    ///   unconditionally evaluated entry-spine nodes to preserve strict short-circuiting.
    ///
    /// # Returns
    ///
    /// A [`CodegenConfig`] value with `hoist_shared_eagerly` set to `hoist`.
    #[inline]
    #[must_use]
    pub const fn with_eager_hoisting(mut self, hoist: bool) -> Self {
        self.hoist_shared_eagerly = hoist;
        self
    }
}

impl Default for CodegenConfig {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Reachability flags, unconditional entry-spine flags, and incoming-edge counts for a node slice prefix.
struct ReachabilityInfo {
    /// Whether each node in `0..limit_len` is reachable from at least one root.
    reachable: Vec<bool>,
    /// Whether each node in `0..limit_len` is unconditionally evaluated on entry before any short-circuit.
    unconditional: Vec<bool>,
    /// Incoming edge count (root uses plus reachable parent child references) per node.
    in_degree: Vec<u32>,
}

/// Active output byte count and configured byte limit for bounded code generation.
#[derive(Clone, Copy)]
struct CodegenBudget {
    /// Bytes already written to the outer output buffer.
    output_bytes: usize,
    /// Maximum permitted byte length of the final emitted source.
    max_bytes: usize,
}

/// Metadata describing the generated Rust signature of a lowered policy function.
struct PolicySignature<'a> {
    /// Visibility qualifier emitted before `fn` (trimmed; empty for private).
    visibility: &'a str,
    /// Identifier of the emitted Rust function.
    fn_name: &'a str,
    /// Identifier of the context parameter.
    input_ident: &'a str,
    /// Rust type spelling of the context parameter.
    input_type: &'a str,
    /// Rust return type spelling of the emitted function.
    outcome_type: &'a str,
    /// Whether the context parameter is unused and should carry a leading `_`.
    unused_input: bool,
}

/// Formatting mode for shared `let gate_node_{idx}: bool = ...;` bindings.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BindingStyle {
    /// Omit binding emissions when no reachable compound node is shared.
    None,
    /// Emit inline bindings inside a block expression (`{ let ...; <root> }`).
    Inline,
    /// Emit indented statement bindings at the top of a generated function body.
    FunctionBody,
}

/// Operator delimiters for one binary gate node.
#[derive(Clone, Copy)]
struct BinaryTemplate {
    /// Opening delimiter before the left operand.
    prefix: &'static str,
    /// Operator token between left and right operands.
    infix: &'static str,
    /// Closing delimiter after the right operand.
    suffix: &'static str,
}

impl BinaryTemplate {
    /// Creates an operator delimiter template.
    const fn new(prefix: &'static str, infix: &'static str, suffix: &'static str) -> Self {
        Self { prefix, infix, suffix }
    }
}

/// Scanner state while verifying whether outer parentheses enclose one full expression.
struct ParenScanState {
    /// Current open-parenthesis nesting depth.
    depth: usize,
    /// Whether the scanner is inside a double-quoted string literal.
    in_string: bool,
    /// Whether the next byte in a string literal is backslash-escaped.
    escaped: bool,
}

/// Lowers a validated [`Gate`] iteratively into a deterministic Rust boolean expression string
/// using [`CodegenConfig::DEFAULT`].
///
/// # Parameters
///
/// - `gate`: validated gate arena to lower.
/// - `input_ident`: parameter name passed to [`GateCodegenLeaf::emit_expr`].
///
/// # Returns
///
/// `Ok(String)` containing a valid Rust boolean expression preserving strict short-circuiting.
///
/// # Errors
///
/// Returns [`GateError`] if arena validation invariants, formatting, or byte limits fail.
pub fn emit_gate_expr<P, Storage>(
    gate: &Gate<P, Storage>,
    input_ident: &str,
) -> Result<String, GateError>
where
    P: GateCodegenLeaf,
    Storage: AsRef<[GateNode<P>]>,
{
    emit_gate_expr_with_config(gate, input_ident, CodegenConfig::DEFAULT)
}

/// Lowers a validated [`Gate`] iteratively into a deterministic Rust boolean expression string
/// using an explicit [`CodegenConfig`].
///
/// # Parameters
///
/// - `gate`: validated gate arena to lower.
/// - `input_ident`: parameter name passed to [`GateCodegenLeaf::emit_expr`].
/// - `config`: codegen limits and shared-node hoisting configuration.
///
/// # Returns
///
/// `Ok(String)` containing a valid Rust boolean expression bounded by `config.max_bytes`.
///
/// # Errors
///
/// Returns [`GateError`] if arena validation invariants, formatting, or `config.max_bytes` fail.
pub fn emit_gate_expr_with_config<P, Storage>(
    gate: &Gate<P, Storage>,
    input_ident: &str,
    config: CodegenConfig,
) -> Result<String, GateError>
where
    P: GateCodegenLeaf,
    Storage: AsRef<[GateNode<P>]>,
{
    let nodes: &[GateNode<P>] = gate.nodes();
    if nodes.is_empty() {
        return Err(GateError::EmptyArena);
    }

    let root_raw: u32 = gate.root().get();
    let limit_len: usize = checked_prefix_len(nodes.len(), root_raw)?;
    let info: ReachabilityInfo = compute_gate_reachability(nodes, gate.root(), limit_len)?;
    let has_bindings: bool = has_any_hoisted_node(nodes, &info, config.hoist_shared_eagerly)?;
    let mut output: String = String::new();
    let binding_style: BindingStyle = if has_bindings {
        append_bounded_str(&mut output, "{ ", config.max_bytes)?;
        BindingStyle::Inline
    } else {
        BindingStyle::None
    };

    let mut rendered: Vec<Option<String>> = render_reachable_nodes(
        nodes,
        limit_len,
        &info,
        input_ident,
        &mut output,
        binding_style,
        config,
    )?;
    let root_index: usize = usize_from_u32(root_raw)?;
    let root_slot: &mut Option<String> =
        rendered.get_mut(root_index).ok_or(GateError::EmptyArena)?;
    let root_expr: String = root_slot.take().ok_or(GateError::InternalInvariant)?;
    if !has_bindings {
        return Ok(root_expr);
    }

    let root_body: &str = strip_one_outer_paren_pair(root_expr.as_str());
    append_bounded_str(&mut output, root_body, config.max_bytes)?;
    append_bounded_str(&mut output, " }", config.max_bytes)?;
    Ok(output)
}

/// Lowers a validated [`Policy`] iteratively into a complete Rust selection function
/// using [`CodegenConfig::DEFAULT`].
///
/// # Parameters
///
/// - `policy`: validated policy table to lower.
/// - `fn_name`: identifier of the emitted Rust function.
/// - `input_ident`: identifier of the context parameter.
/// - `input_type`: Rust type spelling of the context parameter.
/// - `outcome_type`: Rust return type spelling of the emitted function.
///
/// # Returns
///
/// `Ok(String)` containing a formatted Rust function using flat early returns and explicit fallback.
///
/// # Errors
///
/// Returns [`GateError`] if lowering any rule gate, formatting, or byte limits fail.
pub fn emit_policy_fn<P, O, NodeStorage, RuleStorage>(
    policy: &Policy<P, O, NodeStorage, RuleStorage>,
    fn_name: &str,
    input_ident: &str,
    input_type: &str,
    outcome_type: &str,
) -> Result<String, GateError>
where
    P: GateCodegenLeaf,
    O: PolicyCodegenOutcome,
    NodeStorage: AsRef<[GateNode<P>]>,
    RuleStorage: AsRef<[PolicyRule<O>]>,
{
    emit_policy_fn_with_config(
        policy,
        fn_name,
        input_ident,
        input_type,
        outcome_type,
        CodegenConfig::DEFAULT,
    )
}

/// Lowers a validated [`Policy`] iteratively into a complete Rust selection function
/// using an explicit [`CodegenConfig`].
///
/// # Parameters
///
/// - `policy`: validated policy table to lower.
/// - `fn_name`: identifier of the emitted Rust function.
/// - `input_ident`: identifier of the context parameter.
/// - `input_type`: Rust type spelling of the context parameter.
/// - `outcome_type`: Rust return type spelling of the emitted function.
/// - `config`: codegen limits, function visibility, and shared-node hoisting configuration.
///
/// # Returns
///
/// `Ok(String)` containing a formatted Rust function bounded by `config.max_bytes`.
///
/// # Errors
///
/// Returns [`GateError`] if lowering any rule gate, formatting, or `config.max_bytes` fail.
pub fn emit_policy_fn_with_config<P, O, NodeStorage, RuleStorage>(
    policy: &Policy<P, O, NodeStorage, RuleStorage>,
    fn_name: &str,
    input_ident: &str,
    input_type: &str,
    outcome_type: &str,
    config: CodegenConfig,
) -> Result<String, GateError>
where
    P: GateCodegenLeaf,
    O: PolicyCodegenOutcome,
    NodeStorage: AsRef<[GateNode<P>]>,
    RuleStorage: AsRef<[PolicyRule<O>]>,
{
    let nodes: &[GateNode<P>] = policy.nodes();
    let rules: &[PolicyRule<O>] = policy.rules();
    let mut output: String = String::new();

    if rules.is_empty() {
        let signature: PolicySignature<'_> = PolicySignature {
            visibility: config.visibility,
            fn_name,
            input_ident,
            input_type,
            outcome_type,
            unused_input: true,
        };
        append_fn_signature(&mut output, &signature, config.max_bytes)?;
        append_policy_fallback(&mut output, policy.fallback(), config.max_bytes)?;
        return Ok(output);
    }
    if nodes.is_empty() {
        return Err(GateError::EmptyArena);
    }

    let limit_len: usize = policy_prefix_len(nodes.len(), rules)?;
    let info: ReachabilityInfo = compute_policy_reachability(nodes, rules, limit_len)?;
    let has_reachable_leaf: bool = has_any_reachable_leaf(nodes, &info)?;
    let signature: PolicySignature<'_> = PolicySignature {
        visibility: config.visibility,
        fn_name,
        input_ident,
        input_type,
        outcome_type,
        unused_input: !has_reachable_leaf,
    };
    append_fn_signature(&mut output, &signature, config.max_bytes)?;

    let rendered: Vec<Option<String>> = render_reachable_nodes(
        nodes,
        limit_len,
        &info,
        input_ident,
        &mut output,
        BindingStyle::FunctionBody,
        config,
    )?;

    for rule in rules {
        append_policy_rule(&mut output, rule, &rendered, config.max_bytes)?;
    }

    append_policy_fallback(&mut output, policy.fallback(), config.max_bytes)?;
    Ok(output)
}

/// Validates `root_raw` against `node_count` and returns the inclusive prefix length.
fn checked_prefix_len(node_count: usize, root_raw: u32) -> Result<usize, GateError> {
    let node_count_u32: u32 = u32_from_usize(node_count)?;
    let root_index: usize = usize_from_u32(root_raw)?;
    if root_index >= node_count {
        return Err(GateError::InvalidRootIndex {
            root_index: root_raw,
            node_count: node_count_u32,
        });
    }

    match root_index.checked_add(1) {
        Some(len) => Ok(len),
        None => Err(GateError::CountOverflow),
    }
}

/// Validates every rule root against `node_count` and returns the inclusive prefix length.
fn policy_prefix_len<Outcome>(
    node_count: usize,
    rules: &[PolicyRule<Outcome>],
) -> Result<usize, GateError> {
    let mut max_root_raw: u32 = 0;
    for rule in rules {
        let root_raw: u32 = rule.gate_root.get();
        let _prefix_len: usize = checked_prefix_len(node_count, root_raw)?;
        if root_raw > max_root_raw {
            max_root_raw = root_raw;
        }
    }
    checked_prefix_len(node_count, max_root_raw)
}

/// Allocates zeroed reachability, unconditional-spine, and in-degree tables of length `limit_len`.
fn init_reachability(limit_len: usize) -> ReachabilityInfo {
    let mut reachable: Vec<bool> = Vec::new();
    reachable.resize(limit_len, false);
    let mut unconditional: Vec<bool> = Vec::new();
    unconditional.resize(limit_len, false);
    let in_degree: Vec<u32> = alloc::vec![0_u32; limit_len];
    ReachabilityInfo { reachable, unconditional, in_degree }
}

/// Computes reachability, unconditional entry-spine flags, and exact in-degrees from a single gate root.
fn compute_gate_reachability<Leaf>(
    nodes: &[GateNode<Leaf>],
    root: NodeIndex,
    limit_len: usize,
) -> Result<ReachabilityInfo, GateError> {
    let mut info: ReachabilityInfo = init_reachability(limit_len);
    let mut stack: Vec<NodeIndex> = Vec::new();
    record_incoming_edge(
        root,
        limit_len,
        &mut info.reachable,
        &mut info.in_degree,
        &mut stack,
        None,
    )?;
    propagate_reachability(nodes, &mut info, &mut stack)?;
    mark_left_spine(nodes, root, &mut info.unconditional)?;
    Ok(info)
}

/// Computes reachability, unconditional entry-spine flags, and exact in-degrees across all policy rule roots.
fn compute_policy_reachability<Leaf, Outcome>(
    nodes: &[GateNode<Leaf>],
    rules: &[PolicyRule<Outcome>],
    limit_len: usize,
) -> Result<ReachabilityInfo, GateError> {
    let mut info: ReachabilityInfo = init_reachability(limit_len);
    let mut stack: Vec<NodeIndex> = Vec::new();
    for rule in rules {
        record_incoming_edge(
            rule.gate_root,
            limit_len,
            &mut info.reachable,
            &mut info.in_degree,
            &mut stack,
            None,
        )?;
    }
    propagate_reachability(nodes, &mut info, &mut stack)?;
    if let Some(first_rule) = rules.first() {
        mark_left_spine(nodes, first_rule.gate_root, &mut info.unconditional)?;
    }
    Ok(info)
}

/// Iteratively marks nodes along the strict left-evaluation spine from `root` as unconditionally evaluated.
fn mark_left_spine<Leaf>(
    nodes: &[GateNode<Leaf>],
    root: NodeIndex,
    unconditional: &mut [bool],
) -> Result<(), GateError> {
    let mut current: Option<NodeIndex> = Some(root);
    while let Some(node_index) = current {
        let index_usize: usize = usize_from_u32(node_index.get())?;
        let flag_slot: &mut bool = unconditional
            .get_mut(index_usize)
            .ok_or(GateError::CountOverflow)?;
        if *flag_slot {
            break;
        }
        *flag_slot = true;
        let node: &GateNode<Leaf> = nodes.get(index_usize).ok_or(GateError::CountOverflow)?;
        current = match node {
            GateNode::True | GateNode::False | GateNode::Leaf(_) => None,
            GateNode::Not(child) => Some(*child),
            GateNode::And(left, _right)
            | GateNode::Or(left, _right)
            | GateNode::Xor(left, _right)
            | GateNode::Nand(left, _right)
            | GateNode::Nor(left, _right)
            | GateNode::Implies(left, _right)
            | GateNode::Xnor(left, _right) => Some(*left),
        };
    }
    Ok(())
}

/// Validates `target` against `bound_len`, increments `in_degree`, and queues unvisited nodes.
fn record_incoming_edge(
    target: NodeIndex,
    bound_len: usize,
    reachable: &mut [bool],
    in_degree: &mut [u32],
    stack: &mut Vec<NodeIndex>,
    parent_raw: Option<u32>,
) -> Result<(), GateError> {
    let target_raw: u32 = target.get();
    let target_usize: usize = usize_from_u32(target_raw)?;
    if target_usize >= bound_len {
        if let Some(node_index) = parent_raw {
            return Err(GateError::InvalidChildIndex { node_index, child_index: target_raw });
        }
        let node_count: u32 = u32_from_usize(bound_len)?;
        return Err(GateError::InvalidRootIndex { root_index: target_raw, node_count });
    }

    let degree_slot: &mut u32 = in_degree
        .get_mut(target_usize)
        .ok_or(GateError::CountOverflow)?;
    *degree_slot = degree_slot.checked_add(1).ok_or(GateError::CountOverflow)?;
    let flag_slot: &mut bool = reachable
        .get_mut(target_usize)
        .ok_or(GateError::CountOverflow)?;
    if !*flag_slot {
        *flag_slot = true;
        stack.push(target);
    }
    Ok(())
}

/// Records outgoing child edges from `node` at `current_raw` into `info` and `stack`.
fn propagate_node_children<Leaf>(
    node: &GateNode<Leaf>,
    current_raw: u32,
    current_usize: usize,
    info: &mut ReachabilityInfo,
    stack: &mut Vec<NodeIndex>,
) -> Result<(), GateError> {
    match node {
        GateNode::True | GateNode::False | GateNode::Leaf(_) => Ok(()),
        GateNode::Not(child) => record_incoming_edge(
            *child,
            current_usize,
            &mut info.reachable,
            &mut info.in_degree,
            stack,
            Some(current_raw),
        ),
        GateNode::And(left, right)
        | GateNode::Or(left, right)
        | GateNode::Xor(left, right)
        | GateNode::Nand(left, right)
        | GateNode::Nor(left, right)
        | GateNode::Implies(left, right)
        | GateNode::Xnor(left, right) => {
            record_incoming_edge(
                *left,
                current_usize,
                &mut info.reachable,
                &mut info.in_degree,
                stack,
                Some(current_raw),
            )?;
            record_incoming_edge(
                *right,
                current_usize,
                &mut info.reachable,
                &mut info.in_degree,
                stack,
                Some(current_raw),
            )
        }
    }
}

/// Iteratively traverses reachable nodes in `stack`, populating reachability and in-degrees.
fn propagate_reachability<Leaf>(
    nodes: &[GateNode<Leaf>],
    info: &mut ReachabilityInfo,
    stack: &mut Vec<NodeIndex>,
) -> Result<(), GateError> {
    while let Some(current) = stack.pop() {
        let current_raw: u32 = current.get();
        let current_usize: usize = usize_from_u32(current_raw)?;
        let node: &GateNode<Leaf> = nodes.get(current_usize).ok_or(GateError::CountOverflow)?;
        propagate_node_children(node, current_raw, current_usize, info, stack)?;
    }
    Ok(())
}

/// Returns `true` when node at `index_usize` should be hoisted into a `let` binding.
fn should_hoist_node<Leaf>(
    node: &GateNode<Leaf>,
    index_usize: usize,
    info: &ReachabilityInfo,
    hoist_shared_eagerly: bool,
) -> Result<bool, GateError> {
    let is_reachable: bool = *info
        .reachable
        .get(index_usize)
        .ok_or(GateError::CountOverflow)?;
    if !is_reachable || !is_compound_node(node) {
        return Ok(false);
    }
    let degree: u32 = *info
        .in_degree
        .get(index_usize)
        .ok_or(GateError::CountOverflow)?;
    if degree <= 1 {
        return Ok(false);
    }
    if hoist_shared_eagerly {
        return Ok(true);
    }
    let is_unconditional: bool = *info
        .unconditional
        .get(index_usize)
        .ok_or(GateError::CountOverflow)?;
    Ok(is_unconditional)
}

/// Returns `true` if any reachable compound node will be hoisted into a `let` binding.
fn has_any_hoisted_node<Leaf>(
    nodes: &[GateNode<Leaf>],
    info: &ReachabilityInfo,
    hoist_shared_eagerly: bool,
) -> Result<bool, GateError> {
    for (index_usize, node) in nodes.iter().enumerate().take(info.reachable.len()) {
        if should_hoist_node(node, index_usize, info, hoist_shared_eagerly)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Returns `true` if any reachable node in `info` is a [`GateNode::Leaf`].
fn has_any_reachable_leaf<Leaf>(
    nodes: &[GateNode<Leaf>],
    info: &ReachabilityInfo,
) -> Result<bool, GateError> {
    for (index_usize, is_reachable) in info.reachable.iter().enumerate() {
        if !*is_reachable {
            continue;
        }
        let node: &GateNode<Leaf> = nodes.get(index_usize).ok_or(GateError::CountOverflow)?;
        if matches!(node, GateNode::Leaf(_)) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Returns `true` when `node` is a non-leaf, non-constant operator eligible for `let` sharing.
fn is_compound_node<Leaf>(node: &GateNode<Leaf>) -> bool {
    match node {
        GateNode::True | GateNode::False | GateNode::Leaf(_) => false,
        GateNode::Not(_)
        | GateNode::And(_, _)
        | GateNode::Or(_, _)
        | GateNode::Xor(_, _)
        | GateNode::Nand(_, _)
        | GateNode::Nor(_, _)
        | GateNode::Implies(_, _)
        | GateNode::Xnor(_, _) => true,
    }
}

/// Iteratively renders reachable nodes in `0..limit_len` and emits bindings for hoisted nodes.
fn render_reachable_nodes<Leaf>(
    nodes: &[GateNode<Leaf>],
    limit_len: usize,
    info: &ReachabilityInfo,
    input_ident: &str,
    output: &mut String,
    binding_style: BindingStyle,
    config: CodegenConfig,
) -> Result<Vec<Option<String>>, GateError>
where
    Leaf: GateCodegenLeaf,
{
    let prefix_nodes: &[GateNode<Leaf>] = nodes.get(..limit_len).ok_or(GateError::CountOverflow)?;
    let mut rendered: Vec<Option<String>> = Vec::with_capacity(limit_len);

    for (index_usize, node) in prefix_nodes.iter().enumerate() {
        let is_reachable: bool = *info
            .reachable
            .get(index_usize)
            .ok_or(GateError::CountOverflow)?;
        if !is_reachable {
            rendered.push(None);
            continue;
        }

        let node_index_u32: u32 = u32_from_usize(index_usize)?;
        let budget: CodegenBudget =
            CodegenBudget { output_bytes: output.len(), max_bytes: config.max_bytes };
        let node_expr: String =
            render_single_node(nodes, node, node_index_u32, &rendered, input_ident, budget)?;
        let hoist_this_node: bool =
            should_hoist_node(node, index_usize, info, config.hoist_shared_eagerly)?;
        if hoist_this_node {
            let binding_ident: String = emit_shared_binding(
                output,
                node_index_u32,
                node_expr.as_str(),
                binding_style,
                config.max_bytes,
            )?;
            rendered.push(Some(binding_ident));
            continue;
        }

        rendered.push(Some(node_expr));
    }

    Ok(rendered)
}

/// Appends a shared `let gate_node_{idx}: bool = <expr>;` binding and returns its identifier.
fn emit_shared_binding(
    output: &mut String,
    node_index: u32,
    node_expr: &str,
    binding_style: BindingStyle,
    max_bytes: usize,
) -> Result<String, GateError> {
    let prefix: &str = match binding_style {
        BindingStyle::None => return Err(GateError::InternalInvariant),
        BindingStyle::Inline => "let ",
        BindingStyle::FunctionBody => "    let ",
    };
    let suffix: &str = match binding_style {
        BindingStyle::None => return Err(GateError::InternalInvariant),
        BindingStyle::Inline => "; ",
        BindingStyle::FunctionBody => ";\n",
    };

    let mut binding_name: String = String::new();
    if write!(&mut binding_name, "gate_node_{node_index}").is_err() {
        return Err(GateError::CodegenFormat);
    }

    let stripped_expr: &str = strip_one_outer_paren_pair(node_expr);
    append_bounded_str(output, prefix, max_bytes)?;
    append_bounded_str(output, binding_name.as_str(), max_bytes)?;
    append_bounded_str(output, ": bool = ", max_bytes)?;
    append_bounded_str(output, stripped_expr, max_bytes)?;
    append_bounded_str(output, suffix, max_bytes)?;
    Ok(binding_name)
}

/// Renders one [`GateNode`] using previously rendered child expressions in `rendered`.
fn render_single_node<Leaf>(
    nodes: &[GateNode<Leaf>],
    node: &GateNode<Leaf>,
    node_index: u32,
    rendered: &[Option<String>],
    input_ident: &str,
    budget: CodegenBudget,
) -> Result<String, GateError>
where
    Leaf: GateCodegenLeaf,
{
    match node {
        GateNode::True => {
            let _next_bytes: usize =
                check_codegen_budget(budget.output_bytes, 4, budget.max_bytes)?;
            Ok(String::from("true"))
        }
        GateNode::False => {
            let _next_bytes: usize =
                check_codegen_budget(budget.output_bytes, 5, budget.max_bytes)?;
            Ok(String::from("false"))
        }
        GateNode::Leaf(leaf) => {
            let mut leaf_buffer: String = String::new();
            if leaf.emit_expr(input_ident, &mut leaf_buffer).is_err() {
                return Err(GateError::CodegenFormat);
            }
            let _next_bytes: usize =
                check_codegen_budget(budget.output_bytes, leaf_buffer.len(), budget.max_bytes)?;
            Ok(leaf_buffer)
        }
        GateNode::Not(child) => {
            let child_expr: &str = lookup_rendered(rendered, node_index, *child)?;
            let wrap_child: bool = is_leaf_needing_parens(nodes, *child, child_expr)?;
            if wrap_child {
                concat_parts_bounded(budget, &["!(", child_expr, ")"])
            } else {
                concat_parts_bounded(budget, &["!", child_expr])
            }
        }
        GateNode::And(_, _)
        | GateNode::Or(_, _)
        | GateNode::Xor(_, _)
        | GateNode::Nand(_, _)
        | GateNode::Nor(_, _)
        | GateNode::Implies(_, _)
        | GateNode::Xnor(_, _) => render_binary_op_node(nodes, node, node_index, rendered, budget),
    }
}

/// Renders one binary [`GateNode`] variant using its operator template.
fn render_binary_op_node<Leaf>(
    nodes: &[GateNode<Leaf>],
    node: &GateNode<Leaf>,
    node_index: u32,
    rendered: &[Option<String>],
    budget: CodegenBudget,
) -> Result<String, GateError> {
    let (left, right, template): (NodeIndex, NodeIndex, BinaryTemplate) = match node {
        GateNode::And(left, right) => (*left, *right, BinaryTemplate::new("(", " && ", ")")),
        GateNode::Or(left, right) => (*left, *right, BinaryTemplate::new("(", " || ", ")")),
        GateNode::Xor(left, right) => (*left, *right, BinaryTemplate::new("(", " ^ ", ")")),
        GateNode::Nand(left, right) => (*left, *right, BinaryTemplate::new("!(", " && ", ")")),
        GateNode::Nor(left, right) => (*left, *right, BinaryTemplate::new("!(", " || ", ")")),
        GateNode::Implies(left, right) => (*left, *right, BinaryTemplate::new("(!", " || ", ")")),
        GateNode::Xnor(left, right) => (*left, *right, BinaryTemplate::new("(", " == ", ")")),
        GateNode::True | GateNode::False | GateNode::Leaf(_) | GateNode::Not(_) => {
            return Err(GateError::InternalInvariant);
        }
    };
    render_binary_node(nodes, rendered, node_index, left, right, template, budget)
}

/// Resolves a preceding child node's rendered expression from `rendered`.
fn lookup_rendered(
    rendered: &[Option<String>],
    parent_index: u32,
    child: NodeIndex,
) -> Result<&str, GateError> {
    let child_raw: u32 = child.get();
    if child_raw >= parent_index {
        return Err(GateError::InvalidChildIndex {
            node_index: parent_index,
            child_index: child_raw,
        });
    }

    let child_index: usize = usize_from_u32(child_raw)?;
    let slot: &Option<String> = match rendered.get(child_index) {
        Some(found) => found,
        None => {
            return Err(GateError::InvalidChildIndex {
                node_index: parent_index,
                child_index: child_raw,
            });
        }
    };
    match slot {
        Some(expr) => Ok(expr.as_str()),
        None => Err(GateError::InternalInvariant),
    }
}

/// Returns `true` when `child` is a leaf node whose rendered text requires parentheses.
fn is_leaf_needing_parens<Leaf>(
    nodes: &[GateNode<Leaf>],
    child: NodeIndex,
    child_expr: &str,
) -> Result<bool, GateError> {
    let child_index: usize = usize_from_u32(child.get())?;
    let child_node: &GateNode<Leaf> = nodes.get(child_index).ok_or(GateError::CountOverflow)?;
    match child_node {
        GateNode::Leaf(_) => Ok(leaf_needs_parens(child_expr)),
        GateNode::True
        | GateNode::False
        | GateNode::Not(_)
        | GateNode::And(_, _)
        | GateNode::Or(_, _)
        | GateNode::Xor(_, _)
        | GateNode::Nand(_, _)
        | GateNode::Nor(_, _)
        | GateNode::Implies(_, _)
        | GateNode::Xnor(_, _) => Ok(false),
    }
}

/// Returns `true` when a leaf expression contains whitespace or operator characters without outer parens.
fn leaf_needs_parens(leaf_expr: &str) -> bool {
    if has_matching_outer_parens(leaf_expr) {
        return false;
    }
    for character in leaf_expr.chars() {
        if character.is_whitespace() {
            return true;
        }
        let is_operator: bool = matches!(
            character,
            '<' | '>' | '=' | '&' | '|' | '^' | '!' | '+' | '-' | '*' | '/'
        );
        if is_operator {
            return true;
        }
    }
    false
}

/// Resolves both child expressions and formats a parenthesized binary expression.
fn render_binary_node<Leaf>(
    nodes: &[GateNode<Leaf>],
    rendered: &[Option<String>],
    parent_index: u32,
    left: NodeIndex,
    right: NodeIndex,
    template: BinaryTemplate,
    budget: CodegenBudget,
) -> Result<String, GateError> {
    let left_expr: &str = lookup_rendered(rendered, parent_index, left)?;
    let right_expr: &str = lookup_rendered(rendered, parent_index, right)?;
    let wrap_left: bool = is_leaf_needing_parens(nodes, left, left_expr)?;
    let wrap_right: bool = is_leaf_needing_parens(nodes, right, right_expr)?;
    let left_open: &str = if wrap_left {
        "("
    } else {
        ""
    };
    let left_close: &str = if wrap_left {
        ")"
    } else {
        ""
    };
    let right_open: &str = if wrap_right {
        "("
    } else {
        ""
    };
    let right_close: &str = if wrap_right {
        ")"
    } else {
        ""
    };
    concat_parts_bounded(
        budget,
        &[
            template.prefix,
            left_open,
            left_expr,
            left_close,
            template.infix,
            right_open,
            right_expr,
            right_close,
            template.suffix,
        ],
    )
}

/// Returns the byte length of a character literal at `index`, or `None` for lifetimes.
fn char_literal_skip_len(bytes: &[u8], index: usize) -> Option<usize> {
    if bytes.get(index) != Some(&b'\'') {
        return None;
    }
    let next_byte: u8 = *bytes.get(index.checked_add(1)?)?;
    if next_byte == b'\\' {
        if bytes.get(index.checked_add(3)?) == Some(&b'\'') {
            return Some(4);
        }
        return None;
    }
    if next_byte != b'\'' && bytes.get(index.checked_add(2)?) == Some(&b'\'') {
        return Some(3);
    }
    None
}

/// Advances `state` across one token before the final byte, returning `None` if outer parens close early.
fn advance_paren_scan(bytes: &[u8], index: usize, state: &mut ParenScanState) -> Option<usize> {
    let byte: u8 = *bytes.get(index)?;
    if state.in_string {
        if state.escaped {
            state.escaped = false;
            return index.checked_add(1);
        }
        if byte == b'\\' {
            state.escaped = true;
            return index.checked_add(1);
        }
        if byte == b'"' {
            state.in_string = false;
        }
        return index.checked_add(1);
    }

    if byte == b'"' {
        state.in_string = true;
        return index.checked_add(1);
    }
    if let Some(skip_len) = char_literal_skip_len(bytes, index) {
        return index.checked_add(skip_len);
    }
    if byte == b'(' {
        state.depth = state.depth.checked_add(1)?;
        return index.checked_add(1);
    }
    if byte == b')' {
        state.depth = state.depth.checked_sub(1)?;
        if state.depth == 0 {
            return None;
        }
    }
    index.checked_add(1)
}

/// Returns `true` when `expr` is enclosed by one matching outer `(...)` pair.
fn has_matching_outer_parens(expr: &str) -> bool {
    let bytes: &[u8] = expr.as_bytes();
    if bytes.len() < 2 {
        return false;
    }
    if bytes.first() != Some(&b'(') || bytes.last() != Some(&b')') {
        return false;
    }
    let last_index: usize = match bytes.len().checked_sub(1) {
        Some(value) => value,
        None => return false,
    };

    let mut state: ParenScanState = ParenScanState { depth: 0, in_string: false, escaped: false };
    let mut index: usize = 0;
    while index < last_index {
        index = match advance_paren_scan(bytes, index, &mut state) {
            Some(next_index) => next_index,
            None => return false,
        };
    }

    !state.in_string && state.depth == 1
}

/// Strips a single matching outer `(...)` pair from `expr` when present.
fn strip_one_outer_paren_pair(expr: &str) -> &str {
    if !has_matching_outer_parens(expr) {
        return expr;
    }
    let inner_end: usize = match expr.len().checked_sub(1) {
        Some(end) => end,
        None => return expr,
    };
    match expr.get(1..inner_end) {
        Some(inner) => inner,
        None => expr,
    }
}

/// Converts a `u32` index to `usize` without lossy `as` casts.
fn usize_from_u32(raw: u32) -> Result<usize, GateError> {
    match usize::try_from(raw) {
        Ok(converted) => Ok(converted),
        Err(_overflow) => Err(GateError::CountOverflow),
    }
}

/// Converts a `usize` count to `u32` without lossy `as` casts.
fn u32_from_usize(raw: usize) -> Result<u32, GateError> {
    match u32::try_from(raw) {
        Ok(converted) => Ok(converted),
        Err(_overflow) => Err(GateError::CountOverflow),
    }
}

/// Converts a `usize` byte count to `u32`, saturating at `u32::MAX` for error reporting.
fn saturating_u32_from_usize(raw: usize) -> u32 {
    u32::try_from(raw).unwrap_or(u32::MAX)
}

/// Verifies that `base_bytes + additional_bytes` does not exceed `max_bytes`.
fn check_codegen_budget(
    base_bytes: usize,
    additional_bytes: usize,
    max_bytes: usize,
) -> Result<usize, GateError> {
    let max_expanded: u32 = saturating_u32_from_usize(max_bytes);
    let total_bytes: usize = match base_bytes.checked_add(additional_bytes) {
        Some(total) => total,
        None => return Err(GateError::ExpansionLimitExceeded { count: u32::MAX, max_expanded }),
    };
    if total_bytes > max_bytes {
        return Err(GateError::ExpansionLimitExceeded {
            count: saturating_u32_from_usize(total_bytes),
            max_expanded,
        });
    }
    Ok(total_bytes)
}

/// Appends `text` to `output` after verifying the configured `max_bytes` budget.
fn append_bounded_str(output: &mut String, text: &str, max_bytes: usize) -> Result<(), GateError> {
    let _next_len: usize = check_codegen_budget(output.len(), text.len(), max_bytes)?;
    output.push_str(text);
    Ok(())
}

/// Sums byte lengths across `parts` while enforcing `budget.max_bytes`.
fn checked_total_len_bounded(budget: CodegenBudget, parts: &[&str]) -> Result<usize, GateError> {
    let mut parts_len: usize = 0;
    for part in parts {
        parts_len = match parts_len.checked_add(part.len()) {
            Some(next_len) => next_len,
            None => {
                let max_expanded: u32 = saturating_u32_from_usize(budget.max_bytes);
                return Err(GateError::ExpansionLimitExceeded { count: u32::MAX, max_expanded });
            }
        };
        let _next_bytes: usize =
            check_codegen_budget(budget.output_bytes, parts_len, budget.max_bytes)?;
    }
    Ok(parts_len)
}

/// Concatenates `parts` into a single pre-sized [`String`] within `budget.max_bytes`.
fn concat_parts_bounded(budget: CodegenBudget, parts: &[&str]) -> Result<String, GateError> {
    let total_len: usize = checked_total_len_bounded(budget, parts)?;
    let mut output: String = String::with_capacity(total_len);
    for part in parts {
        output.push_str(part);
    }
    Ok(output)
}

/// Appends the opening Rust function signature line for an emitted policy selector.
fn append_fn_signature(
    output: &mut String,
    signature: &PolicySignature<'_>,
    max_bytes: usize,
) -> Result<(), GateError> {
    let trimmed_visibility: &str = signature.visibility.trim();
    if !trimmed_visibility.is_empty() {
        append_bounded_str(output, trimmed_visibility, max_bytes)?;
        append_bounded_str(output, " ", max_bytes)?;
    }
    append_bounded_str(output, "fn ", max_bytes)?;
    append_bounded_str(output, signature.fn_name, max_bytes)?;
    append_bounded_str(output, "(", max_bytes)?;
    if signature.unused_input && !signature.input_ident.starts_with('_') {
        append_bounded_str(output, "_", max_bytes)?;
    }
    append_bounded_str(output, signature.input_ident, max_bytes)?;
    append_bounded_str(output, ": ", max_bytes)?;
    append_bounded_str(output, signature.input_type, max_bytes)?;
    append_bounded_str(output, ") -> ", max_bytes)?;
    append_bounded_str(output, signature.outcome_type, max_bytes)?;
    append_bounded_str(output, " {\n", max_bytes)
}

/// Appends one flat early-return guard block for `rule` using its rendered expression.
fn append_policy_rule<Outcome>(
    output: &mut String,
    rule: &PolicyRule<Outcome>,
    rendered: &[Option<String>],
    max_bytes: usize,
) -> Result<(), GateError>
where
    Outcome: PolicyCodegenOutcome,
{
    let root_raw: u32 = rule.gate_root.get();
    let root_index: usize = usize_from_u32(root_raw)?;
    let node_count_u32: u32 = u32_from_usize(rendered.len())?;
    let slot: &Option<String> = rendered
        .get(root_index)
        .ok_or(GateError::InvalidRootIndex { root_index: root_raw, node_count: node_count_u32 })?;
    let rule_expr: &str = match slot {
        Some(expr) => expr.as_str(),
        None => return Err(GateError::InternalInvariant),
    };
    let condition: &str = strip_one_outer_paren_pair(rule_expr);

    append_bounded_str(output, "    if ", max_bytes)?;
    append_bounded_str(output, condition, max_bytes)?;
    append_bounded_str(output, " {\n        return ", max_bytes)?;
    if rule.outcome.emit_outcome(output).is_err() {
        return Err(GateError::CodegenFormat);
    }
    let _after_outcome: usize = check_codegen_budget(output.len(), 0, max_bytes)?;
    append_bounded_str(output, ";\n    }\n", max_bytes)
}

/// Appends the mandatory explicit fallback outcome and closing brace.
fn append_policy_fallback<Outcome>(
    output: &mut String,
    fallback: &Outcome,
    max_bytes: usize,
) -> Result<(), GateError>
where
    Outcome: PolicyCodegenOutcome,
{
    append_bounded_str(output, "    ", max_bytes)?;
    if fallback.emit_outcome(output).is_err() {
        return Err(GateError::CodegenFormat);
    }
    let _after_fallback: usize = check_codegen_budget(output.len(), 0, max_bytes)?;
    append_bounded_str(output, "\n}", max_bytes)
}
