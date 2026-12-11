//! Zero-dependency Rust source emitter lowering [`Gate`] and [`Policy`] arenas to native expressions.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::arena::Gate;
use crate::models::{GateError, GateNode, NodeIndex};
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

/// Lowers a validated [`Gate`] iteratively into a deterministic Rust boolean expression string.
///
/// # Parameters
///
/// - `gate`: validated gate arena to lower.
/// - `input_ident`: parameter name passed to [`GateCodegenLeaf::emit_expr`].
///
/// # Returns
///
/// `Ok(String)` containing a valid Rust boolean expression with explicit parentheses.
///
/// # Errors
///
/// Returns [`GateError`] if arena validation invariants or depth bounds are violated.
pub fn emit_gate_expr<P, Storage>(
    gate: &Gate<P, Storage>,
    input_ident: &str,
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
    let mut rendered: Vec<String> = render_nodes_prefix(nodes, limit_len, input_ident)?;
    let root_expr: String = match rendered.pop() {
        Some(expr) => expr,
        None => return Err(GateError::EmptyArena),
    };
    Ok(root_expr)
}

/// Lowers a validated [`Policy`] iteratively into a complete Rust selection function.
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
/// Returns [`GateError`] if lowering any rule gate fails.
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
    let nodes: &[GateNode<P>] = policy.nodes();
    let rules: &[PolicyRule<O>] = policy.rules();
    let rendered: Vec<String> = render_policy_nodes(nodes, rules, input_ident)?;

    let mut output: String = String::new();
    append_fn_signature(&mut output, fn_name, input_ident, input_type, outcome_type);

    for rule in rules {
        append_policy_rule(&mut output, rule, &rendered)?;
    }

    append_policy_fallback(&mut output, policy.fallback())?;
    Ok(output)
}

/// Validates `root_raw` against `node_count` and returns the inclusive prefix length.
fn checked_prefix_len(node_count: usize, root_raw: u32) -> Result<usize, GateError> {
    let node_count_u32: u32 = match u32::try_from(node_count) {
        Ok(converted) => converted,
        Err(_overflow) => return Err(GateError::CountOverflow),
    };
    let root_index: usize = match usize::try_from(root_raw) {
        Ok(converted) => converted,
        Err(_overflow) => return Err(GateError::CountOverflow),
    };
    if root_index >= node_count {
        return Err(GateError::InvalidRootIndex {
            root_index: root_raw,
            node_count: node_count_u32,
        });
    }

    let prefix_len: usize = match root_index.checked_add(1) {
        Some(len) => len,
        None => return Err(GateError::CountOverflow),
    };
    Ok(prefix_len)
}

/// Renders one shared bottom-up expression table covering all rules in `rules`.
fn render_policy_nodes<Leaf, Outcome>(
    nodes: &[GateNode<Leaf>],
    rules: &[PolicyRule<Outcome>],
    input_ident: &str,
) -> Result<Vec<String>, GateError>
where
    Leaf: GateCodegenLeaf,
{
    if rules.is_empty() {
        return Ok(Vec::new());
    }
    if nodes.is_empty() {
        return Err(GateError::EmptyArena);
    }

    let mut max_root_raw: u32 = 0;
    for rule in rules {
        let root_raw: u32 = rule.gate_root.get();
        let _prefix_len: usize = checked_prefix_len(nodes.len(), root_raw)?;
        if root_raw > max_root_raw {
            max_root_raw = root_raw;
        }
    }

    let limit_len: usize = checked_prefix_len(nodes.len(), max_root_raw)?;
    render_nodes_prefix(nodes, limit_len, input_ident)
}

/// Iteratively renders `nodes` from index `0` up to `limit_len` in topological order.
fn render_nodes_prefix<Leaf>(
    nodes: &[GateNode<Leaf>],
    limit_len: usize,
    input_ident: &str,
) -> Result<Vec<String>, GateError>
where
    Leaf: GateCodegenLeaf,
{
    let prefix_nodes: &[GateNode<Leaf>] = match nodes.get(..limit_len) {
        Some(slice) => slice,
        None => return Err(GateError::CountOverflow),
    };
    let mut rendered: Vec<String> = Vec::with_capacity(limit_len);

    for (index_usize, node) in prefix_nodes.iter().enumerate() {
        let node_index_u32: u32 = match u32::try_from(index_usize) {
            Ok(converted) => converted,
            Err(_overflow) => return Err(GateError::CountOverflow),
        };
        let node_expr: String = render_single_node(node, node_index_u32, &rendered, input_ident)?;
        rendered.push(node_expr);
    }

    Ok(rendered)
}

/// Renders one [`GateNode`] using previously rendered child expressions in `rendered`.
fn render_single_node<Leaf>(
    node: &GateNode<Leaf>,
    node_index: u32,
    rendered: &[String],
    input_ident: &str,
) -> Result<String, GateError>
where
    Leaf: GateCodegenLeaf,
{
    match node {
        GateNode::True => Ok(String::from("true")),
        GateNode::False => Ok(String::from("false")),
        GateNode::Leaf(leaf) => {
            let mut leaf_buf: String = String::new();
            if leaf.emit_expr(input_ident, &mut leaf_buf).is_err() {
                return Err(GateError::CountOverflow);
            }
            Ok(leaf_buf)
        }
        GateNode::Not(child) => {
            let child_expr: &str = lookup_rendered(rendered, node_index, *child)?;
            concat_parts(&["!(", child_expr, ")"])
        }
        GateNode::And(left, right) => {
            render_binary_node(rendered, node_index, *left, *right, "(", " && ", ")")
        }
        GateNode::Or(left, right) => {
            render_binary_node(rendered, node_index, *left, *right, "(", " || ", ")")
        }
        GateNode::Xor(left, right) => {
            render_binary_node(rendered, node_index, *left, *right, "(", " ^ ", ")")
        }
        GateNode::Nand(left, right) => {
            render_binary_node(rendered, node_index, *left, *right, "(!(", " && ", "))")
        }
        GateNode::Nor(left, right) => {
            render_binary_node(rendered, node_index, *left, *right, "(!(", " || ", "))")
        }
        GateNode::Implies(left, right) => {
            render_binary_node(rendered, node_index, *left, *right, "(!(", ") || ", ")")
        }
        GateNode::Xnor(left, right) => {
            render_binary_node(rendered, node_index, *left, *right, "(", " == ", ")")
        }
    }
}

/// Resolves a preceding child node's rendered expression from `rendered`.
fn lookup_rendered(
    rendered: &[String],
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

    let child_index: usize = match usize::try_from(child_raw) {
        Ok(converted) => converted,
        Err(_overflow) => return Err(GateError::CountOverflow),
    };
    let expr: &str = match rendered.get(child_index) {
        Some(found) => found.as_str(),
        None => {
            return Err(GateError::InvalidChildIndex {
                node_index: parent_index,
                child_index: child_raw,
            });
        }
    };
    Ok(expr)
}

/// Resolves both child expressions and formats a parenthesized binary expression.
fn render_binary_node(
    rendered: &[String],
    parent_index: u32,
    left: NodeIndex,
    right: NodeIndex,
    prefix: &str,
    infix: &str,
    suffix: &str,
) -> Result<String, GateError> {
    let left_expr: &str = lookup_rendered(rendered, parent_index, left)?;
    let right_expr: &str = lookup_rendered(rendered, parent_index, right)?;
    concat_parts(&[prefix, left_expr, infix, right_expr, suffix])
}

/// Sums byte lengths across `parts`, returning [`GateError::CountOverflow`] on overflow.
fn checked_total_len(parts: &[&str]) -> Result<usize, GateError> {
    let mut total_len: usize = 0;
    for part in parts {
        total_len = match total_len.checked_add(part.len()) {
            Some(next_len) => next_len,
            None => return Err(GateError::CountOverflow),
        };
    }
    Ok(total_len)
}

/// Concatenates `parts` into a single pre-sized [`String`].
fn concat_parts(parts: &[&str]) -> Result<String, GateError> {
    let total_len: usize = checked_total_len(parts)?;
    let mut output: String = String::with_capacity(total_len);
    for part in parts {
        output.push_str(part);
    }
    Ok(output)
}

/// Appends the opening Rust function signature line for an emitted policy selector.
fn append_fn_signature(
    output: &mut String,
    fn_name: &str,
    input_ident: &str,
    input_type: &str,
    outcome_type: &str,
) {
    output.push_str("pub fn ");
    output.push_str(fn_name);
    output.push('(');
    output.push_str(input_ident);
    output.push_str(": ");
    output.push_str(input_type);
    output.push_str(") -> ");
    output.push_str(outcome_type);
    output.push_str(" {\n");
}

/// Appends one flat early-return guard block for `rule` using its rendered expression.
fn append_policy_rule<Outcome>(
    output: &mut String,
    rule: &PolicyRule<Outcome>,
    rendered: &[String],
) -> Result<(), GateError>
where
    Outcome: PolicyCodegenOutcome,
{
    let root_raw: u32 = rule.gate_root.get();
    let root_index: usize = match usize::try_from(root_raw) {
        Ok(converted) => converted,
        Err(_overflow) => return Err(GateError::CountOverflow),
    };
    let rule_expr: &str = match rendered.get(root_index) {
        Some(expr) => expr.as_str(),
        None => {
            let node_count_u32: u32 = match u32::try_from(rendered.len()) {
                Ok(converted) => converted,
                Err(_overflow) => return Err(GateError::CountOverflow),
            };
            return Err(GateError::InvalidRootIndex {
                root_index: root_raw,
                node_count: node_count_u32,
            });
        }
    };

    output.push_str("    if ");
    output.push_str(rule_expr);
    output.push_str(" {\n        return ");
    if rule.outcome.emit_outcome(output).is_err() {
        return Err(GateError::CountOverflow);
    }
    output.push_str(";\n    }\n");
    Ok(())
}

/// Appends the mandatory explicit fallback outcome and closing brace.
fn append_policy_fallback<Outcome>(output: &mut String, fallback: &Outcome) -> Result<(), GateError>
where
    Outcome: PolicyCodegenOutcome,
{
    output.push_str("    ");
    if fallback.emit_outcome(output).is_err() {
        return Err(GateError::CountOverflow);
    }
    output.push_str("\n}");
    Ok(())
}
