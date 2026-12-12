//! Iterative algebraic simplification (`simplify`, `simplify_eq`) and canonical `normalize`.

use alloc::vec::Vec;

use crate::arena::{Gate, OwnedGate};
use crate::models::{GateError, GateNode, NodeIndex, ValidationLimits};
use crate::policy::{OwnedPolicy, Policy, PolicyRule};

/// Controls whether complement laws (`x` vs `Not(x)`) are folded during simplification.
#[derive(Clone, Copy)]
enum ComplementMode {
    /// Skip complement checks (`Gate::simplify` and `Policy::simplify`).
    Skip,
    /// Apply complement laws (`Gate::simplify_eq` and `Policy::simplify_eq`).
    Apply,
}

/// Controls whether a monotone binary operator (`And`/`Or`/`Nand`/`Nor`) negates its output.
#[derive(Clone, Copy)]
enum OutputPolarity {
    /// Keep direct value (`And`, `Or`).
    Direct,
    /// Negate output (`Nand`, `Nor`).
    Negated,
}

/// Binary operator tag used to dispatch shared remapping and simplification helpers.
#[derive(Clone, Copy)]
enum BinaryOp {
    /// Logical conjunction (`left && right`).
    And,
    /// Logical disjunction (`left || right`).
    Or,
    /// Exclusive disjunction (`left ^ right`).
    Xor,
    /// Negated conjunction (`!(left && right)`).
    Nand,
    /// Negated disjunction (`!(left || right)`).
    Nor,
    /// Material implication (`!left || right`).
    Implies,
    /// Logical biconditional (`left == right`).
    Xnor,
}

/// Pair of remapped child indices for a binary gate node.
#[derive(Clone, Copy)]
struct BinaryOperands {
    /// Remapped left operand index.
    left: NodeIndex,
    /// Remapped right operand index.
    right: NodeIndex,
}

/// Algebraic configuration for monotone binary operators (`And`, `Or`, `Nand`, `Nor`).
#[derive(Clone, Copy)]
struct MonotoneConfig {
    /// Boolean constant that short-circuits the unnegated operator.
    absorbing: bool,
    /// Whether the operator negates the underlying `And`/`Or` outcome.
    polarity: OutputPolarity,
    /// Whether complement laws (`x` vs `Not(x)`) are folded.
    complement_mode: ComplementMode,
}

/// Classification of a simplified policy rule root for pruning.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RuleRootKind {
    /// Constant `false` rule that can never match.
    AlwaysFalse,
    /// Constant `true` rule that matches unconditionally and shadows later rules.
    AlwaysTrue,
    /// Non-constant rule that must be retained.
    Conditional,
}

/// Converts a [`NodeIndex`] to `usize` without truncating or `as` casts.
fn usize_from_index(index: NodeIndex) -> Result<usize, GateError> {
    usize::try_from(index.get()).map_err(|_| GateError::CountOverflow)
}

/// Converts a `usize` arena offset into a [`NodeIndex`].
fn index_from_usize(raw_index: usize) -> Result<NodeIndex, GateError> {
    let raw_u32: u32 = u32::try_from(raw_index).map_err(|_| GateError::CountOverflow)?;
    Ok(NodeIndex::new(raw_u32))
}

/// Converts an arena length to `u32` for typed error reporting.
fn node_count_u32(len: usize) -> Result<u32, GateError> {
    u32::try_from(len).map_err(|_| GateError::CountOverflow)
}

/// Looks up a node by [`NodeIndex`], returning [`GateError::InvalidRootIndex`] when out of bounds.
fn get_node<P>(nodes: &[GateNode<P>], index: NodeIndex) -> Result<&GateNode<P>, GateError> {
    let raw_index: usize = usize_from_index(index)?;
    let Some(node): Option<&GateNode<P>> = nodes.get(raw_index) else {
        let count: u32 = node_count_u32(nodes.len())?;
        return Err(GateError::InvalidRootIndex { root_index: index.get(), node_count: count });
    };
    Ok(node)
}

/// Looks up a remapped child index for a node at `parent_index`.
fn get_remapped_child(
    remapped: &[NodeIndex],
    parent_index: u32,
    child: NodeIndex,
) -> Result<NodeIndex, GateError> {
    let raw_index: usize = usize_from_index(child)?;
    let Some(mapped): Option<&NodeIndex> = remapped.get(raw_index) else {
        return Err(GateError::InvalidChildIndex {
            node_index: parent_index,
            child_index: child.get(),
        });
    };
    Ok(*mapped)
}

/// Remaps both operands of a binary node through `remapped`.
fn remap_pair(
    remapped: &[NodeIndex],
    parent_index: u32,
    left: NodeIndex,
    right: NodeIndex,
) -> Result<BinaryOperands, GateError> {
    let mapped_left: NodeIndex = get_remapped_child(remapped, parent_index, left)?;
    let mapped_right: NodeIndex = get_remapped_child(remapped, parent_index, right)?;
    Ok(BinaryOperands { left: mapped_left, right: mapped_right })
}

/// Looks up a remapped root index against the full remapping table.
fn get_remapped_root(
    remapped: &[NodeIndex],
    root: NodeIndex,
    node_count: u32,
) -> Result<NodeIndex, GateError> {
    let raw_index: usize = usize_from_index(root)?;
    let Some(mapped): Option<&NodeIndex> = remapped.get(raw_index) else {
        return Err(GateError::InvalidRootIndex { root_index: root.get(), node_count });
    };
    Ok(*mapped)
}

/// Appends `candidate` to `out_nodes` without deduplication.
fn push_node_plain<P>(
    out_nodes: &mut Vec<GateNode<P>>,
    candidate: GateNode<P>,
) -> Result<NodeIndex, GateError> {
    let next_index: NodeIndex = index_from_usize(out_nodes.len())?;
    out_nodes.push(candidate);
    Ok(next_index)
}

/// Reuses an equal existing node in `out_nodes` or appends `candidate` if absent.
fn push_node_eq<P: Eq>(
    out_nodes: &mut Vec<GateNode<P>>,
    candidate: GateNode<P>,
) -> Result<NodeIndex, GateError> {
    for (raw_index, existing) in out_nodes.iter().enumerate() {
        if existing == &candidate {
            return index_from_usize(raw_index);
        }
    }
    push_node_plain(out_nodes, candidate)
}

/// Returns `true` when `index` resolves to the constant boolean `expected`.
fn is_const_bool<P>(
    nodes: &[GateNode<P>],
    index: NodeIndex,
    expected: bool,
) -> Result<bool, GateError> {
    let node: &GateNode<P> = get_node(nodes, index)?;
    match node {
        GateNode::True => Ok(expected),
        GateNode::False => Ok(!expected),
        GateNode::Leaf(_)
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

/// Pushes a constant boolean node (`GateNode::True` or `GateNode::False`).
fn push_const_bool<P, PushFn>(
    out_nodes: &mut Vec<GateNode<P>>,
    value: bool,
    push_node: &mut PushFn,
) -> Result<NodeIndex, GateError>
where
    PushFn: FnMut(&mut Vec<GateNode<P>>, GateNode<P>) -> Result<NodeIndex, GateError>,
{
    if value {
        return push_node(out_nodes, GateNode::True);
    }
    push_node(out_nodes, GateNode::False)
}

/// Returns `true` when one operand is `GateNode::Not` of the other operand.
fn are_complements<P>(
    nodes: &[GateNode<P>],
    left: NodeIndex,
    right: NodeIndex,
) -> Result<bool, GateError> {
    let left_node: &GateNode<P> = get_node(nodes, left)?;
    if let GateNode::Not(inner) = left_node
        && *inner == right
    {
        return Ok(true);
    }
    let right_node: &GateNode<P> = get_node(nodes, right)?;
    if let GateNode::Not(inner) = right_node
        && *inner == left
    {
        return Ok(true);
    }
    Ok(false)
}

/// Checks whether complement laws apply and `operands` are complements.
fn check_complements<P>(
    nodes: &[GateNode<P>],
    operands: BinaryOperands,
    complement_mode: ComplementMode,
) -> Result<bool, GateError> {
    match complement_mode {
        ComplementMode::Skip => Ok(false),
        ComplementMode::Apply => are_complements(nodes, operands.left, operands.right),
    }
}

/// Emits a simplified logical negation of `child`, folding constants and `Not(Not(x))`.
fn emit_not<P, PushFn>(
    out_nodes: &mut Vec<GateNode<P>>,
    child: NodeIndex,
    push_node: &mut PushFn,
) -> Result<NodeIndex, GateError>
where
    PushFn: FnMut(&mut Vec<GateNode<P>>, GateNode<P>) -> Result<NodeIndex, GateError>,
{
    let child_node: &GateNode<P> = get_node(out_nodes, child)?;
    match child_node {
        GateNode::True => push_node(out_nodes, GateNode::False),
        GateNode::False => push_node(out_nodes, GateNode::True),
        GateNode::Not(inner) => Ok(*inner),
        GateNode::Leaf(_)
        | GateNode::And(_, _)
        | GateNode::Or(_, _)
        | GateNode::Xor(_, _)
        | GateNode::Nand(_, _)
        | GateNode::Nor(_, _)
        | GateNode::Implies(_, _)
        | GateNode::Xnor(_, _) => push_node(out_nodes, GateNode::Not(child)),
    }
}

/// Emits `target` directly or negated depending on `polarity`.
fn emit_with_polarity<P, PushFn>(
    out_nodes: &mut Vec<GateNode<P>>,
    target: NodeIndex,
    polarity: OutputPolarity,
    push_node: &mut PushFn,
) -> Result<NodeIndex, GateError>
where
    PushFn: FnMut(&mut Vec<GateNode<P>>, GateNode<P>) -> Result<NodeIndex, GateError>,
{
    match polarity {
        OutputPolarity::Direct => Ok(target),
        OutputPolarity::Negated => emit_not(out_nodes, target, push_node),
    }
}

/// Simplifies `And`, `Or`, `Nand`, or `Nor` using absorbing, identity, idempotent, and complement laws.
fn simplify_monotone_binary<P, PushFn>(
    out_nodes: &mut Vec<GateNode<P>>,
    operands: BinaryOperands,
    config: MonotoneConfig,
    constructor: fn(NodeIndex, NodeIndex) -> GateNode<P>,
    push_node: &mut PushFn,
) -> Result<NodeIndex, GateError>
where
    PushFn: FnMut(&mut Vec<GateNode<P>>, GateNode<P>) -> Result<NodeIndex, GateError>,
{
    let is_inverted: bool = match config.polarity {
        OutputPolarity::Direct => false,
        OutputPolarity::Negated => true,
    };
    let absorbed_output: bool = config.absorbing ^ is_inverted;
    if is_const_bool(out_nodes, operands.left, config.absorbing)?
        || is_const_bool(out_nodes, operands.right, config.absorbing)?
    {
        return push_const_bool(out_nodes, absorbed_output, push_node);
    }
    let identity: bool = !config.absorbing;
    if is_const_bool(out_nodes, operands.left, identity)? {
        return emit_with_polarity(out_nodes, operands.right, config.polarity, push_node);
    }
    if is_const_bool(out_nodes, operands.right, identity)? {
        return emit_with_polarity(out_nodes, operands.left, config.polarity, push_node);
    }
    if operands.left == operands.right {
        return emit_with_polarity(out_nodes, operands.left, config.polarity, push_node);
    }
    if check_complements(out_nodes, operands, config.complement_mode)? {
        return push_const_bool(out_nodes, absorbed_output, push_node);
    }
    push_node(out_nodes, constructor(operands.left, operands.right))
}

/// Simplifies `Xor` or `Xnor` (`is_xnor = false` for `Xor`, `true` for `Xnor`).
fn simplify_parity_binary<P, PushFn>(
    out_nodes: &mut Vec<GateNode<P>>,
    operands: BinaryOperands,
    is_xnor: bool,
    complement_mode: ComplementMode,
    constructor: fn(NodeIndex, NodeIndex) -> GateNode<P>,
    push_node: &mut PushFn,
) -> Result<NodeIndex, GateError>
where
    PushFn: FnMut(&mut Vec<GateNode<P>>, GateNode<P>) -> Result<NodeIndex, GateError>,
{
    if operands.left == operands.right {
        return push_const_bool(out_nodes, is_xnor, push_node);
    }
    if is_const_bool(out_nodes, operands.left, is_xnor)? {
        return Ok(operands.right);
    }
    if is_const_bool(out_nodes, operands.right, is_xnor)? {
        return Ok(operands.left);
    }
    let inverting: bool = !is_xnor;
    if is_const_bool(out_nodes, operands.left, inverting)? {
        return emit_not(out_nodes, operands.right, push_node);
    }
    if is_const_bool(out_nodes, operands.right, inverting)? {
        return emit_not(out_nodes, operands.left, push_node);
    }
    if check_complements(out_nodes, operands, complement_mode)? {
        return push_const_bool(out_nodes, !is_xnor, push_node);
    }
    push_node(out_nodes, constructor(operands.left, operands.right))
}

/// Simplifies `Implies(left, right)`.
fn simplify_implies<P, PushFn>(
    out_nodes: &mut Vec<GateNode<P>>,
    operands: BinaryOperands,
    complement_mode: ComplementMode,
    push_node: &mut PushFn,
) -> Result<NodeIndex, GateError>
where
    PushFn: FnMut(&mut Vec<GateNode<P>>, GateNode<P>) -> Result<NodeIndex, GateError>,
{
    if is_const_bool(out_nodes, operands.left, false)?
        || is_const_bool(out_nodes, operands.right, true)?
    {
        return push_node(out_nodes, GateNode::True);
    }
    if is_const_bool(out_nodes, operands.left, true)? {
        return Ok(operands.right);
    }
    if is_const_bool(out_nodes, operands.right, false)? {
        return emit_not(out_nodes, operands.left, push_node);
    }
    if operands.left == operands.right {
        return push_node(out_nodes, GateNode::True);
    }
    if check_complements(out_nodes, operands, complement_mode)? {
        return Ok(operands.right);
    }
    push_node(out_nodes, GateNode::Implies(operands.left, operands.right))
}

/// Simplifies a binary gate node given its remapped operands.
fn simplify_binary_node<P, PushFn>(
    op: BinaryOp,
    operands: BinaryOperands,
    out_nodes: &mut Vec<GateNode<P>>,
    complement_mode: ComplementMode,
    push_node: &mut PushFn,
) -> Result<NodeIndex, GateError>
where
    PushFn: FnMut(&mut Vec<GateNode<P>>, GateNode<P>) -> Result<NodeIndex, GateError>,
{
    match op {
        BinaryOp::And => {
            let config: MonotoneConfig = MonotoneConfig {
                absorbing: false,
                polarity: OutputPolarity::Direct,
                complement_mode,
            };
            simplify_monotone_binary(out_nodes, operands, config, GateNode::And, push_node)
        }
        BinaryOp::Or => {
            let config: MonotoneConfig = MonotoneConfig {
                absorbing: true,
                polarity: OutputPolarity::Direct,
                complement_mode,
            };
            simplify_monotone_binary(out_nodes, operands, config, GateNode::Or, push_node)
        }
        BinaryOp::Nand => {
            let config: MonotoneConfig = MonotoneConfig {
                absorbing: false,
                polarity: OutputPolarity::Negated,
                complement_mode,
            };
            simplify_monotone_binary(out_nodes, operands, config, GateNode::Nand, push_node)
        }
        BinaryOp::Nor => {
            let config: MonotoneConfig = MonotoneConfig {
                absorbing: true,
                polarity: OutputPolarity::Negated,
                complement_mode,
            };
            simplify_monotone_binary(out_nodes, operands, config, GateNode::Nor, push_node)
        }
        BinaryOp::Xor => simplify_parity_binary(
            out_nodes,
            operands,
            false,
            complement_mode,
            GateNode::Xor,
            push_node,
        ),
        BinaryOp::Xnor => simplify_parity_binary(
            out_nodes,
            operands,
            true,
            complement_mode,
            GateNode::Xnor,
            push_node,
        ),
        BinaryOp::Implies => simplify_implies(out_nodes, operands, complement_mode, push_node),
    }
}

/// Simplifies one node after remapping its children into `out_nodes`.
fn simplify_one_node<P: Clone, PushFn>(
    node: &GateNode<P>,
    parent_index: u32,
    remapped: &[NodeIndex],
    out_nodes: &mut Vec<GateNode<P>>,
    complement_mode: ComplementMode,
    push_node: &mut PushFn,
) -> Result<NodeIndex, GateError>
where
    PushFn: FnMut(&mut Vec<GateNode<P>>, GateNode<P>) -> Result<NodeIndex, GateError>,
{
    let (op, left, right): (BinaryOp, NodeIndex, NodeIndex) = match node {
        GateNode::True => return push_node(out_nodes, GateNode::True),
        GateNode::False => return push_node(out_nodes, GateNode::False),
        GateNode::Leaf(leaf) => return push_node(out_nodes, GateNode::Leaf(leaf.clone())),
        GateNode::Not(child) => {
            let mapped_child: NodeIndex = get_remapped_child(remapped, parent_index, *child)?;
            return emit_not(out_nodes, mapped_child, push_node);
        }
        GateNode::And(left, right) => (BinaryOp::And, *left, *right),
        GateNode::Or(left, right) => (BinaryOp::Or, *left, *right),
        GateNode::Xor(left, right) => (BinaryOp::Xor, *left, *right),
        GateNode::Nand(left, right) => (BinaryOp::Nand, *left, *right),
        GateNode::Nor(left, right) => (BinaryOp::Nor, *left, *right),
        GateNode::Implies(left, right) => (BinaryOp::Implies, *left, *right),
        GateNode::Xnor(left, right) => (BinaryOp::Xnor, *left, *right),
    };
    let operands: BinaryOperands = remap_pair(remapped, parent_index, left, right)?;
    simplify_binary_node(op, operands, out_nodes, complement_mode, push_node)
}

/// Runs one bottom-up simplification pass over a slice of topological nodes.
fn simplify_nodes_slice<P: Clone, PushFn>(
    nodes: &[GateNode<P>],
    complement_mode: ComplementMode,
    push_node: &mut PushFn,
) -> Result<(Vec<GateNode<P>>, Vec<NodeIndex>), GateError>
where
    PushFn: FnMut(&mut Vec<GateNode<P>>, GateNode<P>) -> Result<NodeIndex, GateError>,
{
    let mut out_nodes: Vec<GateNode<P>> = Vec::with_capacity(nodes.len());
    let mut remapped: Vec<NodeIndex> = Vec::with_capacity(nodes.len());
    for (raw_index, node) in nodes.iter().enumerate() {
        let parent_index: u32 = node_count_u32(raw_index)?;
        let mapped_index: NodeIndex = simplify_one_node(
            node,
            parent_index,
            &remapped,
            &mut out_nodes,
            complement_mode,
            push_node,
        )?;
        remapped.push(mapped_index);
    }
    Ok((out_nodes, remapped))
}

/// Marks one target node as reachable and pushes it onto the traversal stack if newly marked.
fn enqueue_reachable<P>(
    nodes: &[GateNode<P>],
    reachable: &mut [bool],
    stack: &mut Vec<NodeIndex>,
    target: NodeIndex,
    parent_index: Option<u32>,
) -> Result<(), GateError> {
    let raw_index: usize = usize_from_index(target)?;
    let Some(marked): Option<&mut bool> = reachable.get_mut(raw_index) else {
        return match parent_index {
            Some(parent) => {
                Err(GateError::InvalidChildIndex { node_index: parent, child_index: target.get() })
            }
            None => {
                let count: u32 = node_count_u32(nodes.len())?;
                Err(GateError::InvalidRootIndex { root_index: target.get(), node_count: count })
            }
        };
    };
    if !*marked {
        *marked = true;
        stack.push(target);
    }
    Ok(())
}

/// Computes reachability iteratively from `roots` across `nodes`.
fn mark_reachable<P>(nodes: &[GateNode<P>], roots: &[NodeIndex]) -> Result<Vec<bool>, GateError> {
    let mut reachable: Vec<bool> = Vec::with_capacity(nodes.len());
    reachable.resize(nodes.len(), false);
    let mut stack: Vec<NodeIndex> = Vec::new();
    for root in roots {
        enqueue_reachable(nodes, &mut reachable, &mut stack, *root, None)?;
    }
    while let Some(current) = stack.pop() {
        let parent_u32: u32 = current.get();
        let node: &GateNode<P> = get_node(nodes, current)?;
        match node {
            GateNode::True | GateNode::False | GateNode::Leaf(_) => {}
            GateNode::Not(child) => {
                enqueue_reachable(nodes, &mut reachable, &mut stack, *child, Some(parent_u32))?;
            }
            GateNode::And(left, right)
            | GateNode::Or(left, right)
            | GateNode::Xor(left, right)
            | GateNode::Nand(left, right)
            | GateNode::Nor(left, right)
            | GateNode::Implies(left, right)
            | GateNode::Xnor(left, right) => {
                enqueue_reachable(nodes, &mut reachable, &mut stack, *left, Some(parent_u32))?;
                enqueue_reachable(nodes, &mut reachable, &mut stack, *right, Some(parent_u32))?;
            }
        }
    }
    Ok(reachable)
}

/// Looks up the compacted index for a reachable child node.
fn lookup_compacted(
    compact_map: &[Option<NodeIndex>],
    parent_index: u32,
    child: NodeIndex,
) -> Result<NodeIndex, GateError> {
    let raw_index: usize = usize_from_index(child)?;
    let Some(Some(mapped)): Option<&Option<NodeIndex>> = compact_map.get(raw_index) else {
        return Err(GateError::InvalidChildIndex {
            node_index: parent_index,
            child_index: child.get(),
        });
    };
    Ok(*mapped)
}

/// Clones `node` while rewriting all child indices through `compact_map`.
fn remap_compacted_node<P: Clone>(
    node: &GateNode<P>,
    compact_map: &[Option<NodeIndex>],
    parent_index: u32,
) -> Result<GateNode<P>, GateError> {
    match node {
        GateNode::True => Ok(GateNode::True),
        GateNode::False => Ok(GateNode::False),
        GateNode::Leaf(leaf) => Ok(GateNode::Leaf(leaf.clone())),
        GateNode::Not(child) => Ok(GateNode::Not(lookup_compacted(
            compact_map,
            parent_index,
            *child,
        )?)),
        GateNode::And(left, right) => Ok(GateNode::And(
            lookup_compacted(compact_map, parent_index, *left)?,
            lookup_compacted(compact_map, parent_index, *right)?,
        )),
        GateNode::Or(left, right) => Ok(GateNode::Or(
            lookup_compacted(compact_map, parent_index, *left)?,
            lookup_compacted(compact_map, parent_index, *right)?,
        )),
        GateNode::Xor(left, right) => Ok(GateNode::Xor(
            lookup_compacted(compact_map, parent_index, *left)?,
            lookup_compacted(compact_map, parent_index, *right)?,
        )),
        GateNode::Nand(left, right) => Ok(GateNode::Nand(
            lookup_compacted(compact_map, parent_index, *left)?,
            lookup_compacted(compact_map, parent_index, *right)?,
        )),
        GateNode::Nor(left, right) => Ok(GateNode::Nor(
            lookup_compacted(compact_map, parent_index, *left)?,
            lookup_compacted(compact_map, parent_index, *right)?,
        )),
        GateNode::Implies(left, right) => Ok(GateNode::Implies(
            lookup_compacted(compact_map, parent_index, *left)?,
            lookup_compacted(compact_map, parent_index, *right)?,
        )),
        GateNode::Xnor(left, right) => Ok(GateNode::Xnor(
            lookup_compacted(compact_map, parent_index, *left)?,
            lookup_compacted(compact_map, parent_index, *right)?,
        )),
    }
}

/// Compacts `nodes` to only entries reachable from `roots`, preserving topological order.
fn compact_reachable<P: Clone>(
    nodes: &[GateNode<P>],
    roots: &[NodeIndex],
) -> Result<(Vec<GateNode<P>>, Vec<NodeIndex>), GateError> {
    let reachable: Vec<bool> = mark_reachable(nodes, roots)?;
    let mut compact_map: Vec<Option<NodeIndex>> = Vec::with_capacity(nodes.len());
    compact_map.resize(nodes.len(), None);
    let mut compacted: Vec<GateNode<P>> = Vec::new();
    for (raw_index, node) in nodes.iter().enumerate() {
        let Some(is_reachable): Option<&bool> = reachable.get(raw_index) else {
            return Err(GateError::CountOverflow);
        };
        if !*is_reachable {
            continue;
        }
        let parent_u32: u32 = node_count_u32(raw_index)?;
        let remapped_node: GateNode<P> = remap_compacted_node(node, &compact_map, parent_u32)?;
        let new_index: NodeIndex = index_from_usize(compacted.len())?;
        let Some(slot): Option<&mut Option<NodeIndex>> = compact_map.get_mut(raw_index) else {
            return Err(GateError::CountOverflow);
        };
        *slot = Some(new_index);
        compacted.push(remapped_node);
    }
    let mut compacted_roots: Vec<NodeIndex> = Vec::with_capacity(roots.len());
    for root in roots {
        let raw_root: usize = usize_from_index(*root)?;
        let Some(Some(new_root)): Option<&Option<NodeIndex>> = compact_map.get(raw_root) else {
            let count: u32 = node_count_u32(nodes.len())?;
            return Err(GateError::InvalidRootIndex { root_index: root.get(), node_count: count });
        };
        compacted_roots.push(*new_root);
    }
    Ok((compacted, compacted_roots))
}

/// Simplifies a single-root slice up to `root`, compacts dead nodes, and validates the output [`OwnedGate`].
fn simplify_gate_slice<P: Clone, PushFn>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
    complement_mode: ComplementMode,
    limits: ValidationLimits,
    push_node: &mut PushFn,
) -> Result<OwnedGate<P>, GateError>
where
    PushFn: FnMut(&mut Vec<GateNode<P>>, GateNode<P>) -> Result<NodeIndex, GateError>,
{
    if nodes.is_empty() {
        return Err(GateError::EmptyArena);
    }
    let root_usize: usize = usize_from_index(root)?;
    let Some(prefix): Option<&[GateNode<P>]> = nodes.get(..=root_usize) else {
        let count: u32 = node_count_u32(nodes.len())?;
        return Err(GateError::InvalidRootIndex { root_index: root.get(), node_count: count });
    };
    let (out_nodes, remapped): (Vec<GateNode<P>>, Vec<NodeIndex>) =
        simplify_nodes_slice(prefix, complement_mode, push_node)?;
    let prefix_count: u32 = node_count_u32(prefix.len())?;
    let simplified_root: NodeIndex = get_remapped_root(&remapped, root, prefix_count)?;
    let (compacted, compacted_roots): (Vec<GateNode<P>>, Vec<NodeIndex>) =
        compact_reachable(&out_nodes, &[simplified_root])?;
    let Some(new_root): Option<&NodeIndex> = compacted_roots.first() else {
        return Err(GateError::EmptyArena);
    };
    OwnedGate::from_parts(compacted, *new_root, limits)
}

/// Lowers one binary operator into `{Not, And, Or, Xor}`.
fn lower_binary_node<P>(
    op: BinaryOp,
    operands: BinaryOperands,
    lowered_nodes: &mut Vec<GateNode<P>>,
) -> Result<NodeIndex, GateError> {
    match op {
        BinaryOp::And => {
            push_node_plain(lowered_nodes, GateNode::And(operands.left, operands.right))
        }
        BinaryOp::Or => push_node_plain(lowered_nodes, GateNode::Or(operands.left, operands.right)),
        BinaryOp::Xor => {
            push_node_plain(lowered_nodes, GateNode::Xor(operands.left, operands.right))
        }
        BinaryOp::Nand => {
            let inner: NodeIndex =
                push_node_plain(lowered_nodes, GateNode::And(operands.left, operands.right))?;
            push_node_plain(lowered_nodes, GateNode::Not(inner))
        }
        BinaryOp::Nor => {
            let inner: NodeIndex =
                push_node_plain(lowered_nodes, GateNode::Or(operands.left, operands.right))?;
            push_node_plain(lowered_nodes, GateNode::Not(inner))
        }
        BinaryOp::Implies => {
            let negated_left: NodeIndex =
                push_node_plain(lowered_nodes, GateNode::Not(operands.left))?;
            push_node_plain(lowered_nodes, GateNode::Or(negated_left, operands.right))
        }
        BinaryOp::Xnor => {
            let inner: NodeIndex =
                push_node_plain(lowered_nodes, GateNode::Xor(operands.left, operands.right))?;
            push_node_plain(lowered_nodes, GateNode::Not(inner))
        }
    }
}

/// Lowers one node's derived operators into `{True, False, Leaf, Not, And, Or, Xor}`.
fn lower_one_node<P: Clone>(
    node: &GateNode<P>,
    parent_index: u32,
    remapped: &[NodeIndex],
    lowered_nodes: &mut Vec<GateNode<P>>,
) -> Result<NodeIndex, GateError> {
    let (op, left, right): (BinaryOp, NodeIndex, NodeIndex) = match node {
        GateNode::True => return push_node_plain(lowered_nodes, GateNode::True),
        GateNode::False => return push_node_plain(lowered_nodes, GateNode::False),
        GateNode::Leaf(leaf) => {
            return push_node_plain(lowered_nodes, GateNode::Leaf(leaf.clone()));
        }
        GateNode::Not(child) => {
            let mapped_child: NodeIndex = get_remapped_child(remapped, parent_index, *child)?;
            return push_node_plain(lowered_nodes, GateNode::Not(mapped_child));
        }
        GateNode::And(left, right) => (BinaryOp::And, *left, *right),
        GateNode::Or(left, right) => (BinaryOp::Or, *left, *right),
        GateNode::Xor(left, right) => (BinaryOp::Xor, *left, *right),
        GateNode::Nand(left, right) => (BinaryOp::Nand, *left, *right),
        GateNode::Nor(left, right) => (BinaryOp::Nor, *left, *right),
        GateNode::Implies(left, right) => (BinaryOp::Implies, *left, *right),
        GateNode::Xnor(left, right) => (BinaryOp::Xnor, *left, *right),
    };
    let operands: BinaryOperands = remap_pair(remapped, parent_index, left, right)?;
    lower_binary_node(op, operands, lowered_nodes)
}

/// Lowers derived operators (`Nand`, `Nor`, `Implies`, `Xnor`) across a topological slice.
fn lower_nodes_slice<P: Clone>(
    nodes: &[GateNode<P>],
) -> Result<(Vec<GateNode<P>>, Vec<NodeIndex>), GateError> {
    let mut lowered_nodes: Vec<GateNode<P>> = Vec::with_capacity(nodes.len());
    let mut remapped: Vec<NodeIndex> = Vec::with_capacity(nodes.len());
    for (raw_index, node) in nodes.iter().enumerate() {
        let parent_index: u32 = node_count_u32(raw_index)?;
        let mapped_index: NodeIndex =
            lower_one_node(node, parent_index, &remapped, &mut lowered_nodes)?;
        remapped.push(mapped_index);
    }
    Ok((lowered_nodes, remapped))
}

/// Classifies a simplified policy rule root for constant-rule pruning.
fn classify_rule_root<P>(node: &GateNode<P>) -> RuleRootKind {
    match node {
        GateNode::False => RuleRootKind::AlwaysFalse,
        GateNode::True => RuleRootKind::AlwaysTrue,
        GateNode::Leaf(_)
        | GateNode::Not(_)
        | GateNode::And(_, _)
        | GateNode::Or(_, _)
        | GateNode::Xor(_, _)
        | GateNode::Nand(_, _)
        | GateNode::Nor(_, _)
        | GateNode::Implies(_, _)
        | GateNode::Xnor(_, _) => RuleRootKind::Conditional,
    }
}

/// Simplifies a policy's shared arena and rules, pruning constant/shadowed rules and compacting under `limits`.
fn simplify_policy_parts<P: Clone, O: Clone, PushFn>(
    nodes: &[GateNode<P>],
    rules: &[PolicyRule<O>],
    fallback: &O,
    limits: ValidationLimits,
    complement_mode: ComplementMode,
    push_node: &mut PushFn,
) -> Result<OwnedPolicy<P, O>, GateError>
where
    PushFn: FnMut(&mut Vec<GateNode<P>>, GateNode<P>) -> Result<NodeIndex, GateError>,
{
    if rules.is_empty() {
        return OwnedPolicy::from_parts(Vec::new(), Vec::new(), fallback.clone(), limits);
    }
    let (out_nodes, remapped): (Vec<GateNode<P>>, Vec<NodeIndex>) =
        simplify_nodes_slice(nodes, complement_mode, push_node)?;
    let total_nodes: u32 = node_count_u32(nodes.len())?;
    let mut kept_outcomes: Vec<O> = Vec::with_capacity(rules.len());
    let mut kept_roots: Vec<NodeIndex> = Vec::with_capacity(rules.len());
    for rule in rules {
        let simplified_root: NodeIndex = get_remapped_root(&remapped, rule.gate_root, total_nodes)?;
        let root_node: &GateNode<P> = get_node(&out_nodes, simplified_root)?;
        let root_kind: RuleRootKind = classify_rule_root(root_node);
        if root_kind == RuleRootKind::AlwaysFalse {
            continue;
        }
        kept_roots.push(simplified_root);
        kept_outcomes.push(rule.outcome.clone());
        if root_kind == RuleRootKind::AlwaysTrue {
            break;
        }
    }
    let (compacted_nodes, compacted_roots): (Vec<GateNode<P>>, Vec<NodeIndex>) =
        compact_reachable(&out_nodes, &kept_roots)?;
    let mut kept_rules: Vec<PolicyRule<O>> = Vec::with_capacity(kept_outcomes.len());
    for (new_root, outcome) in compacted_roots.into_iter().zip(kept_outcomes) {
        kept_rules.push(PolicyRule::new(new_root, outcome));
    }
    OwnedPolicy::from_parts(compacted_nodes, kept_rules, fallback.clone(), limits)
}

impl<P, Storage> Gate<P, Storage>
where
    P: Clone,
    Storage: AsRef<[GateNode<P>]>,
{
    /// Simplifies the gate iteratively while preserving all 11 boolean operators.
    ///
    /// Performs constant folding, double-negation elimination, and same-`NodeIndex`
    /// algebraic identities without requiring `P: Eq`.
    ///
    /// # Returns
    ///
    /// A newly compacted, validated [`OwnedGate`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if validation limits are exceeded.
    pub fn simplify(&self) -> Result<OwnedGate<P>, GateError> {
        self.simplify_with_limits(ValidationLimits::DEFAULT)
    }

    /// Simplifies the gate iteratively under explicit `limits` while preserving all 11 boolean operators.
    ///
    /// # Parameters
    ///
    /// - `limits`: structural depth and node-count limits validated on the compacted output gate.
    ///
    /// # Returns
    ///
    /// A newly compacted, validated [`OwnedGate`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if `limits` are exceeded.
    pub fn simplify_with_limits(
        &self,
        limits: ValidationLimits,
    ) -> Result<OwnedGate<P>, GateError> {
        simplify_gate_slice(
            self.nodes.as_ref(),
            self.root,
            ComplementMode::Skip,
            limits,
            &mut push_node_plain,
        )
    }

    /// Lowers derived operators (`Nand`, `Nor`, `Implies`, `Xnor`) into `{True, False, Leaf, Not, And, Or, Xor}` and simplifies.
    ///
    /// # Returns
    ///
    /// A newly compacted canonical [`OwnedGate`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if validation limits are exceeded.
    pub fn normalize(&self) -> Result<OwnedGate<P>, GateError> {
        self.normalize_with_limits(ValidationLimits::DEFAULT)
    }

    /// Lowers derived operators into `{True, False, Leaf, Not, And, Or, Xor}` and simplifies under explicit `limits`.
    ///
    /// # Parameters
    ///
    /// - `limits`: structural depth and node-count limits validated on the compacted output gate.
    ///
    /// # Returns
    ///
    /// A newly compacted canonical [`OwnedGate`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if `limits` are exceeded.
    pub fn normalize_with_limits(
        &self,
        limits: ValidationLimits,
    ) -> Result<OwnedGate<P>, GateError> {
        let nodes: &[GateNode<P>] = self.nodes.as_ref();
        if nodes.is_empty() {
            return Err(GateError::EmptyArena);
        }
        let root_usize: usize = usize_from_index(self.root)?;
        let Some(prefix): Option<&[GateNode<P>]> = nodes.get(..=root_usize) else {
            let count: u32 = node_count_u32(nodes.len())?;
            return Err(GateError::InvalidRootIndex {
                root_index: self.root.get(),
                node_count: count,
            });
        };
        let (lowered_nodes, remapped): (Vec<GateNode<P>>, Vec<NodeIndex>) =
            lower_nodes_slice(prefix)?;
        let prefix_count: u32 = node_count_u32(prefix.len())?;
        let lowered_root: NodeIndex = get_remapped_root(&remapped, self.root, prefix_count)?;
        simplify_gate_slice(
            &lowered_nodes,
            lowered_root,
            ComplementMode::Skip,
            limits,
            &mut push_node_plain,
        )
    }
}

impl<P, Storage> Gate<P, Storage>
where
    P: Clone + Eq,
    Storage: AsRef<[GateNode<P>]>,
{
    /// Simplifies the gate with structural DAG deduplication and complement laws (`P: Eq`).
    ///
    /// Preserves all 11 operators while merging identical leaves/subtrees and applying
    /// `And(x, Not(x)) -> False`, `Or(x, Not(x)) -> True`, and related identities.
    ///
    /// # Returns
    ///
    /// A newly compacted, deduplicated [`OwnedGate`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if validation limits are exceeded.
    pub fn simplify_eq(&self) -> Result<OwnedGate<P>, GateError> {
        self.simplify_eq_with_limits(ValidationLimits::DEFAULT)
    }

    /// Simplifies the gate with structural DAG deduplication and complement laws under explicit `limits`.
    ///
    /// # Parameters
    ///
    /// - `limits`: structural depth and node-count limits validated on the compacted output gate.
    ///
    /// # Returns
    ///
    /// A newly compacted, deduplicated [`OwnedGate`].
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if `limits` are exceeded.
    pub fn simplify_eq_with_limits(
        &self,
        limits: ValidationLimits,
    ) -> Result<OwnedGate<P>, GateError> {
        simplify_gate_slice(
            self.nodes.as_ref(),
            self.root,
            ComplementMode::Apply,
            limits,
            &mut push_node_eq,
        )
    }
}

impl<P, O, NodeStorage, RuleStorage> Policy<P, O, NodeStorage, RuleStorage>
where
    P: Clone,
    O: Clone,
    NodeStorage: AsRef<[GateNode<P>]>,
    RuleStorage: AsRef<[PolicyRule<O>]>,
{
    /// Simplifies every rule gate, drops constant-`False` rules, and prunes rules shadowed by an earlier constant-`True` rule.
    ///
    /// # Returns
    ///
    /// A newly compacted [`OwnedPolicy`] preserving exact `select_first` semantics.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if validation limits are exceeded.
    pub fn simplify(&self) -> Result<OwnedPolicy<P, O>, GateError> {
        self.simplify_with_limits(ValidationLimits::DEFAULT)
    }

    /// Simplifies every rule gate under explicit `limits`, drops constant-`False` rules, and prunes shadowed rules.
    ///
    /// # Parameters
    ///
    /// - `limits`: structural depth, node-count, and rule-count limits applied to the compacted output policy.
    ///
    /// # Returns
    ///
    /// A newly compacted [`OwnedPolicy`] preserving exact `select_first` semantics.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if `limits` are exceeded.
    pub fn simplify_with_limits(
        &self,
        limits: ValidationLimits,
    ) -> Result<OwnedPolicy<P, O>, GateError> {
        simplify_policy_parts(
            self.nodes.as_ref(),
            self.rules.as_ref(),
            &self.fallback,
            limits,
            ComplementMode::Skip,
            &mut push_node_plain,
        )
    }

    /// Lowers derived operators (`Nand`, `Nor`, `Implies`, `Xnor`) into `{True, False, Leaf, Not, And, Or, Xor}`, simplifies, and prunes constant/shadowed rules.
    ///
    /// # Returns
    ///
    /// A newly compacted canonical [`OwnedPolicy`] preserving exact `select_first` semantics.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if validation limits are exceeded.
    pub fn normalize(&self) -> Result<OwnedPolicy<P, O>, GateError> {
        self.normalize_with_limits(ValidationLimits::DEFAULT)
    }

    /// Lowers derived operators into `{True, False, Leaf, Not, And, Or, Xor}`, simplifies, and prunes under explicit `limits`.
    ///
    /// # Parameters
    ///
    /// - `limits`: structural depth, node-count, and rule-count limits applied to the compacted output policy.
    ///
    /// # Returns
    ///
    /// A newly compacted canonical [`OwnedPolicy`] preserving exact `select_first` semantics.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if `limits` are exceeded.
    pub fn normalize_with_limits(
        &self,
        limits: ValidationLimits,
    ) -> Result<OwnedPolicy<P, O>, GateError> {
        let rules: &[PolicyRule<O>] = self.rules.as_ref();
        if rules.is_empty() {
            return OwnedPolicy::from_parts(Vec::new(), Vec::new(), self.fallback.clone(), limits);
        }
        let nodes: &[GateNode<P>] = self.nodes.as_ref();
        let (lowered_nodes, remapped): (Vec<GateNode<P>>, Vec<NodeIndex>) =
            lower_nodes_slice(nodes)?;
        let total_nodes: u32 = node_count_u32(nodes.len())?;
        let mut lowered_rules: Vec<PolicyRule<O>> = Vec::with_capacity(rules.len());
        for rule in rules {
            let lowered_root: NodeIndex =
                get_remapped_root(&remapped, rule.gate_root, total_nodes)?;
            lowered_rules.push(PolicyRule::new(lowered_root, rule.outcome.clone()));
        }
        simplify_policy_parts(
            &lowered_nodes,
            &lowered_rules,
            &self.fallback,
            limits,
            ComplementMode::Skip,
            &mut push_node_plain,
        )
    }
}

impl<P, O, NodeStorage, RuleStorage> Policy<P, O, NodeStorage, RuleStorage>
where
    P: Clone + Eq,
    O: Clone,
    NodeStorage: AsRef<[GateNode<P>]>,
    RuleStorage: AsRef<[PolicyRule<O>]>,
{
    /// Simplifies every rule gate with DAG deduplication and complement laws (`P: Eq`), pruning constant/shadowed rules.
    ///
    /// # Returns
    ///
    /// A newly compacted, deduplicated [`OwnedPolicy`] preserving exact `select_first` semantics.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if validation limits are exceeded.
    pub fn simplify_eq(&self) -> Result<OwnedPolicy<P, O>, GateError> {
        self.simplify_eq_with_limits(ValidationLimits::DEFAULT)
    }

    /// Simplifies every rule gate with DAG deduplication and complement laws (`P: Eq`) under explicit `limits`.
    ///
    /// # Parameters
    ///
    /// - `limits`: structural depth, node-count, and rule-count limits applied to the compacted output policy.
    ///
    /// # Returns
    ///
    /// A newly compacted, deduplicated [`OwnedPolicy`] preserving exact `select_first` semantics.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if `limits` are exceeded.
    pub fn simplify_eq_with_limits(
        &self,
        limits: ValidationLimits,
    ) -> Result<OwnedPolicy<P, O>, GateError> {
        simplify_policy_parts(
            self.nodes.as_ref(),
            self.rules.as_ref(),
            &self.fallback,
            limits,
            ComplementMode::Apply,
            &mut push_node_eq,
        )
    }
}
