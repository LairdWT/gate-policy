//! Validated flat topological gate arenas (`Gate`, `GateRef`, and `ConstGate`).

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(not(feature = "alloc"))]
use crate::models::NO_ALLOC_VALIDATION_CAP;
use crate::models::{GateError, GateNode, NodeIndex, ValidationLimits};

/// Borrowed slice-backed validated gate arena usable in `const` and `#![no_std]` code.
pub type GateRef<'nodes, P> = Gate<P, &'nodes [GateNode<P>]>;

/// Fixed-array-backed validated gate arena usable in `const` and `#![no_std]` code.
pub type ConstGate<P, const N: usize> = Gate<P, [GateNode<P>; N]>;

#[cfg(feature = "alloc")]
/// Owned heap-backed validated gate arena.
pub type OwnedGate<P> = Gate<P, Vec<GateNode<P>>>;

/// Validated flat topological boolean gate arena.
///
/// Every child [`NodeIndex`] in `nodes` is strictly less than its parent's index,
/// guaranteeing acyclicity and bounded iterative depth.
#[derive(Debug)]
pub struct Gate<P, Storage> {
    /// Contiguous topological node storage.
    pub(crate) nodes: Storage,
    /// Index of the root node within `nodes`.
    pub(crate) root: NodeIndex,
    /// Pre-validated tree depth from `root` to the deepest reachable leaf.
    pub(crate) depth: u16,
    /// Marker retaining leaf type parameter `P` when storage is generic.
    pub(crate) _leaf_marker: core::marker::PhantomData<P>,
}

impl<P, Storage: Clone> Clone for Gate<P, Storage> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            nodes: self.nodes.clone(),
            root: self.root,
            depth: self.depth,
            _leaf_marker: core::marker::PhantomData,
        }
    }
}

impl<P, Storage: Copy> Copy for Gate<P, Storage> {}

impl<P, Storage: PartialEq> PartialEq for Gate<P, Storage> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.nodes == other.nodes && self.root == other.root && self.depth == other.depth
    }
}

impl<P, Storage: Eq> Eq for Gate<P, Storage> {}

impl<P, Storage: core::hash::Hash> core::hash::Hash for Gate<P, Storage> {
    #[inline]
    fn hash<StateHasher: core::hash::Hasher>(&self, state: &mut StateHasher) {
        self.nodes.hash(state);
        self.root.hash(state);
        self.depth.hash(state);
    }
}

/// Validates topological child ordering and `max_nodes` for a slice, allowing empty arenas.
///
/// # Parameters
///
/// - `nodes`: contiguous slice of [`GateNode`] entries.
/// - `limits`: structural node-count limit.
///
/// # Returns
///
/// The validated node count as `u32` (`0` when `nodes` is empty).
///
/// # Errors
///
/// Returns [`GateError`] if `nodes` exceeds `limits.max_nodes` or has a non-preceding child index.
pub(crate) fn validate_topology_only<P>(
    nodes: &[GateNode<P>],
    limits: ValidationLimits,
) -> Result<u32, GateError> {
    let node_count: u32 =
        u32::try_from(nodes.len()).map_err(|_conversion_error| GateError::CountOverflow)?;
    if node_count > limits.max_nodes {
        return Err(GateError::NodeLimitExceeded {
            count: node_count,
            max_nodes: limits.max_nodes,
        });
    }
    for (raw_index, node) in nodes.iter().enumerate() {
        let current_index: u32 =
            u32::try_from(raw_index).map_err(|_conversion_error| GateError::CountOverflow)?;
        validate_node_children(node, current_index)?;
    }
    Ok(node_count)
}

/// Validates a flat node slice against topological ordering, root bounds, and [`ValidationLimits::DEFAULT`].
///
/// # Parameters
///
/// - `nodes`: contiguous slice of [`GateNode`] entries.
/// - `root`: index of the root node within `nodes`.
///
/// # Returns
///
/// The validated tree depth from `root` when all invariants hold.
///
/// # Errors
///
/// Returns [`GateError`] when `nodes` is empty, exceeds [`ValidationLimits::DEFAULT`],
/// has a non-preceding child index, or has an out-of-bounds `root`.
pub fn validate_nodes<P>(nodes: &[GateNode<P>], root: NodeIndex) -> Result<u16, GateError> {
    validate_nodes_with_limits(nodes, root, ValidationLimits::DEFAULT)
}

/// Validates a flat node slice against topological ordering, root bounds, and explicit `limits`.
///
/// # Parameters
///
/// - `nodes`: contiguous slice of [`GateNode`] entries.
/// - `root`: index of the root node within `nodes`.
/// - `limits`: maximum permitted depth and node count.
///
/// # Returns
///
/// The validated tree depth from `root` when all invariants hold.
///
/// # Errors
///
/// Returns [`GateError`] when `nodes` is empty, exceeds `limits`, has a non-preceding
/// child index, or has an out-of-bounds `root`.
pub fn validate_nodes_with_limits<P>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
    limits: ValidationLimits,
) -> Result<u16, GateError> {
    if nodes.is_empty() {
        return Err(GateError::EmptyArena);
    }
    let node_count: u32 = validate_topology_only(nodes, limits)?;
    if root.get() >= node_count {
        return Err(GateError::InvalidRootIndex { root_index: root.get(), node_count });
    }
    compute_tree_depth(nodes, root, limits.max_depth)
}

impl<P, Storage> Gate<P, Storage>
where
    Storage: AsRef<[GateNode<P>]>,
{
    /// Validates `nodes` and constructs a [`Gate`] rooted at `root`.
    ///
    /// # Parameters
    ///
    /// - `nodes`: backing storage holding flat topological [`GateNode`] values.
    /// - `root`: index of the root node inside `nodes`.
    /// - `limits`: structural depth and node-count limits.
    ///
    /// # Returns
    ///
    /// A validated [`Gate`] whose evaluation cannot cycle or exceed `limits.max_depth`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if validation fails.
    pub fn from_parts(
        nodes: Storage,
        root: NodeIndex,
        limits: ValidationLimits,
    ) -> Result<Self, GateError> {
        let depth: u16 = validate_nodes_with_limits(nodes.as_ref(), root, limits)?;
        Ok(Self { nodes, root, depth, _leaf_marker: core::marker::PhantomData })
    }

    /// Validates `nodes` using [`ValidationLimits::DEFAULT`] and roots at the last node.
    ///
    /// # Parameters
    ///
    /// - `nodes`: non-empty backing storage holding topological [`GateNode`] values.
    ///
    /// # Returns
    ///
    /// A validated [`Gate`] rooted at the final element of `nodes`.
    ///
    /// # Errors
    ///
    /// Returns [`GateError`] if `nodes` is empty or fails topological validation.
    pub fn from_nodes(nodes: Storage) -> Result<Self, GateError> {
        let node_slice: &[GateNode<P>] = nodes.as_ref();
        let node_len: usize = node_slice.len();
        if node_len == 0 {
            return Err(GateError::EmptyArena);
        }
        let last_usize: usize = node_len.checked_sub(1).ok_or(GateError::EmptyArena)?;
        let last_index: u32 =
            u32::try_from(last_usize).map_err(|_conversion_error| GateError::CountOverflow)?;
        Self::from_parts(nodes, NodeIndex::new(last_index), ValidationLimits::DEFAULT)
    }

    /// Returns the underlying validated node slice.
    ///
    /// # Returns
    ///
    /// Borrowed slice of all [`GateNode`] values in topological order.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[GateNode<P>] {
        self.nodes.as_ref()
    }

    /// Returns the validated root [`NodeIndex`].
    ///
    /// # Returns
    ///
    /// The root index inside [`Self::nodes`].
    #[inline]
    #[must_use]
    pub const fn root(&self) -> NodeIndex {
        self.root
    }

    /// Returns the validated maximum depth of this gate.
    ///
    /// # Returns
    ///
    /// Tree depth from [`Self::root`] to the deepest leaf (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn depth(&self) -> u16 {
        self.depth
    }

    /// Size a caller-owned evaluation stack in a constant expression.
    ///
    /// # Returns
    ///
    /// The exact number of [`crate::EvalFrame`] entries required by this gate.
    #[inline]
    #[must_use]
    pub const fn required_scratch_len(&self) -> usize {
        crate::models::scratch_len(self.depth)
    }

    /// Returns a borrowed [`GateRef`] view over this gate's validated arena.
    ///
    /// # Returns
    ///
    /// A lightweight borrowed view sharing the same validated nodes, root, and depth.
    #[inline]
    #[must_use]
    pub fn as_ref_gate(&self) -> GateRef<'_, P> {
        Gate {
            nodes: self.nodes.as_ref(),
            root: self.root,
            depth: self.depth,
            _leaf_marker: core::marker::PhantomData,
        }
    }

    /// Returns `true` if any node reachable from [`Self::root`] is referenced by more than one edge.
    ///
    /// Use this check to decide whether memoized evaluation can skip repeated subexpressions.
    /// Unreachable nodes in the backing arena are ignored.
    ///
    /// # Returns
    ///
    /// `true` when the reachable subgraph contains at least one shared node, otherwise `false`.
    #[must_use]
    pub fn has_shared_nodes(&self) -> bool {
        #[cfg(feature = "alloc")]
        {
            has_shared_nodes_alloc(self.nodes.as_ref(), self.root)
        }
        #[cfg(not(feature = "alloc"))]
        {
            has_shared_nodes_no_alloc(self.nodes.as_ref(), self.root)
        }
    }

    /// Maps every leaf predicate in this arena through `map_leaf`, preserving exact topology and depth.
    ///
    /// # Parameters
    ///
    /// - `map_leaf`: fallible transform applied to each [`GateNode::Leaf`] in topological order.
    ///
    /// # Returns
    ///
    /// `Ok(OwnedGate<Q>)` with identical node indices, root, and validated depth.
    ///
    /// # Errors
    ///
    /// Propagates the first error `E` returned by `map_leaf` and stops mapping remaining nodes.
    #[cfg(feature = "alloc")]
    pub fn try_map_leaves<Q, E, F>(&self, mut map_leaf: F) -> Result<OwnedGate<Q>, E>
    where
        F: FnMut(&P) -> Result<Q, E>,
    {
        let source_nodes: &[GateNode<P>] = self.nodes.as_ref();
        let mut mapped_nodes: Vec<GateNode<Q>> = Vec::with_capacity(source_nodes.len());
        for node in source_nodes {
            let mapped: GateNode<Q> = match node {
                GateNode::True => GateNode::True,
                GateNode::False => GateNode::False,
                GateNode::Leaf(predicate) => GateNode::Leaf(map_leaf(predicate)?),
                GateNode::Not(child) => GateNode::Not(*child),
                GateNode::And(left, right) => GateNode::And(*left, *right),
                GateNode::Or(left, right) => GateNode::Or(*left, *right),
                GateNode::Xor(left, right) => GateNode::Xor(*left, *right),
                GateNode::Nand(left, right) => GateNode::Nand(*left, *right),
                GateNode::Nor(left, right) => GateNode::Nor(*left, *right),
                GateNode::Implies(left, right) => GateNode::Implies(*left, *right),
                GateNode::Xnor(left, right) => GateNode::Xnor(*left, *right),
            };
            mapped_nodes.push(mapped);
        }
        Ok(Gate::from_validated_unchecked(
            mapped_nodes,
            self.root,
            self.depth,
        ))
    }

    /// Constructs a [`Gate`] from already-validated internal parts.
    #[inline]
    pub(crate) const fn from_validated_unchecked(
        nodes: Storage,
        root: NodeIndex,
        depth: u16,
    ) -> Self {
        Self { nodes, root, depth, _leaf_marker: core::marker::PhantomData }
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

/// Validates all child references of `node` at `current_index`.
fn validate_node_children<P>(node: &GateNode<P>, current_index: u32) -> Result<(), GateError> {
    match node_children(node) {
        NodeChildren::None => Ok(()),
        NodeChildren::Unary(child) => validate_child_index(current_index, child),
        NodeChildren::Binary(left, right) => {
            validate_child_index(current_index, left)?;
            validate_child_index(current_index, right)
        }
    }
}

/// Computes exact tree depth from `root` while enforcing `max_depth`.
fn compute_tree_depth<P>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
    max_depth: u16,
) -> Result<u16, GateError> {
    if max_depth == 0 {
        return Err(GateError::DepthLimitExceeded { depth: 1, max_depth });
    }
    #[cfg(feature = "alloc")]
    {
        compute_depth_alloc(nodes, root, max_depth)
    }
    #[cfg(not(feature = "alloc"))]
    {
        compute_depth_no_alloc(nodes, root, max_depth)
    }
}

/// Marks nodes reachable from `root` in linear time using an explicit stack.
#[cfg(feature = "alloc")]
fn mark_reachable<P>(nodes: &[GateNode<P>], root: NodeIndex) -> Result<Vec<bool>, GateError> {
    let root_usize: usize =
        usize::try_from(root.get()).map_err(|_conversion_error| GateError::CountOverflow)?;
    let reachable_len: usize = root_usize.checked_add(1).ok_or(GateError::CountOverflow)?;
    let mut reachable: Vec<bool> = Vec::new();
    reachable.resize(reachable_len, false);
    let root_flag: &mut bool = reachable
        .get_mut(root_usize)
        .ok_or(GateError::CountOverflow)?;
    *root_flag = true;
    let mut stack: Vec<NodeIndex> = Vec::new();
    stack.push(root);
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

/// Computes the depth of one reachable node from already-computed child depths.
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

/// Computes exact reachable depth bottom-up with heap-allocated scratch tables.
#[cfg(feature = "alloc")]
fn compute_depth_alloc<P>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
    max_depth: u16,
) -> Result<u16, GateError> {
    let reachable: Vec<bool> = mark_reachable(nodes, root)?;
    let mut depths: Vec<u16> = alloc::vec![0_u16; reachable.len()];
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
    let root_usize: usize =
        usize::try_from(root.get()).map_err(|_conversion_error| GateError::CountOverflow)?;
    let root_depth: u16 = *depths.get(root_usize).ok_or(GateError::CountOverflow)?;
    Ok(root_depth)
}

/// Computes exact reachable depth bottom-up using a fixed `NO_ALLOC_VALIDATION_CAP` scratch table.
#[cfg(not(feature = "alloc"))]
fn compute_depth_no_alloc<P>(
    nodes: &[GateNode<P>],
    root: NodeIndex,
    max_depth: u16,
) -> Result<u16, GateError> {
    let root_usize: usize =
        usize::try_from(root.get()).map_err(|_conversion_error| GateError::CountOverflow)?;
    let required_len: usize = root_usize.checked_add(1).ok_or(GateError::CountOverflow)?;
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
    let root_depth: u16 = *depths.get(root_usize).ok_or(GateError::CountOverflow)?;
    if root_depth > max_depth {
        return Err(GateError::DepthLimitExceeded { depth: root_depth, max_depth });
    }
    Ok(root_depth)
}

/// Checks whether any reachable node from `root` has more than one incoming edge (heap-backed).
#[cfg(feature = "alloc")]
fn has_shared_nodes_alloc<P>(nodes: &[GateNode<P>], root: NodeIndex) -> bool {
    let Ok(root_usize): Result<usize, core::num::TryFromIntError> = usize::try_from(root.get())
    else {
        return false;
    };
    let Some(seen_len): Option<usize> = root_usize.checked_add(1) else {
        return false;
    };
    let mut seen: Vec<bool> = alloc::vec![false; seen_len];
    let Some(root_flag): Option<&mut bool> = seen.get_mut(root_usize) else {
        return false;
    };
    *root_flag = true;
    let mut stack: Vec<NodeIndex> = Vec::new();
    stack.push(root);
    while let Some(current) = stack.pop() {
        let Ok(current_usize): Result<usize, core::num::TryFromIntError> =
            usize::try_from(current.get())
        else {
            return false;
        };
        let Some(node): Option<&GateNode<P>> = nodes.get(current_usize) else {
            return false;
        };
        let (first_child, second_child): (Option<NodeIndex>, Option<NodeIndex>) = node.children();
        if let Some(child) = first_child
            && visit_child_alloc(&mut seen, &mut stack, child)
        {
            return true;
        }
        if let Some(child) = second_child
            && visit_child_alloc(&mut seen, &mut stack, child)
        {
            return true;
        }
    }
    false
}

/// Marks `child` seen and pushes it, returning `true` when `child` was already seen.
#[cfg(feature = "alloc")]
fn visit_child_alloc(seen: &mut [bool], stack: &mut Vec<NodeIndex>, child: NodeIndex) -> bool {
    let Ok(child_usize): Result<usize, core::num::TryFromIntError> = usize::try_from(child.get())
    else {
        return false;
    };
    let Some(flag): Option<&mut bool> = seen.get_mut(child_usize) else {
        return false;
    };
    if *flag {
        return true;
    }
    *flag = true;
    stack.push(child);
    false
}

/// Checks whether any reachable node from `root` has more than one incoming edge (`no_std`).
#[cfg(not(feature = "alloc"))]
fn has_shared_nodes_no_alloc<P>(nodes: &[GateNode<P>], root: NodeIndex) -> bool {
    let Ok(root_usize): Result<usize, core::num::TryFromIntError> = usize::try_from(root.get())
    else {
        return false;
    };
    let mut seen: [bool; NO_ALLOC_VALIDATION_CAP] = [false; NO_ALLOC_VALIDATION_CAP];
    let mut stack: [NodeIndex; NO_ALLOC_VALIDATION_CAP] =
        [NodeIndex::new(0); NO_ALLOC_VALIDATION_CAP];
    let Some(root_flag): Option<&mut bool> = seen.get_mut(root_usize) else {
        return false;
    };
    *root_flag = true;
    let Some(first_slot): Option<&mut NodeIndex> = stack.get_mut(0) else {
        return false;
    };
    *first_slot = root;
    let mut stack_len: usize = 1;
    while let Some(top_index) = stack_len.checked_sub(1) {
        stack_len = top_index;
        let Some(current): Option<&NodeIndex> = stack.get(top_index) else {
            return false;
        };
        let Ok(current_usize): Result<usize, core::num::TryFromIntError> =
            usize::try_from(current.get())
        else {
            return false;
        };
        let Some(node): Option<&GateNode<P>> = nodes.get(current_usize) else {
            return false;
        };
        let (first_child, second_child): (Option<NodeIndex>, Option<NodeIndex>) = node.children();
        if let Some(child) = first_child
            && visit_child_no_alloc(&mut seen, &mut stack, &mut stack_len, child)
        {
            return true;
        }
        if let Some(child) = second_child
            && visit_child_no_alloc(&mut seen, &mut stack, &mut stack_len, child)
        {
            return true;
        }
    }
    false
}

/// Marks `child` seen and pushes it onto the fixed stack, returning `true` if already seen.
#[cfg(not(feature = "alloc"))]
fn visit_child_no_alloc(
    seen: &mut [bool],
    stack: &mut [NodeIndex],
    stack_len: &mut usize,
    child: NodeIndex,
) -> bool {
    let Ok(child_usize): Result<usize, core::num::TryFromIntError> = usize::try_from(child.get())
    else {
        return false;
    };
    let Some(flag): Option<&mut bool> = seen.get_mut(child_usize) else {
        return false;
    };
    if *flag {
        return true;
    }
    *flag = true;
    let Some(slot): Option<&mut NodeIndex> = stack.get_mut(*stack_len) else {
        return false;
    };
    *slot = child;
    *stack_len = stack_len.saturating_add(1);
    false
}
