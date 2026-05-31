"""
test_30_parallel_boolean.py — Parallel boolean tree engine tests.

Tests BooleanTree, BooleanNode from
forgecad.kernel.forge_kernel_parallel_boolean.

Coverage
--------
Group A — BooleanTree construction (4): add_leaf stores mesh, add_operation stores
          op and children, root_id set, BooleanNode fields correct
Group B — topological ordering     (3): _topological_order leaves before root,
          _independent_groups level-0 = leaves, level-1 = nodes with leaf children
Group C — sequential evaluation    (5): single leaf returns mesh unchanged,
          union of two boxes has vertices, difference returns mesh,
          result verts/tris are numpy arrays, empty tree returns empty mesh
Group D — parallel evaluation      (5): parallel result matches sequential,
          asyncio.run works, max_workers accepted, 3-level tree parallel,
          single-leaf tree parallel
Group E — edge cases               (3): union of overlapping mesh, tree with
          only leaf (no operation), n-ary union of 4 leaves

Total: 20 tests.
"""

from __future__ import annotations

import asyncio
import pytest
import numpy as np

from forgecad.kernel.forge_kernel_parallel_boolean import BooleanTree, BooleanNode
from forgecad.kernel.forge_kernel_mesh_ops import box

pytestmark = [pytest.mark.forgekernel_only]


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_two_box_tree(offset: float = 10.0) -> BooleanTree:
    """Build a simple union tree: two non-overlapping boxes."""
    v1, t1 = box(2, 2, 2)
    v2, t2 = box(2, 2, 2)
    v2 = v2 + np.array([offset, 0.0, 0.0])
    tree = BooleanTree()
    tree.add_leaf('a', v1, t1)
    tree.add_leaf('b', v2, t2)
    tree.add_operation('root', 'union', ['a', 'b'])
    tree.root_id = 'root'
    return tree, v1, t1, v2, t2


# ═══════════════════════════════════════════════════════════════════════════════
# Group A — BooleanTree construction
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_add_leaf_stores_mesh():
    """add_leaf stores verts and tris in the BooleanNode."""
    v, t = box(1, 1, 1)
    tree = BooleanTree()
    tree.add_leaf('leaf0', v, t)
    node = tree.nodes['leaf0']
    assert node is not None
    assert node.verts is not None
    assert node.tris is not None
    assert isinstance(node.verts, np.ndarray)
    assert isinstance(node.tris, np.ndarray)
    assert np.allclose(node.verts, v)


@pytest.mark.analytical
def test_add_operation_stores_op_and_children():
    """add_operation stores op type and child IDs in the BooleanNode."""
    v, t = box(1, 1, 1)
    tree = BooleanTree()
    tree.add_leaf('a', v, t)
    tree.add_leaf('b', v, t)
    tree.add_operation('op', 'union', ['a', 'b'])
    node = tree.nodes['op']
    assert node.op == 'union'
    assert 'a' in node.children
    assert 'b' in node.children


@pytest.mark.analytical
def test_add_operation_sets_root_id():
    """add_operation sets tree.root_id to the new operation node."""
    v, t = box(1, 1, 1)
    tree = BooleanTree()
    tree.add_leaf('a', v, t)
    tree.add_leaf('b', v, t)
    tree.add_operation('root', 'union', ['a', 'b'])
    assert tree.root_id == 'root'


@pytest.mark.analytical
def test_boolean_node_fields():
    """BooleanNode has the expected fields with correct types."""
    node = BooleanNode(id='test', op='leaf')
    assert node.id == 'test'
    assert node.op == 'leaf'
    assert isinstance(node.children, list)
    assert node.verts is None
    assert node.tris is None
    assert node.result_verts is None
    assert node.result_tris is None
    assert node.done is False


# ═══════════════════════════════════════════════════════════════════════════════
# Group B — topological ordering
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_topological_order_leaves_before_root():
    """_topological_order returns leaf nodes before the root operation node."""
    tree, _, _, _, _ = _make_two_box_tree()
    order = tree._topological_order()
    root_idx = order.index('root')
    a_idx = order.index('a')
    b_idx = order.index('b')
    assert a_idx < root_idx, f"Leaf 'a' (idx {a_idx}) should come before root (idx {root_idx})"
    assert b_idx < root_idx, f"Leaf 'b' (idx {b_idx}) should come before root (idx {root_idx})"


@pytest.mark.analytical
def test_independent_groups_level_zero_are_leaves():
    """_independent_groups level 0 contains all leaf nodes."""
    tree, _, _, _, _ = _make_two_box_tree()
    groups = tree._independent_groups()
    assert len(groups) >= 1
    level_0 = groups[0]
    for nid in level_0:
        node = tree.nodes[nid]
        assert node.op == 'leaf', (
            f"Level-0 group contains non-leaf node '{nid}' with op='{node.op}'"
        )
    # Both leaves should be in level 0
    assert 'a' in level_0, "'a' leaf not in level-0 group"
    assert 'b' in level_0, "'b' leaf not in level-0 group"


@pytest.mark.analytical
def test_independent_groups_level_one_has_operation():
    """_independent_groups level 1 contains the operation node (whose children are leaves)."""
    tree, _, _, _, _ = _make_two_box_tree()
    groups = tree._independent_groups()
    assert len(groups) >= 2, f"Expected at least 2 levels, got {len(groups)}"
    level_1 = groups[1]
    assert 'root' in level_1, f"'root' operation not in level-1 group: {level_1}"


# ═══════════════════════════════════════════════════════════════════════════════
# Group C — sequential evaluation
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_sequential_single_leaf_returns_mesh():
    """evaluate_sequential with a single leaf returns that leaf's mesh."""
    v, t = box(2, 2, 2)
    tree = BooleanTree()
    tree.add_leaf('only', v, t)
    tree.root_id = 'only'
    rv, rt = tree.evaluate_sequential()
    assert isinstance(rv, np.ndarray)
    assert isinstance(rt, np.ndarray)
    assert np.allclose(rv, v), "Single-leaf sequential result verts don't match"


@pytest.mark.analytical
def test_sequential_union_two_boxes_has_vertices():
    """evaluate_sequential union of two non-overlapping boxes produces a mesh."""
    tree, _, _, _, _ = _make_two_box_tree()
    rv, rt = tree.evaluate_sequential()
    assert len(rv) > 0, "Sequential union returned empty vertex array"
    assert len(rt) > 0, "Sequential union returned empty triangle array"


@pytest.mark.analytical
def test_sequential_difference_returns_mesh():
    """evaluate_sequential with 'difference' op returns a non-empty mesh."""
    v1, t1 = box(5, 5, 5)
    v2, t2 = box(2, 2, 2)
    v2 = v2 + np.array([1.0, 1.0, 1.0])  # inside v1
    tree = BooleanTree()
    tree.add_leaf('base', v1, t1)
    tree.add_leaf('cutter', v2, t2)
    tree.add_operation('result', 'difference', ['base', 'cutter'])
    tree.root_id = 'result'
    rv, rt = tree.evaluate_sequential()
    # Result should have at least as many vertices as base (graceful degradation fallback)
    assert len(rv) >= len(v1), (
        f"Difference result has fewer vertices than base: {len(rv)} < {len(v1)}"
    )


@pytest.mark.analytical
def test_sequential_result_are_numpy_arrays():
    """evaluate_sequential returns (np.ndarray, np.ndarray)."""
    tree, _, _, _, _ = _make_two_box_tree()
    rv, rt = tree.evaluate_sequential()
    assert isinstance(rv, np.ndarray), f"result_verts is {type(rv)}, expected ndarray"
    assert isinstance(rt, np.ndarray), f"result_tris is {type(rt)}, expected ndarray"


@pytest.mark.analytical
def test_sequential_empty_tree_returns_empty_mesh():
    """evaluate_sequential on a tree with no root returns an empty mesh."""
    tree = BooleanTree()
    rv, rt = tree.evaluate_sequential()
    assert len(rv) == 0, f"Expected empty verts for empty tree, got {len(rv)}"
    assert len(rt) == 0, f"Expected empty tris for empty tree, got {len(rt)}"


# ═══════════════════════════════════════════════════════════════════════════════
# Group D — parallel evaluation
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_parallel_matches_sequential():
    """evaluate_parallel produces same shape result as evaluate_sequential."""
    v1, t1 = box(5, 5, 5)
    v2, t2 = box(5, 5, 5)
    v2 = v2 + np.array([10.0, 0.0, 0.0])

    # Sequential tree
    tree_seq = BooleanTree()
    tree_seq.add_leaf('a', v1, t1)
    tree_seq.add_leaf('b', v2, t2)
    tree_seq.add_operation('root', 'union', ['a', 'b'])
    tree_seq.root_id = 'root'
    rv_seq, rt_seq = tree_seq.evaluate_sequential()

    # Parallel tree (fresh build, nodes consumed after evaluate)
    tree_par = BooleanTree()
    tree_par.add_leaf('a', v1, t1)
    tree_par.add_leaf('b', v2, t2)
    tree_par.add_operation('root', 'union', ['a', 'b'])
    tree_par.root_id = 'root'
    rv_par, rt_par = asyncio.run(tree_par.evaluate_parallel())

    assert rv_seq.shape == rv_par.shape, (
        f"Sequential shape {rv_seq.shape} != parallel shape {rv_par.shape}"
    )
    assert rt_seq.shape == rt_par.shape, (
        f"Sequential tris shape {rt_seq.shape} != parallel tris shape {rt_par.shape}"
    )


@pytest.mark.analytical
def test_parallel_asyncio_run_works():
    """asyncio.run(evaluate_parallel()) completes without error."""
    tree, _, _, _, _ = _make_two_box_tree()
    # Rebuild (original tree is consumed after sequential)
    v1, t1 = box(2, 2, 2)
    v2, t2 = box(2, 2, 2)
    v2 = v2 + np.array([10.0, 0.0, 0.0])
    tree2 = BooleanTree()
    tree2.add_leaf('a', v1, t1)
    tree2.add_leaf('b', v2, t2)
    tree2.add_operation('root', 'union', ['a', 'b'])
    tree2.root_id = 'root'

    try:
        rv, rt = asyncio.run(tree2.evaluate_parallel())
    except Exception as e:
        pytest.fail(f"evaluate_parallel raised: {e}")

    assert len(rv) > 0
    assert len(rt) > 0


@pytest.mark.analytical
def test_parallel_max_workers_accepted():
    """evaluate_parallel accepts max_workers parameter without error."""
    v1, t1 = box(1, 1, 1)
    v2, t2 = box(1, 1, 1)
    v2 = v2 + np.array([5.0, 0.0, 0.0])
    tree = BooleanTree()
    tree.add_leaf('a', v1, t1)
    tree.add_leaf('b', v2, t2)
    tree.add_operation('root', 'union', ['a', 'b'])
    tree.root_id = 'root'

    try:
        rv, rt = asyncio.run(tree.evaluate_parallel(max_workers=2))
    except Exception as e:
        pytest.fail(f"evaluate_parallel(max_workers=2) raised: {e}")

    assert isinstance(rv, np.ndarray)
    assert isinstance(rt, np.ndarray)


@pytest.mark.analytical
def test_parallel_three_level_tree():
    """Parallel evaluation is correct for a 3-level tree: ((A∪B)∪(C∪D))."""
    v1, t1 = box(2, 2, 2)
    v2, t2 = box(2, 2, 2)
    v3, t3 = box(2, 2, 2)
    v4, t4 = box(2, 2, 2)
    v2 = v2 + np.array([10.0, 0.0, 0.0])
    v3 = v3 + np.array([20.0, 0.0, 0.0])
    v4 = v4 + np.array([30.0, 0.0, 0.0])

    tree = BooleanTree()
    tree.add_leaf('a', v1, t1)
    tree.add_leaf('b', v2, t2)
    tree.add_leaf('c', v3, t3)
    tree.add_leaf('d', v4, t4)
    tree.add_operation('ab', 'union', ['a', 'b'])
    tree.add_operation('cd', 'union', ['c', 'd'])
    tree.add_operation('root', 'union', ['ab', 'cd'])
    tree.root_id = 'root'

    try:
        rv, rt = asyncio.run(tree.evaluate_parallel())
    except Exception as e:
        pytest.fail(f"3-level tree parallel evaluation raised: {e}")

    assert len(rv) > 0, "3-level parallel tree returned empty mesh"


@pytest.mark.analytical
def test_parallel_single_leaf_tree():
    """evaluate_parallel on a single-leaf tree returns that leaf's mesh."""
    v, t = box(3, 3, 3)
    tree = BooleanTree()
    tree.add_leaf('only', v, t)
    tree.root_id = 'only'

    rv, rt = asyncio.run(tree.evaluate_parallel())
    assert np.allclose(rv, v), "Single-leaf parallel result verts don't match"


# ═══════════════════════════════════════════════════════════════════════════════
# Group E — edge cases
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_union_same_mesh_twice():
    """Union of a mesh with itself returns a valid (possibly duplicate) mesh."""
    v, t = box(1, 1, 1)
    tree = BooleanTree()
    tree.add_leaf('a', v, t)
    tree.add_leaf('b', v.copy(), t.copy())
    tree.add_operation('root', 'union', ['a', 'b'])
    tree.root_id = 'root'

    try:
        rv, rt = tree.evaluate_sequential()
    except Exception as e:
        pytest.fail(f"Union of same mesh twice raised: {e}")

    assert len(rv) > 0, "Union of same mesh returned empty vertex array"
    assert isinstance(rv, np.ndarray)


@pytest.mark.analytical
def test_tree_with_only_leaf_no_operation():
    """A tree with only a leaf node and root_id pointing to it is valid."""
    v, t = box(2, 2, 2)
    tree = BooleanTree()
    tree.add_leaf('solo', v, t)
    tree.root_id = 'solo'

    rv_seq, rt_seq = tree.evaluate_sequential()
    assert np.allclose(rv_seq, v), "Leaf-only sequential result wrong"

    # Rebuild for parallel
    tree2 = BooleanTree()
    tree2.add_leaf('solo', v, t)
    tree2.root_id = 'solo'
    rv_par, rt_par = asyncio.run(tree2.evaluate_parallel())
    assert np.allclose(rv_par, v), "Leaf-only parallel result wrong"


@pytest.mark.analytical
def test_n_ary_union_four_leaves():
    """Union of 4 leaves all combined into one operation returns non-empty mesh."""
    meshes = []
    for i in range(4):
        v, t = box(1, 1, 1)
        v = v + np.array([float(i) * 5.0, 0.0, 0.0])
        meshes.append((v, t))

    tree = BooleanTree()
    for i, (v, t) in enumerate(meshes):
        tree.add_leaf(f'leaf{i}', v, t)
    # Single 4-child union (n-ary)
    tree.add_operation('root', 'union', ['leaf0', 'leaf1', 'leaf2', 'leaf3'])
    tree.root_id = 'root'

    try:
        rv, rt = tree.evaluate_sequential()
    except Exception as e:
        pytest.fail(f"4-leaf n-ary union raised: {e}")

    # Should have at least as many vertices as one of the input boxes
    assert len(rv) >= len(meshes[0][0]), (
        f"4-leaf union too few vertices: {len(rv)}"
    )
    assert isinstance(rv, np.ndarray)
    assert isinstance(rt, np.ndarray)
