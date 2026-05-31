"""
Tests for forge_kernel_csg_tree.py — Lazy SHA-256-cached CSG evaluation tree.
"""

from __future__ import annotations

import numpy as np
import pytest

from forgecad.kernel.forge_kernel_csg_tree import (
    CSGTree,
    CSGTreeEngine,
    deserialize_tree,
    serialize_tree,
)

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ──────────────────────────────────────────────────────────────────────────────

def make_leaf_mesh():
    """Return a simple closed tetrahedron as (verts, tris) with outward-facing winding.

    Sprint-3 fix: the original winding had two inverted faces — manifold3d
    silently produced an empty solid, which only "passed" the union/diff
    tests while the boolean engine silently fell back to mesh-concatenation.
    Now that _real_boolean re-raises instead of swallowing, the fixtures
    need to be real closed manifolds.
    """
    v = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 0.5, 1]], dtype=float)
    t = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=int)
    return v, t


def make_leaf_mesh_b():
    """Return a second distinct tetrahedron (offset), outward-facing winding."""
    v = np.array([[2, 0, 0], [3, 0, 0], [2.5, 1, 0], [2.5, 0.5, 1]], dtype=float)
    t = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=int)
    return v, t


# ──────────────────────────────────────────────────────────────────────────────
# CSGTree — leaf operations
# ──────────────────────────────────────────────────────────────────────────────

class TestCSGTreeLeaf:

    def test_add_leaf_returns_string_id(self):
        """CSGTree.add_leaf: must return a non-empty string node id."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        node_id = tree.add_leaf(v, t)
        assert isinstance(node_id, str)
        assert len(node_id) > 0

    def test_add_leaf_stores_verts(self):
        """add_leaf: stored verts must match input verts."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        node_id = tree.add_leaf(v, t)
        node = tree._nodes[node_id]
        np.testing.assert_array_equal(node.verts, v)

    def test_add_leaf_stores_tris(self):
        """add_leaf: stored tris must match input tris."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        node_id = tree.add_leaf(v, t)
        node = tree._nodes[node_id]
        np.testing.assert_array_equal(node.tris, t)

    def test_evaluate_leaf_returns_tuple(self):
        """CSGTree.evaluate: leaf node must return a (verts, tris) tuple."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        node_id = tree.add_leaf(v, t)
        result = tree.evaluate(node_id)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_evaluate_leaf_verts_match(self):
        """CSGTree.evaluate: leaf result verts must match the input verts."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        node_id = tree.add_leaf(v, t)
        rv, rt = tree.evaluate(node_id)
        np.testing.assert_array_equal(rv, v)

    def test_evaluate_leaf_non_empty(self):
        """CSGTree.evaluate: leaf result must be a non-empty mesh."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        node_id = tree.add_leaf(v, t)
        rv, rt = tree.evaluate(node_id)
        assert len(rv) > 0
        assert len(rt) > 0


# ──────────────────────────────────────────────────────────────────────────────
# CSGTree — boolean operations
# ──────────────────────────────────────────────────────────────────────────────

class TestCSGTreeOps:

    def _two_leaves(self):
        tree = CSGTree()
        va, ta = make_leaf_mesh()
        vb, tb = make_leaf_mesh_b()
        id_a = tree.add_leaf(va, ta)
        id_b = tree.add_leaf(vb, tb)
        return tree, id_a, id_b

    def test_add_union_returns_string(self):
        """CSGTree.add_union: must return a string node id."""
        tree, id_a, id_b = self._two_leaves()
        uid = tree.add_union(id_a, id_b)
        assert isinstance(uid, str)
        assert len(uid) > 0

    def test_add_difference_returns_string(self):
        """CSGTree.add_difference: must return a string node id."""
        tree, id_a, id_b = self._two_leaves()
        did = tree.add_difference(id_a, id_b)
        assert isinstance(did, str)

    def test_add_intersection_returns_string(self):
        """CSGTree.add_intersection: must return a string node id."""
        tree, id_a, id_b = self._two_leaves()
        iid = tree.add_intersection(id_a, id_b)
        assert isinstance(iid, str)

    def test_evaluate_union_non_empty(self):
        """CSGTree.evaluate: union result must be non-empty."""
        tree, id_a, id_b = self._two_leaves()
        uid = tree.add_union(id_a, id_b)
        verts, tris = tree.evaluate(uid)
        assert len(verts) > 0
        assert len(tris) > 0

    def test_evaluate_difference_non_empty(self):
        """CSGTree.evaluate: difference result must be non-empty."""
        tree, id_a, id_b = self._two_leaves()
        did = tree.add_difference(id_a, id_b)
        verts, tris = tree.evaluate(did)
        assert len(verts) > 0

    def test_depth_two_union_of_union(self):
        """Tree depth 2: union(union(A, B), C) evaluates correctly."""
        tree = CSGTree()
        va, ta = make_leaf_mesh()
        vb, tb = make_leaf_mesh_b()
        vc = va + np.array([5.0, 0.0, 0.0])
        id_a = tree.add_leaf(va, ta)
        id_b = tree.add_leaf(vb, tb)
        id_c = tree.add_leaf(vc, ta)
        id_ab = tree.add_union(id_a, id_b)
        id_abc = tree.add_union(id_ab, id_c)
        verts, tris = tree.evaluate(id_abc)
        assert len(verts) > 0
        assert len(tris) > 0


# ──────────────────────────────────────────────────────────────────────────────
# CSGTree — update and invalidation
# ──────────────────────────────────────────────────────────────────────────────

class TestCSGTreeUpdate:

    def test_update_leaf_changes_mesh(self):
        """CSGTree.update_leaf: after update, evaluate returns new verts."""
        tree = CSGTree()
        v_orig, t = make_leaf_mesh()
        node_id = tree.add_leaf(v_orig, t)
        # First evaluation
        tree.evaluate(node_id)
        # Update with shifted mesh
        v_new = v_orig + np.array([10.0, 0.0, 0.0])
        tree.update_leaf(node_id, v_new, t)
        rv, _ = tree.evaluate(node_id)
        np.testing.assert_array_equal(rv, v_new)

    def test_update_leaf_invalidates_parent(self):
        """CSGTree.update_leaf: parent node must be dirty after updating a leaf."""
        tree = CSGTree()
        va, ta = make_leaf_mesh()
        vb, tb = make_leaf_mesh_b()
        id_a = tree.add_leaf(va, ta)
        id_b = tree.add_leaf(vb, tb)
        uid = tree.add_union(id_a, id_b)
        # Evaluate to populate cache
        tree.evaluate(uid)
        assert not tree._nodes[uid]._dirty  # should be clean after evaluate
        # Update leaf A
        v_new = va + np.array([1.0, 0.0, 0.0])
        tree.update_leaf(id_a, v_new, ta)
        assert tree._nodes[uid]._dirty  # parent must be dirty again

    def test_invalidate_marks_node_dirty(self):
        """CSGTree.invalidate: target node must be dirty afterward."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        node_id = tree.add_leaf(v, t)
        tree.evaluate(node_id)  # clears dirty flag
        assert not tree._nodes[node_id]._dirty
        tree.invalidate(node_id)
        assert tree._nodes[node_id]._dirty

    def test_invalidate_propagates_to_ancestors(self):
        """CSGTree.invalidate: ancestor nodes must also be dirty after invalidation."""
        tree = CSGTree()
        va, ta = make_leaf_mesh()
        vb, tb = make_leaf_mesh_b()
        id_a = tree.add_leaf(va, ta)
        id_b = tree.add_leaf(vb, tb)
        uid = tree.add_union(id_a, id_b)
        tree.evaluate(uid)
        # Invalidate child
        tree.invalidate(id_a)
        assert tree._nodes[uid]._dirty


# ──────────────────────────────────────────────────────────────────────────────
# CSGTree — caching
# ──────────────────────────────────────────────────────────────────────────────

class TestCSGTreeCache:

    def test_get_stats_returns_dict_with_nodes(self):
        """CSGTree.get_stats: must return dict with 'nodes' key."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        tree.add_leaf(v, t)
        stats = tree.get_stats()
        assert isinstance(stats, dict)
        assert "nodes" in stats

    def test_get_stats_nodes_count(self):
        """CSGTree.get_stats: 'nodes' count matches actual added nodes."""
        tree = CSGTree()
        va, ta = make_leaf_mesh()
        vb, tb = make_leaf_mesh_b()
        id_a = tree.add_leaf(va, ta)
        id_b = tree.add_leaf(vb, tb)
        tree.add_union(id_a, id_b)
        stats = tree.get_stats()
        assert stats["nodes"] == 3

    def test_cache_hit_increments_on_second_evaluate(self):
        """CSGTree: second evaluate of same node increments cache_hits."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        node_id = tree.add_leaf(v, t)
        # First eval: miss
        tree.evaluate(node_id)
        hits_before = tree._cache_hits
        # Second eval: hit
        tree.evaluate(node_id)
        assert tree._cache_hits == hits_before + 1

    def test_cache_miss_after_update_leaf(self):
        """After update_leaf + re-evaluate, cache_misses increments (not hits)."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        node_id = tree.add_leaf(v, t)
        tree.evaluate(node_id)  # first miss
        misses_before = tree._cache_misses
        # Update forces dirty
        v_new = v + np.array([1.0, 0.0, 0.0])
        tree.update_leaf(node_id, v_new, t)
        tree.evaluate(node_id)  # should be another miss
        assert tree._cache_misses > misses_before


# ──────────────────────────────────────────────────────────────────────────────
# CSGTree — serialisation
# ──────────────────────────────────────────────────────────────────────────────

class TestCSGTreeSerialization:

    def test_serialize_returns_dict(self):
        """CSGTree.to_dict / serialize_tree: must return a dict."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        tree.add_leaf(v, t)
        data = serialize_tree(tree)
        assert isinstance(data, dict)

    def test_serialize_has_nodes_key(self):
        """serialize_tree output must contain a 'nodes' key."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        tree.add_leaf(v, t)
        data = serialize_tree(tree)
        assert "nodes" in data

    def test_deserialize_round_trip_node_count(self):
        """serialize/deserialize round-trip: node count must be preserved."""
        tree = CSGTree()
        va, ta = make_leaf_mesh()
        vb, tb = make_leaf_mesh_b()
        id_a = tree.add_leaf(va, ta)
        id_b = tree.add_leaf(vb, tb)
        tree.add_union(id_a, id_b)
        data = serialize_tree(tree)
        tree2 = deserialize_tree(data)
        assert len(tree2._nodes) == len(tree._nodes)

    def test_deserialize_round_trip_leaf_verts(self):
        """serialize/deserialize: leaf verts must survive the round-trip."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        node_id = tree.add_leaf(v, t)
        data = serialize_tree(tree)
        tree2 = deserialize_tree(data)
        # Find the leaf node by iterating (ids are UUIDs, preserved in serialization)
        node = tree2._nodes[node_id]
        np.testing.assert_array_equal(node.verts, v)

    def test_deserialize_round_trip_evaluate(self):
        """deserialize: re-evaluating a leaf after round-trip returns correct verts."""
        tree = CSGTree()
        v, t = make_leaf_mesh()
        node_id = tree.add_leaf(v, t)
        data = serialize_tree(tree)
        tree2 = deserialize_tree(data)
        rv, _ = tree2.evaluate(node_id)
        np.testing.assert_array_equal(rv, v)


# ──────────────────────────────────────────────────────────────────────────────
# CSGTreeEngine
# ──────────────────────────────────────────────────────────────────────────────

class TestCSGTreeEngine:

    def test_instantiation(self):
        """CSGTreeEngine: must instantiate without error."""
        eng = CSGTreeEngine()
        assert eng is not None

    def test_rpc_handlers_has_all_expected_keys(self):
        """CSGTreeEngine.rpc_handlers(): must contain all ten expected method keys."""
        eng = CSGTreeEngine()
        handlers = eng.rpc_handlers()
        expected = {
            "csg.add_leaf",
            "csg.add_union",
            "csg.add_difference",
            "csg.add_intersection",
            "csg.evaluate",
            "csg.update_leaf",
            "csg.invalidate",
            "csg.stats",
            "csg.serialize",
            "csg.deserialize",
        }
        assert expected.issubset(set(handlers.keys()))

    def test_rpc_handlers_values_callable(self):
        """CSGTreeEngine.rpc_handlers(): all handler values must be callable."""
        eng = CSGTreeEngine()
        for name, fn in eng.rpc_handlers().items():
            assert callable(fn), f"Handler '{name}' is not callable"
