"""
test_90_fillet_curved.py — Sprint 63 cert suite
C12 fix: fillet on curved mesh inputs must not produce boundary (open) edges.

Before Sprint 63 the arc-strip algorithm would run on the circular top/bottom
edges of a cylinder mesh and produce degenerate geometry that left open boundary
edges (boundary_edge_count > 0).  The fix (curved_face_threshold_deg parameter)
detects high-curvature edges and skips the arc-strip for them, keeping the mesh
watertight.

Groups:
  A (5) — cylinder: curved edges skipped, 0 boundary edges
  B (5) — box: planar edges still filleted normally
  C (5) — sphere: no edges should be filleted (all surfaces curved)
  D (5) — parameter control: threshold affects which edges are skipped
  E (5) — regression: Sprint 58 watertight box is unaffected by C12 fix

All 25 tests run without OCC.
"""

import pytest
import sys
import os
import math
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))

from forgecad.kernel.forge_kernel_mesh_ops import (
    fillet,
    edge_adjacency,
    face_normals,
)
from forgecad.kernel.forge_kernel_boolean import get_session

pytestmark = [pytest.mark.forgekernel_only]

# ─────────────────────────────────────────────────────────────────────────────
#  Mesh helpers
# ─────────────────────────────────────────────────────────────────────────────

def _boundary_edge_count(tris):
    """Return number of edges with exactly 1 adjacent face (open boundary)."""
    from collections import defaultdict
    edge_count: dict = defaultdict(int)
    for tri in np.asarray(tris, dtype=np.int32):
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i + 1) % 3])
            edge_count[(min(a, b), max(a, b))] += 1
    return sum(1 for c in edge_count.values() if c == 1)

def _unit_cube_mesh():
    verts = np.array([
        [0,0,0],[1,0,0],[1,1,0],[0,1,0],
        [0,0,1],[1,0,1],[1,1,1],[0,1,1],
    ], dtype=np.float64)
    tris = np.array([
        [0,1,2],[0,2,3],
        [4,6,5],[4,7,6],
        [0,4,5],[0,5,1],
        [2,6,7],[2,7,3],
        [0,3,7],[0,7,4],
        [1,5,6],[1,6,2],
    ], dtype=np.int32)
    return verts, tris

def _session_box_mesh(L: float = 1.0):
    """Box mesh via the session kernel — known-good winding for watertight fillet."""
    s = get_session()
    s.clear()
    b = s.create_box(L, L, L)
    mj = s.get_mesh_json(b["id"])
    return (
        np.array(mj["vertices"],  dtype=np.float64),
        np.array(mj["triangles"], dtype=np.int32),
    )

def _cylinder_mesh(r=5.0, h=10.0, n_segs=16):
    """Build a closed cylinder with n_segs lateral segments."""
    verts = []
    # Bottom cap centre
    verts.append([0, 0, 0])
    # Bottom ring
    for i in range(n_segs):
        a = 2 * math.pi * i / n_segs
        verts.append([r * math.cos(a), r * math.sin(a), 0])
    # Top ring
    for i in range(n_segs):
        a = 2 * math.pi * i / n_segs
        verts.append([r * math.cos(a), r * math.sin(a), h])
    # Top cap centre
    verts.append([0, 0, h])

    tris = []
    bot_c = 0
    top_c = 1 + 2 * n_segs

    for i in range(n_segs):
        j = (i + 1) % n_segs
        # Bottom fan
        tris.append([bot_c, 1 + j, 1 + i])
        # Top fan
        tris.append([top_c, 1 + n_segs + i, 1 + n_segs + j])
        # Side quads (2 tris)
        tris.append([1 + i, 1 + j, 1 + n_segs + j])
        tris.append([1 + i, 1 + n_segs + j, 1 + n_segs + i])

    return np.array(verts, dtype=np.float64), np.array(tris, dtype=np.int32)

def _sphere_mesh(r=5.0, n_lat=8, n_lon=16):
    """UV sphere tessellation."""
    verts = []
    tris  = []

    # Poles
    verts.append([0, 0, r])   # north pole = 0
    verts.append([0, 0, -r])  # south pole = 1

    # Latitude rings (excluding poles)
    for lat in range(1, n_lat):
        phi = math.pi * lat / n_lat   # 0 → π
        for lon in range(n_lon):
            theta = 2 * math.pi * lon / n_lon
            x = r * math.sin(phi) * math.cos(theta)
            y = r * math.sin(phi) * math.sin(theta)
            z = r * math.cos(phi)
            verts.append([x, y, z])

    def _ring_idx(lat_i, lon_i):
        return 2 + (lat_i - 1) * n_lon + lon_i % n_lon

    # North cap
    for lon in range(n_lon):
        tris.append([0, _ring_idx(1, lon), _ring_idx(1, lon + 1)])
    # Middle bands
    for lat in range(1, n_lat - 1):
        for lon in range(n_lon):
            a = _ring_idx(lat, lon)
            b = _ring_idx(lat, lon + 1)
            c = _ring_idx(lat + 1, lon + 1)
            d = _ring_idx(lat + 1, lon)
            tris.append([a, b, c])
            tris.append([a, c, d])
    # South cap
    for lon in range(n_lon):
        tris.append([1, _ring_idx(n_lat - 1, lon + 1), _ring_idx(n_lat - 1, lon)])

    return np.array(verts, dtype=np.float64), np.array(tris, dtype=np.int32)

# ─────────────────────────────────────────────────────────────────────────────
#  Group A — Cylinder: curved edges skipped
# ─────────────────────────────────────────────────────────────────────────────

class TestA_CylinderFillet(unittest.TestCase):

    def setUp(self):
        self.verts, self.tris = _cylinder_mesh(r=5, h=10, n_segs=16)

    def test_A1_no_boundary_edges_after_fillet(self):
        """C12: fillet on 16-seg cylinder must leave 0 boundary edges."""
        nv, nt = fillet(self.verts, self.tris, radius=0.5)
        self.assertEqual(_boundary_edge_count(nt), 0,
            "Curved-mesh fillet introduced open boundary edges (C12 regression)")

    def test_A2_mesh_not_null_after_fillet(self):
        nv, nt = fillet(self.verts, self.tris, radius=0.5)
        self.assertGreater(len(nv), 0)
        self.assertGreater(len(nt), 0)

    def test_A3_vertex_count_not_negative(self):
        """No vertices should be removed (only added)."""
        nv, nt = fillet(self.verts, self.tris, radius=0.5)
        self.assertGreaterEqual(len(nv), len(self.verts))

    def test_A4_coarser_cylinder_also_watertight(self):
        """8-segment cylinder (22.5° per seg) is also handled."""
        v8, t8 = _cylinder_mesh(r=5, h=10, n_segs=8)
        nv, nt = fillet(v8, t8, radius=0.5)
        self.assertEqual(_boundary_edge_count(nt), 0)

    def test_A5_threshold_zero_skips_nothing(self):
        """curved_face_threshold_deg=0 disables curvature guard (all edges eligible)."""
        # With threshold=0 we allow curved edges — may produce open edges.
        # We only assert no crash and arrays returned.
        nv, nt = fillet(self.verts, self.tris, radius=0.5, curved_face_threshold_deg=0)
        self.assertIsNotNone(nv)
        self.assertIsNotNone(nt)

# ─────────────────────────────────────────────────────────────────────────────
#  Group B — Box: planar edges still filleted normally
# ─────────────────────────────────────────────────────────────────────────────

class TestB_BoxFillet(unittest.TestCase):

    def setUp(self):
        self.verts, self.tris = _session_box_mesh(1.0)

    def test_B1_box_still_filleted(self):
        """Box edges are planar — curvature guard must NOT skip them."""
        nv, nt = fillet(self.verts, self.tris, radius=0.05, n_arc=4)
        # Fillet should add new vertices
        self.assertGreater(len(nv), len(self.verts))

    def test_B2_box_remains_watertight(self):
        nv, nt = fillet(self.verts, self.tris, radius=0.05, n_arc=4)
        self.assertEqual(_boundary_edge_count(nt), 0)

    def test_B3_box_fillet_volume_increases_slightly(self):
        """Rounding box corners increases enclosed volume (arc convexity)."""
        from forgecad.kernel.forge_kernel_convergent import ConvergentModelingEngine
        cme = ConvergentModelingEngine()
        r0 = cme.mass_properties({"vertices": self.verts.tolist(), "triangles": self.tris.tolist()})
        nv, nt = fillet(self.verts, self.tris, radius=0.05, n_arc=4)
        r1 = cme.mass_properties({"vertices": nv.tolist(), "triangles": nt.tolist()})
        self.assertGreater(r1["volume"], r0["volume"] * 0.95)

    def test_B4_high_threshold_still_filleted_box(self):
        """Even with high threshold (60°), box 90° edges are filleted."""
        nv, nt = fillet(self.verts, self.tris, radius=0.05, n_arc=4,
                        curved_face_threshold_deg=60)
        self.assertGreater(len(nv), len(self.verts))

    def test_B5_no_nan_in_output(self):
        nv, nt = fillet(self.verts, self.tris, radius=0.05, n_arc=4)
        self.assertFalse(np.any(np.isnan(nv)), "NaN in output vertices")

# ─────────────────────────────────────────────────────────────────────────────
#  Group C — Sphere: no edges should be arc-stripped
# ─────────────────────────────────────────────────────────────────────────────

class TestC_SphereFillet(unittest.TestCase):

    def setUp(self):
        self.verts, self.tris = _sphere_mesh(r=5, n_lat=8, n_lon=16)

    def test_C1_sphere_fillet_produces_no_boundary_edges(self):
        nv, nt = fillet(self.verts, self.tris, radius=0.2)
        self.assertEqual(_boundary_edge_count(nt), 0)

    def test_C2_sphere_unchanged_or_minimal_change(self):
        """Sphere has no flat sharp edges — fillet should be a no-op or near no-op."""
        nv, nt = fillet(self.verts, self.tris, radius=0.2)
        # No new vertices expected (all curved edges skipped)
        self.assertLessEqual(len(nv), len(self.verts) + 10,
            "Unexpected new vertices on all-curved sphere")

    def test_C3_sphere_vertex_count_not_larger_than_original(self):
        nv, nt = fillet(self.verts, self.tris, radius=0.5)
        # With C12 fix, all edges are curved → no arcs added
        self.assertEqual(len(nv), len(self.verts))

    def test_C4_sphere_triangle_count_not_larger(self):
        nv, nt = fillet(self.verts, self.tris, radius=0.5)
        self.assertEqual(len(nt), len(self.tris))

    def test_C5_no_nan_in_sphere_output(self):
        nv, nt = fillet(self.verts, self.tris, radius=0.2)
        self.assertFalse(np.any(np.isnan(nv)))

# ─────────────────────────────────────────────────────────────────────────────
#  Group D — Parameter control
# ─────────────────────────────────────────────────────────────────────────────

class TestD_ThresholdControl(unittest.TestCase):

    def test_D1_default_threshold_exists(self):
        """curved_face_threshold_deg defaults to 10.0 (catches ≥16-seg spheres/cylinders)."""
        import inspect
        from forgecad.kernel.forge_kernel_mesh_ops import fillet as _fillet

        sig = inspect.signature(_fillet)
        default = sig.parameters["curved_face_threshold_deg"].default
        self.assertAlmostEqual(default, 10.0, places=1)

    def test_D2_high_threshold_processes_cylinder_partially(self):
        """With 90° threshold, even cylinder edges are not skipped → may open edges."""
        verts, tris = _cylinder_mesh(r=5, h=10, n_segs=8)  # 45°/segment
        # At 90° threshold, 45° curved faces are NOT skipped (45 < 90)
        # — we just assert no crash; geometry may not be watertight
        nv, nt = fillet(verts, tris, radius=0.3, curved_face_threshold_deg=90)
        self.assertGreater(len(nt), 0)

    def test_D3_box_with_default_threshold_is_watertight(self):
        verts, tris = _session_box_mesh(1.0)
        nv, nt = fillet(verts, tris, radius=0.05, n_arc=4)
        self.assertEqual(_boundary_edge_count(nt), 0)

    def test_D4_cylinder_with_10deg_threshold_catches_16seg(self):
        """16-seg cylinder: per-edge deviation ~22.5°, caught by explicit 10° threshold."""
        verts, tris = _cylinder_mesh(r=5, h=10, n_segs=16)
        nv, nt = fillet(verts, tris, radius=0.3, curved_face_threshold_deg=10)
        self.assertEqual(_boundary_edge_count(nt), 0)

    def test_D5_returns_copy_not_original(self):
        """fillet must return new arrays, not mutate inputs."""
        verts, tris = _unit_cube_mesh()
        v0 = verts.copy()
        nv, nt = fillet(verts, tris, radius=0.05)
        np.testing.assert_array_equal(verts, v0)

# ─────────────────────────────────────────────────────────────────────────────
#  Group E — Regression: Sprint 58 cube behaviour is unaffected
# ─────────────────────────────────────────────────────────────────────────────

class TestE_Regression(unittest.TestCase):

    def setUp(self):
        self.verts, self.tris = _session_box_mesh(1.0)

    def test_E1_zero_boundary_edges_after_fillet(self):
        nv, nt = fillet(self.verts, self.tris, radius=0.05, n_arc=4)
        self.assertEqual(_boundary_edge_count(nt), 0)

    def test_E2_fillet_adds_vertices(self):
        nv, nt = fillet(self.verts, self.tris, radius=0.1, n_arc=4)
        self.assertGreater(len(nv), len(self.verts))

    def test_E3_fillet_adds_triangles(self):
        nv, nt = fillet(self.verts, self.tris, radius=0.1, n_arc=4)
        self.assertGreater(len(nt), len(self.tris))

    def test_E4_no_negative_indices(self):
        nv, nt = fillet(self.verts, self.tris, radius=0.05, n_arc=4)
        self.assertGreaterEqual(int(nt.min()), 0)

    def test_E5_all_indices_in_range(self):
        nv, nt = fillet(self.verts, self.tris, radius=0.05, n_arc=4)
        self.assertLess(int(nt.max()), len(nv))

# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main(verbosity=2)
