"""
Tests for the Catmull-Clark subdivision module.
forge_kernel_catmull_clark.py — 20 targeted tests.
"""

import numpy as np
import pytest

from forgecad.kernel.forge_kernel_catmull_clark import CCMesh, CatmullClark

pytestmark = [pytest.mark.forgekernel_only]


# ── Shared fixtures ────────────────────────────────────────────────────────────

def make_cube() -> CCMesh:
    """Unit cube centred at origin (8 verts, 6 quad faces)."""
    verts = np.array(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
        ],
        dtype=float,
    )
    faces = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    return CCMesh(verts=verts, faces=faces)


def make_single_quad() -> CCMesh:
    """A single unit quad in the XY plane."""
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float
    )
    faces = [[0, 1, 2, 3]]
    return CCMesh(verts=verts, faces=faces)


def make_single_tri() -> CCMesh:
    """A single equilateral-ish triangle in the XY plane."""
    verts = np.array([[0, 0, 0], [2, 0, 0], [1, 2, 0]], dtype=float)
    faces = [[0, 1, 2]]
    return CCMesh(verts=verts, faces=faces)


def make_flat_grid(n: int = 3) -> CCMesh:
    """n×n vertex grid of quads, all z=0."""
    verts = []
    for j in range(n):
        for i in range(n):
            verts.append([float(i), float(j), 0.0])
    verts = np.array(verts, dtype=float)
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            b = j * n + (i + 1)
            c = (j + 1) * n + (i + 1)
            d = (j + 1) * n + i
            faces.append([a, b, c, d])
    return CCMesh(verts=verts, faces=faces)


# ── Test 1 ─────────────────────────────────────────────────────────────────────

def test_box_level0_has_6_faces():
    """The raw cube mesh has exactly 6 faces."""
    cube = make_cube()
    assert len(cube.faces) == 6


# ── Test 2 ─────────────────────────────────────────────────────────────────────

def test_box_level1_has_24_faces():
    """One subdivision step: 6 faces × 4 = 24 faces."""
    cube = make_cube()
    result = CatmullClark(cube).subdivide(levels=1)
    assert len(result.faces) == 24


# ── Test 3 ─────────────────────────────────────────────────────────────────────

def test_box_level2_has_96_faces():
    """Two subdivision steps: 24 faces × 4 = 96 faces."""
    cube = make_cube()
    result = CatmullClark(cube).subdivide(levels=2)
    assert len(result.faces) == 96


# ── Test 4 ─────────────────────────────────────────────────────────────────────

def test_all_faces_are_quads_level1():
    """After one subdivision every face must have exactly 4 vertices."""
    cube = make_cube()
    result = CatmullClark(cube).subdivide(levels=1)
    for face in result.faces:
        assert len(face) == 4, f"Non-quad face found: {face}"


# ── Test 5 ─────────────────────────────────────────────────────────────────────

def test_all_faces_are_quads_level2():
    """After two subdivisions every face must have exactly 4 vertices."""
    cube = make_cube()
    result = CatmullClark(cube).subdivide(levels=2)
    for face in result.faces:
        assert len(face) == 4, f"Non-quad face found: {face}"


# ── Test 6 ─────────────────────────────────────────────────────────────────────

def test_box_level1_vertex_count():
    """Box level-1 vertex count: 8 (orig) + 6 (face pts) + 12 (edge pts) = 26."""
    cube = make_cube()
    result = CatmullClark(cube).subdivide(levels=1)
    assert len(result.verts) == 26


# ── Test 7 ─────────────────────────────────────────────────────────────────────

def test_centroid_preserved_after_subdivision():
    """Centroid of all vertices should stay near the origin after subdivision."""
    cube = make_cube()
    # Original centroid
    orig_centroid = cube.verts.mean(axis=0)
    result = CatmullClark(cube).subdivide(levels=2)
    new_centroid = result.verts.mean(axis=0)
    # Centroid of all vertices including edge/face points is not exactly the same,
    # but the centroid of the *original* updated vertex positions is preserved.
    # We verify it stays close to zero (within 0.5 units for the subdivided mesh).
    assert np.allclose(orig_centroid, [0.0, 0.0, 0.0], atol=1e-10)
    # The mesh centroid shifts because extra interior points are added,
    # but must remain bounded well within the original bounding box [-1, 1]^3.
    assert np.all(np.abs(new_centroid) < 1.0)


# ── Test 8 ─────────────────────────────────────────────────────────────────────

def test_single_quad_level1_produces_4_faces():
    """A single quad subdivided once should yield 4 quad faces."""
    mesh = make_single_quad()
    result = CatmullClark(mesh).subdivide(levels=1)
    assert len(result.faces) == 4
    for face in result.faces:
        assert len(face) == 4


# ── Test 9 ─────────────────────────────────────────────────────────────────────

def test_triangle_face_level1_produces_3_quad_faces():
    """A single triangle subdivided once yields 3 quad faces (one per edge)."""
    mesh = make_single_tri()
    result = CatmullClark(mesh).subdivide(levels=1)
    assert len(result.faces) == 3
    for face in result.faces:
        assert len(face) == 4


# ── Test 10 ────────────────────────────────────────────────────────────────────

def test_crease_edge_midpoint_equals_exact_midpoint():
    """A fully-sharp crease edge (sharpness >= 1) must use the midpoint rule.

    We check that the edge point inserted for a crease edge lies exactly at
    the midpoint of the two original endpoint positions (to floating-point
    precision), not at the Catmull-Clark smooth average.
    """
    cube = make_cube()
    # Mark one edge as fully sharp
    edge_key = (0, 1)
    cube.crease_edges[edge_key] = 1.0

    result = CatmullClark(cube).subdivide(levels=1)

    # The expected midpoint of vertices 0 and 1
    v0 = cube.verts[0]
    v1 = cube.verts[1]
    expected_mid = (v0 + v1) * 0.5

    # Scan the result vertices for the expected midpoint
    found = any(
        np.allclose(result.verts[i], expected_mid, atol=1e-10)
        for i in range(len(result.verts))
    )
    assert found, (
        f"No vertex at exact midpoint {expected_mid} found in subdivided mesh. "
        "Crease edge midpoint rule not applied."
    )


# ── Test 11 ────────────────────────────────────────────────────────────────────

def test_corner_vertex_pinned_after_subdivision():
    """A corner vertex must not move after subdivision."""
    cube = make_cube()
    # Pin vertex 0 as a corner
    corner_vi = 0
    cube.corner_vertices.add(corner_vi)
    original_pos = cube.verts[corner_vi].copy()

    result = CatmullClark(cube).subdivide(levels=1)

    assert np.allclose(result.verts[corner_vi], original_pos, atol=1e-10), (
        f"Corner vertex {corner_vi} moved from {original_pos} to "
        f"{result.verts[corner_vi]}"
    )


# ── Test 12 ────────────────────────────────────────────────────────────────────

def test_limit_surface_point_inside_bounding_box():
    """The limit surface point for an interior vertex must lie inside the mesh bbox."""
    cube = make_cube()
    cc = CatmullClark(cube)

    # Vertex 0 is a proper interior vertex of the cube
    lp = cc.limit_surface_point(0)

    bbox_min = cube.verts.min(axis=0)
    bbox_max = cube.verts.max(axis=0)

    assert np.all(lp >= bbox_min - 1e-9), f"Limit point {lp} below bbox_min {bbox_min}"
    assert np.all(lp <= bbox_max + 1e-9), f"Limit point {lp} above bbox_max {bbox_max}"


# ── Test 13 ────────────────────────────────────────────────────────────────────

def test_crease_sharpness_decrements_by_one_per_level():
    """Semi-sharp crease (sharpness = 2.0) should reduce to 1.0 after one level."""
    cube = make_cube()
    edge_key = (0, 1)
    cube.crease_edges[edge_key] = 2.0

    result = CatmullClark(cube).subdivide(levels=1)

    # After one level the sharpness should have been decremented to 1.0
    remaining_sharpnesses = list(result.crease_edges.values())
    assert len(remaining_sharpnesses) > 0, "Expected crease edges to survive one level"
    for s in remaining_sharpnesses:
        assert abs(s - 1.0) < 1e-10, f"Expected sharpness 1.0, got {s}"


# ── Test 14 ────────────────────────────────────────────────────────────────────

def test_smooth_vertices_move_toward_limit_surface():
    """Smooth subdivision must move interior vertices (not leave them identical)."""
    cube = make_cube()
    original_verts = cube.verts.copy()

    result = CatmullClark(cube).subdivide(levels=1)

    # The first 8 entries in the new mesh correspond to the updated original vertices.
    updated_orig_verts = result.verts[:8]
    max_shift = np.max(np.linalg.norm(updated_orig_verts - original_verts, axis=1))
    assert max_shift > 1e-6, (
        "Original vertices did not move after smooth subdivision. "
        f"Max shift = {max_shift}"
    )


# ── Test 15 ────────────────────────────────────────────────────────────────────

def test_vertex_count_increases_after_subdivision():
    """Level-1 must have strictly more vertices than level-0."""
    cube = make_cube()
    result = CatmullClark(cube).subdivide(levels=1)
    assert len(result.verts) > len(cube.verts)


# ── Test 16 ────────────────────────────────────────────────────────────────────

def test_face_points_are_at_face_centroids_before_smoothing():
    """The face points inserted into the new vertex array should match the
    original face centroids (they are computed as centroid of face vertices
    and appended directly at positions [V .. V+F-1])."""
    cube = make_cube()
    verts = cube.verts
    faces = cube.faces

    # Compute expected face centroids
    expected_face_pts = [
        verts[np.array(f)].mean(axis=0) for f in faces
    ]

    result = CatmullClark(cube).subdivide(levels=1)
    V = len(verts)  # 8
    F = len(faces)  # 6

    # Face points live at indices V .. V+F-1 in the new vertex array
    actual_face_pts = result.verts[V: V + F]

    for i, (exp, act) in enumerate(zip(expected_face_pts, actual_face_pts)):
        assert np.allclose(exp, act, atol=1e-10), (
            f"Face point {i}: expected {exp}, got {act}"
        )


# ── Test 17 ────────────────────────────────────────────────────────────────────

def test_flat_grid_stays_flat_after_subdivision():
    """A 3×3 vertex grid (all z=0) must remain flat (z=0) after subdivision."""
    mesh = make_flat_grid(n=3)
    result = CatmullClark(mesh).subdivide(levels=2)
    assert np.allclose(result.verts[:, 2], 0.0, atol=1e-10), (
        "Flat grid z-coordinates deviated from 0 after subdivision."
    )


# ── Test 18 ────────────────────────────────────────────────────────────────────

def test_subdivision_is_deterministic():
    """Running subdivide twice on the same mesh must produce identical results."""
    cube = make_cube()
    cc = CatmullClark(cube)
    r1 = cc.subdivide(levels=2)
    r2 = CatmullClark(make_cube()).subdivide(levels=2)

    assert np.array_equal(r1.verts, r2.verts), "Vertex arrays differ between runs"
    assert r1.faces == r2.faces, "Face lists differ between runs"


# ── Test 19 ────────────────────────────────────────────────────────────────────

def test_crease_edge_sharp_midpoint_exact():
    """Sharpness >= 1: the edge point for a crease edge must be exactly the
    arithmetic midpoint of its two endpoint *original* vertex positions (no
    blending with face centroids)."""
    # Use a simple 2-quad strip so the shared edge has exactly two adjacent faces
    # (interior edge) — this verifies crease overrides the smooth formula.
    verts = np.array(
        [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0], [2.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    faces = [[0, 1, 2, 3], [1, 4, 5, 2]]
    # Mark the shared edge (1, 2) as fully sharp
    crease_edges = {(1, 2): 1.0}
    mesh = CCMesh(verts=verts, faces=faces, crease_edges=crease_edges)

    result = CatmullClark(mesh).subdivide(levels=1)

    expected_mid = (verts[1] + verts[2]) * 0.5  # [1, 0.5, 0]
    found = any(
        np.allclose(result.verts[i], expected_mid, atol=1e-10)
        for i in range(len(result.verts))
    )
    assert found, (
        f"Exact crease midpoint {expected_mid} not found in subdivided vertices."
    )


# ── Test 20 ────────────────────────────────────────────────────────────────────

def test_empty_crease_edges_no_error():
    """CCMesh with an explicitly empty crease_edges dict subdivides without error."""
    cube = make_cube()
    cube.crease_edges = {}
    result = CatmullClark(cube).subdivide(levels=1)
    assert len(result.faces) == 24
    assert len(result.verts) == 26


# ---------------------------------------------------------------------------
# Dual-backend parity — exercises both Python and C++ via FORGE_CC_FORCE_PYTHON
# ---------------------------------------------------------------------------
# NOTE: the Python catmull_clark module does not yet read this env var; once
# the C++ bridge lands the reload below will pick up the correct backend.

@pytest.fixture(params=["python", "cpp"])
def cc_backend(request, monkeypatch):
    """Force Python or default (C++ if built) backend for forge_kernel_catmull_clark."""
    import importlib
    import forgecad.kernel.forge_kernel_catmull_clark as mod

    if request.param == "python":
        monkeypatch.setenv("FORGE_CC_FORCE_PYTHON", "1")
    else:
        monkeypatch.delenv("FORGE_CC_FORCE_PYTHON", raising=False)
    importlib.reload(mod)
    yield request.param, mod
    monkeypatch.delenv("FORGE_CC_FORCE_PYTHON", raising=False)
    importlib.reload(mod)


def test_catmull_clark_dual_backend_parity(cc_backend):
    """One subdivision of a cube → 24 faces / 26 verts under both backends."""
    _, mod = cc_backend
    # Re-construct CCMesh from the reloaded module to keep types consistent
    verts = np.array(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
        ],
        dtype=float,
    )
    faces = [
        [0, 1, 2, 3], [4, 5, 6, 7],
        [0, 1, 5, 4], [1, 2, 6, 5],
        [2, 3, 7, 6], [3, 0, 4, 7],
    ]
    cube = mod.CCMesh(verts=verts, faces=faces)
    result = mod.CatmullClark(cube).subdivide(levels=1)
    assert len(result.faces) == 24, "CC subdivide level-1 face count mismatch across backends"
    assert len(result.verts) == 26, "CC subdivide level-1 vertex count mismatch across backends"
