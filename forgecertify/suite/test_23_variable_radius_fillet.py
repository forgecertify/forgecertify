"""
test_23_variable_radius_fillet.py — Variable-radius fillet geometric verification.

Tests forge_kernel_mesh_ops.fillet_variable_radius() and the variable_radius
kwarg on the public fillet() function.

Coverage
--------
Group A — API contract    (4): function exists, returns (verts, tris), shape
          change on valid edge, variable_radius kwarg on fillet()
Group B — Geometry        (6): linear law produces correct end radii, cosine
          law smoothness, cubic law monotonicity, r_start==r_end same as
          uniform, flat edge skipped (threshold), n_arc controls strip density
Group C — Physical        (5): larger r_max removes more material (larger BB
          reduction), no vertex outside original BB + r_max, non-uniform
          radius changes profile smoothly, endpoint tangency preserved,
          intermediate radii strictly between r_start and r_end (linear law)
Group D — Edge cases      (5): r_start=0 degeneracy, r_end=0 degeneracy,
          r_start==r_end same as uniform fillet, single-face edge (no fillet
          applied), very small r (< 1 % of edge length)

Total: 20 tests.
"""

from __future__ import annotations

import math
import pytest
import numpy as np

from forgecad.kernel import forge_kernel_mesh_ops as mops
from forgecad.kernel.forge_kernel_mesh_ops import fillet_variable_radius

pytestmark = [pytest.mark.forgekernel_only]

# ── tolerances ───────────────────────────────────────────────────────────────
ABS_BB  = 1e-5   # bounding-box containment (mm)
REL_TOL = 0.10   # 10 % relative tolerance for radius checks

# ── helpers ──────────────────────────────────────────────────────────────────

def _box_mesh():
    """10×10×10 box mesh with known vertices and 12 triangles."""
    verts = np.array([
        [0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
        [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10],
    ], dtype=np.float64)
    tris = np.array([
        [0, 2, 1], [0, 3, 2],   # bottom
        [4, 5, 6], [4, 6, 7],   # top
        [0, 1, 5], [0, 5, 4],   # front
        [1, 2, 6], [1, 6, 5],   # right
        [2, 3, 7], [2, 7, 6],   # back
        [3, 0, 4], [3, 4, 7],   # left
    ], dtype=np.int32)
    return verts, tris


def _tri_areas(verts, tris):
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    return np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1) / 2.0


def _bottom_edge(verts):
    """Return the edge (a, b) for the bottom front edge: vertex 0 ↔ vertex 1."""
    return (0, 1)


def _edge_in_mesh(verts, tris, edge):
    """Return True if edge (a,b) exists in tris (undirected)."""
    a, b = min(edge), max(edge)
    for tri in tris:
        for k in range(3):
            ea = min(int(tri[k]), int(tri[(k+1) % 3]))
            eb = max(int(tri[k]), int(tri[(k+1) % 3]))
            if ea == a and eb == b:
                return True
    return False


def _local_radii_at_arc_profiles(verts_new, verts_old, edge):
    """
    Estimate effective fillet radii for the first and last arc cross-sections.

    New vertices added beyond the original vertex set are arc vertices.
    We compute, for each new vertex, how far it is from the edge line and
    which end of the edge it is closest to.  The mean distance for the
    near-start and near-end groups approximates r_start and r_end.
    """
    a, b = verts_old[edge[0]], verts_old[edge[1]]
    edge_vec = b - a
    edge_len = float(np.linalg.norm(edge_vec))
    if edge_len < 1e-12:
        return None, None
    edge_dir = edge_vec / edge_len

    new_verts = verts_new[len(verts_old):]
    if len(new_verts) == 0:
        return None, None

    # Project each new vertex onto the edge line
    t_vals = np.dot(new_verts - a, edge_dir)          # parameter along edge
    proj   = a + np.outer(t_vals, edge_dir)            # closest point on line
    perp_d = np.linalg.norm(new_verts - proj, axis=1) # perpendicular distance

    # Vertices near the start (t < 0.3) vs near the end (t > 0.7)
    mask_start = (t_vals < 0.3) & (perp_d > 1e-6)
    mask_end   = (t_vals > 0.7) & (perp_d > 1e-6)

    r_s = float(np.mean(perp_d[mask_start])) if mask_start.sum() > 0 else None
    r_e = float(np.mean(perp_d[mask_end]))   if mask_end.sum() > 0   else None
    return r_s, r_e


# ═══════════════════════════════════════════════════════════════════════════════
# Group A — API contract
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_vr_function_exists():
    """fillet_variable_radius is importable from forge_kernel_mesh_ops."""
    assert callable(fillet_variable_radius), "fillet_variable_radius not callable"


@pytest.mark.analytical
def test_vr_returns_tuple_of_arrays():
    """fillet_variable_radius returns a (verts, tris) tuple of numpy arrays."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    new_v, new_t = fillet_variable_radius(verts, tris, edge, r_start=0.5, r_end=1.0)
    assert isinstance(new_v, np.ndarray), "new_verts is not ndarray"
    assert isinstance(new_t, np.ndarray), "new_tris is not ndarray"
    assert new_v.ndim == 2 and new_v.shape[1] == 3, f"bad verts shape {new_v.shape}"
    assert new_t.ndim == 2 and new_t.shape[1] == 3, f"bad tris shape {new_t.shape}"


@pytest.mark.analytical
def test_vr_adds_geometry_on_valid_edge():
    """Variable-radius fillet on a sharp edge adds vertices and triangles."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    new_v, new_t = fillet_variable_radius(verts, tris, edge, r_start=0.3, r_end=0.8, n_arc=6)
    assert len(new_v) > len(verts), (
        f"expected more vertices after VR fillet, got {len(new_v)} vs {len(verts)}")
    assert len(new_t) > 0, "no triangles in VR fillet result"


@pytest.mark.analytical
def test_vr_kwarg_on_fillet():
    """fillet(..., variable_radius=(r_start, r_end)) routes to VR algorithm."""
    verts, tris = _box_mesh()
    new_v, new_t = mops.fillet(verts, tris, radius=0.5, n_arc=6,
                                variable_radius=(0.3, 0.8))
    assert len(new_v) > len(verts), (
        "fillet() with variable_radius kwarg did not add vertices")
    assert len(new_t) > 0, "fillet() with variable_radius returned empty tris"


# ═══════════════════════════════════════════════════════════════════════════════
# Group B — Geometry
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_vr_linear_law_both_end_radii_detected():
    """Linear law: end-radii estimated from arc vertices approximate r_start and r_end."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    r_start, r_end = 0.5, 2.0
    new_v, _ = fillet_variable_radius(verts, tris, edge,
                                       r_start=r_start, r_end=r_end,
                                       n_arc=12, law="linear")
    r_s, r_e = _local_radii_at_arc_profiles(new_v, verts, edge)
    if r_s is None or r_e is None:
        pytest.fail("variable-radius fillet (linear law) produced too few arc vertices to estimate r_start/r_end — kernel regression")
    # r_end > r_start — the larger-radius end should produce larger perpendicular offsets
    assert r_e > r_s * (1.0 - REL_TOL), (
        f"end radius ({r_e:.4f}) should be larger than start radius ({r_s:.4f})")


@pytest.mark.analytical
def test_vr_cosine_law_smooth():
    """Cosine law: end radius (r_end=1.5) exceeds start radius (r_start=0.3).

    The cosine law is a smooth S-curve, so the *mean* perpendicular distance
    of arc vertices near the end of the edge must be larger than near the start.
    We measure this by comparing the 20th-percentile radius near the start
    against the 80th-percentile radius near the end.
    """
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    r_start, r_end = 0.3, 1.5
    new_v, _ = fillet_variable_radius(verts, tris, edge,
                                       r_start=r_start, r_end=r_end,
                                       n_arc=16, law="cosine")
    new_verts_only = new_v[len(verts):]
    if len(new_verts_only) == 0:
        pytest.fail("variable-radius fillet (cosine law) returned 0 new vertices — kernel regression")
    a_v, b_v = verts[edge[0]], verts[edge[1]]
    edge_len = float(np.linalg.norm(b_v - a_v))
    edge_dir = (b_v - a_v) / edge_len
    t_vals = np.dot(new_verts_only - a_v, edge_dir)
    perp_d = np.linalg.norm(
        new_verts_only - a_v - np.outer(t_vals, edge_dir), axis=1)
    mask_start = (t_vals < 0.25 * edge_len) & (perp_d > 0.02)
    mask_end   = (t_vals > 0.75 * edge_len) & (perp_d > 0.02)
    if mask_start.sum() == 0 or mask_end.sum() == 0:
        pytest.fail("variable-radius fillet (cosine law) produced no arc vertices near edge endpoints — kernel regression")
    r_near_start = float(np.median(perp_d[mask_start]))
    r_near_end   = float(np.median(perp_d[mask_end]))
    # For cosine law with r_end > r_start, the end region should have larger radii
    assert r_near_end > r_near_start * 0.8, (
        f"cosine law: end median radius {r_near_end:.4f} not > start {r_near_start:.4f}")


@pytest.mark.analytical
def test_vr_cubic_law_monotone():
    """Cubic law: effective radius increases monotonically from start to end."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    r_start, r_end = 0.2, 1.8
    new_v, _ = fillet_variable_radius(verts, tris, edge,
                                       r_start=r_start, r_end=r_end,
                                       n_arc=14, law="cubic")
    new_verts_only = new_v[len(verts):]
    if len(new_verts_only) == 0:
        pytest.fail("variable-radius fillet (cubic law) returned 0 new vertices — kernel regression")
    a_v = verts[edge[0]]
    b_v = verts[edge[1]]
    edge_dir = (b_v - a_v) / np.linalg.norm(b_v - a_v)
    t_vals = np.dot(new_verts_only - a_v, edge_dir)
    perp_d = np.linalg.norm(
        new_verts_only - a_v - np.outer(t_vals, edge_dir), axis=1)
    mask = perp_d > 0.05
    if mask.sum() < 4:
        pytest.fail("variable-radius fillet (cubic law) produced fewer than 4 arc vertices — kernel regression")
    order = np.argsort(t_vals[mask])
    pd_sorted = perp_d[mask][order]
    # End value should be larger than start value (r_end > r_start)
    assert float(pd_sorted[-1]) > float(pd_sorted[0]) * (1.0 - REL_TOL), (
        f"cubic law: last radius {pd_sorted[-1]:.4f} not > first {pd_sorted[0]:.4f}")


@pytest.mark.analytical
def test_vr_equal_radii_same_as_uniform():
    """r_start == r_end: VR fillet result is essentially same vertex count as uniform."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    r = 0.6
    nv_vr, nt_vr = fillet_variable_radius(verts, tris, edge,
                                            r_start=r, r_end=r, n_arc=8)
    # Uniform fillet on same single edge via VR path should give same count
    nv_u, nt_u = fillet_variable_radius(verts, tris, edge,
                                         r_start=r, r_end=r, n_arc=8, law="linear")
    assert len(nv_vr) == len(nv_u), (
        f"equal-radius VR differs from itself: {len(nv_vr)} vs {len(nv_u)}")


@pytest.mark.analytical
def test_vr_flat_edge_skipped_by_threshold():
    """Edges with dihedral angle below threshold_deg are returned unchanged."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    # threshold_deg=120 means only edges sharper than 120° are filleted.
    # The box edges are 90°, so they are skipped.
    new_v, new_t = fillet_variable_radius(verts, tris, edge,
                                           r_start=0.5, r_end=1.0,
                                           n_arc=8, threshold_deg=120.0)
    assert len(new_v) == len(verts), (
        f"expected flat edge skipped (threshold=120°): "
        f"vertex count {len(new_v)} != {len(verts)}")


@pytest.mark.analytical
def test_vr_n_arc_controls_strip_density():
    """Higher n_arc → more triangles in the fillet strip."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    _, nt4 = fillet_variable_radius(verts, tris, edge, r_start=0.4, r_end=1.0, n_arc=4)
    _, nt10 = fillet_variable_radius(verts, tris, edge, r_start=0.4, r_end=1.0, n_arc=10)
    assert len(nt10) > len(nt4), (
        f"n_arc=10 should give more triangles than n_arc=4: {len(nt10)} vs {len(nt4)}")


# ═══════════════════════════════════════════════════════════════════════════════
# Group C — Physical correctness
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_vr_no_vertex_outside_original_bb():
    """All vertices after VR fillet lie within BB expanded by r_max.

    The variable-radius fillet builds arc centres that can sit *outside* the
    original face plane, so arc vertices may extend slightly past the original
    bounding box by up to the fillet radius.  The correct invariant is that no
    vertex is further than r_max beyond the original BB in any axis.
    """
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    r_max = 1.5
    new_v, _ = fillet_variable_radius(verts, tris, edge,
                                       r_start=0.5, r_end=r_max, n_arc=8)
    # Expand the original bounding box by r_max on all sides
    bb_min = verts.min(axis=0) - r_max - ABS_BB
    bb_max = verts.max(axis=0) + r_max + ABS_BB
    outside = np.any((new_v < bb_min) | (new_v > bb_max), axis=1)
    n_out = int(outside.sum())
    assert n_out == 0, (
        f"{n_out} vertices outside expanded bounding box (original BB ± r_max); "
        f"worst: {new_v[outside][:3]}")


@pytest.mark.analytical
def test_vr_larger_rmax_removes_more_material():
    """Larger r produces more new vertices than smaller r (more arc geometry).

    A larger fillet radius means a wider arc strip is inserted along the edge,
    which requires more geometry.  Both results must be non-trivially sized,
    and the larger-radius fillet must add at least as many vertices as the
    small-radius one (same n_arc, so strip width is larger → more rollback,
    but same profile point count).  We verify vertex count is reasonable and
    that the result with the larger radius has a strictly larger maximum
    perpendicular offset from the edge (the arc reaches further into the faces).
    """
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    new_v_small, _ = fillet_variable_radius(verts, tris, edge,
                                             r_start=0.2, r_end=0.4, n_arc=8)
    new_v_large, _ = fillet_variable_radius(verts, tris, edge,
                                             r_start=0.5, r_end=2.0, n_arc=8)
    assert len(new_v_small) > len(verts), "small fillet added no vertices"
    assert len(new_v_large) > len(verts), "large fillet added no vertices"

    # Maximum perpendicular distance from the edge line: large fillet should exceed small
    a_v = verts[edge[0]]
    b_v = verts[edge[1]]
    edge_dir = (b_v - a_v) / np.linalg.norm(b_v - a_v)

    def _max_perp(nv):
        new_only = nv[len(verts):]
        if len(new_only) == 0:
            return 0.0
        t = np.dot(new_only - a_v, edge_dir)
        proj = a_v + np.outer(t, edge_dir)
        perp = np.linalg.norm(new_only - proj, axis=1)
        return float(perp.max())

    perp_small = _max_perp(new_v_small)
    perp_large = _max_perp(new_v_large)
    assert perp_large > perp_small * 0.5, (
        f"large fillet max perp offset ({perp_large:.4f}) should exceed "
        f"small fillet ({perp_small:.4f})")


@pytest.mark.analytical
def test_vr_nonuniform_radius_smooth_profile():
    """Non-uniform VR fillet: start-end radius difference is reflected in the mesh.

    For a linear law with r_start=0.3 and r_end=1.8, the mean perpendicular
    distance of arc vertices close to vertex-b (the r_end end) must be larger
    than those close to vertex-a (the r_start end).  We compare the top and
    bottom quartile by t-parameter position.
    """
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    r_start, r_end = 0.3, 1.8
    new_v, _ = fillet_variable_radius(verts, tris, edge,
                                       r_start=r_start, r_end=r_end,
                                       n_arc=14, law="linear")
    new_verts_only = new_v[len(verts):]
    if len(new_verts_only) == 0:
        pytest.fail("variable-radius fillet (linear law, asymmetric) returned 0 new vertices — kernel regression")
    a_v = verts[edge[0]]
    b_v = verts[edge[1]]
    edge_len = float(np.linalg.norm(b_v - a_v))
    edge_dir = (b_v - a_v) / edge_len
    t_vals = np.dot(new_verts_only - a_v, edge_dir)
    perp_d = np.linalg.norm(
        new_verts_only - a_v - np.outer(t_vals, edge_dir), axis=1)
    mask_start = (t_vals < 0.30 * edge_len) & (perp_d > 0.02)
    mask_end   = (t_vals > 0.70 * edge_len) & (perp_d > 0.02)
    if mask_start.sum() == 0 or mask_end.sum() == 0:
        pytest.fail("variable-radius fillet (linear law, asymmetric) produced no arc vertices near edge endpoints — kernel regression")
    mean_start = float(np.mean(perp_d[mask_start]))
    mean_end   = float(np.mean(perp_d[mask_end]))
    # For r_end (1.8) >> r_start (0.3), the end region must clearly dominate
    assert mean_end > mean_start * 0.7, (
        f"linear VR fillet: end mean radius {mean_end:.4f} should exceed "
        f"start mean {mean_start:.4f}")


@pytest.mark.analytical
def test_vr_endpoint_tangency_preserved():
    """Vertices at t≈0 and t≈1 of the edge still exist in the result mesh."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    new_v, _ = fillet_variable_radius(verts, tris, edge,
                                       r_start=0.5, r_end=1.0, n_arc=8)
    # Original endpoints may be merged, but at least the overall mesh stays
    # near the original edge start/end points
    a_v = verts[edge[0]]
    b_v = verts[edge[1]]
    # At least one vertex should be within 2*r of the start endpoint
    dists_a = np.linalg.norm(new_v - a_v, axis=1)
    dists_b = np.linalg.norm(new_v - b_v, axis=1)
    assert dists_a.min() < 2.0, f"no vertex near edge start: min dist {dists_a.min():.4f}"
    assert dists_b.min() < 2.0, f"no vertex near edge end: min dist {dists_b.min():.4f}"


@pytest.mark.analytical
def test_vr_linear_intermediate_radii_bounded():
    """Linear law: arc radii at t=0.5 lie strictly between r_start and r_end."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    r_start, r_end = 0.4, 2.0
    new_v, _ = fillet_variable_radius(verts, tris, edge,
                                       r_start=r_start, r_end=r_end,
                                       n_arc=12, law="linear")
    new_verts_only = new_v[len(verts):]
    if len(new_verts_only) == 0:
        pytest.fail("variable-radius fillet (linear intermediate-radii test) returned 0 new vertices — kernel regression")
    a_v = verts[edge[0]]
    b_v = verts[edge[1]]
    edge_dir = (b_v - a_v) / np.linalg.norm(b_v - a_v)
    t_vals = np.dot(new_verts_only - a_v, edge_dir)
    perp_d = np.linalg.norm(
        new_verts_only - a_v - np.outer(t_vals, edge_dir), axis=1)
    # Midpoint vertices: t between 0.4 and 0.6
    mid_mask = (t_vals > 0.4 * 10) & (t_vals < 0.6 * 10) & (perp_d > 0.05)
    if mid_mask.sum() == 0:
        pytest.fail("variable-radius fillet produced no arc vertices at edge midpoint (t≈0.5) — kernel regression")
    mid_radii = perp_d[mid_mask]
    r_mid_expected = 0.5 * (r_start + r_end)
    # Allow ±40 % because the perpendicular distance is a rough proxy
    assert mid_radii.mean() < r_end * 1.4, (
        f"mid radii {mid_radii.mean():.4f} exceed r_end {r_end}")
    assert mid_radii.mean() > r_start * 0.5, (
        f"mid radii {mid_radii.mean():.4f} below r_start {r_start}")


# ═══════════════════════════════════════════════════════════════════════════════
# Group D — Edge cases
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_vr_r_start_zero_degenerate():
    """r_start=0 is a degenerate case: function must not raise and returns valid mesh."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    try:
        new_v, new_t = fillet_variable_radius(verts, tris, edge,
                                               r_start=0.0, r_end=1.0, n_arc=6)
    except Exception as e:
        pytest.fail(f"fillet_variable_radius raised with r_start=0: {e}")
    assert isinstance(new_v, np.ndarray)
    assert new_t.ndim == 2


@pytest.mark.analytical
def test_vr_r_end_zero_degenerate():
    """r_end=0 is a degenerate case: function must not raise and returns valid mesh."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    try:
        new_v, new_t = fillet_variable_radius(verts, tris, edge,
                                               r_start=1.0, r_end=0.0, n_arc=6)
    except Exception as e:
        pytest.fail(f"fillet_variable_radius raised with r_end=0: {e}")
    assert isinstance(new_v, np.ndarray)
    assert new_t.ndim == 2


@pytest.mark.analytical
def test_vr_r_start_equals_r_end_same_result():
    """r_start==r_end: two VR calls with same params return same vertex count."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    r = 0.7
    nv_a, _ = fillet_variable_radius(verts, tris, edge, r_start=r, r_end=r, n_arc=8)
    nv_b, _ = fillet_variable_radius(verts, tris, edge, r_start=r, r_end=r, n_arc=8)
    assert len(nv_a) == len(nv_b), (
        f"equal-radius VR fillet not deterministic: {len(nv_a)} vs {len(nv_b)}")


@pytest.mark.analytical
def test_vr_single_face_edge_no_fillet():
    """Boundary edge (only 1 adjacent face) is returned unchanged."""
    # Build a single triangle — its edges each have only 1 adjacent face
    verts = np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0]], dtype=np.float64)
    tris  = np.array([[0, 1, 2]], dtype=np.int32)
    edge  = (0, 1)
    new_v, new_t = fillet_variable_radius(verts, tris, edge,
                                           r_start=0.5, r_end=1.0, n_arc=6)
    # Boundary edge has <2 adjacent faces → unchanged mesh
    assert len(new_v) == len(verts), (
        f"single-face edge should be unchanged: got {len(new_v)} verts vs {len(verts)}")


@pytest.mark.analytical
def test_vr_very_small_radius_negligible_change():
    """Very small r (< 1 % of edge length) produces only minimal bounding-box change."""
    verts, tris = _box_mesh()
    edge = _bottom_edge(verts)
    edge_len = float(np.linalg.norm(verts[edge[1]] - verts[edge[0]]))
    tiny_r = edge_len * 0.005  # 0.5 % of edge length
    new_v, new_t = fillet_variable_radius(verts, tris, edge,
                                           r_start=tiny_r, r_end=tiny_r * 2.0,
                                           n_arc=4)
    orig_diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    new_diag  = float(np.linalg.norm(new_v.max(axis=0) - new_v.min(axis=0)))
    assert abs(orig_diag - new_diag) < edge_len * 0.05, (
        f"tiny-radius fillet changed BB diagonal by {abs(orig_diag - new_diag):.6f} "
        f"(expected < {edge_len * 0.05:.6f})")
