"""
Tests for forge_kernel_qem_decimation.py
Covers: compute_vertex_quadrics, compute_edge_cost, decimate,
        decimate_ratio, QEMDecimationEngine.
"""

import math
import numpy as np
import pytest

from forgecad.kernel.forge_kernel_qem_decimation import (
    compute_vertex_quadrics,
    compute_edge_cost,
    decimate,
    decimate_ratio,
    QEMDecimationEngine,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_sphere_mesh(n_lat=8, n_lon=8):
    """UV sphere mesh."""
    verts = []
    for i in range(n_lat + 1):
        phi = np.pi * i / n_lat
        for j in range(n_lon):
            theta = 2 * np.pi * j / n_lon
            verts.append([
                np.sin(phi) * np.cos(theta),
                np.sin(phi) * np.sin(theta),
                np.cos(phi),
            ])
    verts = np.array(verts)
    tris = []
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * n_lon + j
            b = i * n_lon + (j + 1) % n_lon
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + (j + 1) % n_lon
            tris.append([a, b, d])
            tris.append([a, d, c])
    return verts, np.array(tris)


def make_box():
    v = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                  [0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=float)
    t = np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7],
                  [0,1,5],[0,5,4],[1,2,6],[1,6,5],
                  [2,3,7],[2,7,6],[3,0,4],[3,4,7]], dtype=int)
    return v, t


# ---------------------------------------------------------------------------
# compute_vertex_quadrics
# ---------------------------------------------------------------------------

def test_compute_vertex_quadrics_length():
    v, t = make_sphere_mesh()
    qs = compute_vertex_quadrics(v, t)
    assert len(qs) == len(v)


def test_compute_vertex_quadrics_each_4x4():
    v, t = make_sphere_mesh()
    qs = compute_vertex_quadrics(v, t)
    for q in qs:
        assert q.shape == (4, 4)


def test_compute_vertex_quadrics_diagonal_nonnegative():
    """Diagonal entries of a sum of outer-product matrices must be non-negative."""
    v, t = make_sphere_mesh()
    qs = compute_vertex_quadrics(v, t)
    for q in qs:
        assert np.all(np.diag(q) >= -1e-12)


def test_compute_vertex_quadrics_symmetric():
    v, t = make_sphere_mesh()
    qs = compute_vertex_quadrics(v, t)
    for q in qs:
        assert np.allclose(q, q.T, atol=1e-12)


# ---------------------------------------------------------------------------
# compute_edge_cost
# ---------------------------------------------------------------------------

def test_compute_edge_cost_returns_tuple():
    v, t = make_box()
    qs = compute_vertex_quadrics(v, t)
    result = compute_edge_cost(qs[0], qs[1], v[0], v[1])
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_compute_edge_cost_returns_cost_and_vertex():
    v, t = make_box()
    qs = compute_vertex_quadrics(v, t)
    cost, v_opt = compute_edge_cost(qs[0], qs[1], v[0], v[1])
    assert isinstance(cost, float)
    assert v_opt.shape == (3,)


def test_compute_edge_cost_nonnegative():
    v, t = make_box()
    qs = compute_vertex_quadrics(v, t)
    cost, _ = compute_edge_cost(qs[0], qs[1], v[0], v[1])
    assert cost >= 0.0


def test_compute_edge_cost_optimal_between_endpoints():
    """Optimal vertex should lie within the bounding box of v1 and v2
    (or reasonably close for non-degenerate geometry)."""
    v, t = make_box()
    qs = compute_vertex_quadrics(v, t)
    cost, v_opt = compute_edge_cost(qs[0], qs[1], v[0], v[1])
    # The midpoint fallback is 0.5*(v0+v1); optimal must not be wildly far
    midpoint = 0.5 * (v[0] + v[1])
    assert np.linalg.norm(v_opt - midpoint) < 10.0  # generous tolerance


# ---------------------------------------------------------------------------
# decimate
# ---------------------------------------------------------------------------

def test_decimate_reduces_face_count():
    v, t = make_sphere_mesh()
    target = len(t) // 2
    nv, nt = decimate(v, t, target_faces=target)
    assert len(nt) < len(t)


def test_decimate_output_non_empty():
    v, t = make_sphere_mesh()
    nv, nt = decimate(v, t, target_faces=10)
    assert len(nv) > 0
    assert len(nt) > 0


def test_decimate_vertex_count_reduced():
    v, t = make_sphere_mesh()
    nv, nt = decimate(v, t, target_faces=len(t) // 4)
    assert len(nv) < len(v)


def test_decimate_valid_triangle_indices():
    """Every triangle index must reference a valid vertex."""
    v, t = make_sphere_mesh()
    nv, nt = decimate(v, t, target_faces=20)
    assert int(nt.max()) < len(nv)
    assert int(nt.min()) >= 0


def test_decimate_centroid_approximately_preserved():
    """The centroid of decimated mesh should be near the original centroid."""
    v, t = make_sphere_mesh()
    original_centroid = v.mean(axis=0)
    nv, nt = decimate(v, t, target_faces=len(t) // 2)
    decimated_centroid = nv.mean(axis=0)
    # Sphere centroid is (0,0,0); decimated should be within 0.3 of that
    assert np.linalg.norm(decimated_centroid - original_centroid) < 0.3


def test_decimate_to_1_face_does_not_crash():
    v, t = make_sphere_mesh()
    nv, nt = decimate(v, t, target_faces=1)
    assert len(nv) >= 0
    assert len(nt) >= 0


def test_decimate_target_gte_input_returns_unchanged():
    v, t = make_box()
    nv, nt = decimate(v, t, target_faces=len(t))
    assert len(nt) == len(t)


# ---------------------------------------------------------------------------
# decimate_ratio
# ---------------------------------------------------------------------------

def test_decimate_ratio_half_reduces_faces():
    v, t = make_sphere_mesh()
    nv, nt = decimate_ratio(v, t, ratio=0.5)
    # Should be strictly fewer faces than original
    assert len(nt) < len(t)


def test_decimate_ratio_half_roughly_halves():
    v, t = make_sphere_mesh()
    nv, nt = decimate_ratio(v, t, ratio=0.5)
    # Allow ±40 % of the target count
    target = len(t) * 0.5
    assert len(nt) <= target * 1.4 + 5


def test_decimate_ratio_one_no_decimation():
    v, t = make_sphere_mesh()
    nv, nt = decimate_ratio(v, t, ratio=1.0)
    # ratio=1.0 → target = ceil(T*1.0) = T → no collapse
    assert len(nt) == len(t)


# ---------------------------------------------------------------------------
# QEMDecimationEngine
# ---------------------------------------------------------------------------

def test_engine_instantiation():
    engine = QEMDecimationEngine()
    assert engine is not None


def test_engine_rpc_handlers_keys():
    engine = QEMDecimationEngine()
    handlers = engine.rpc_handlers()
    expected = {"decimate.mesh", "decimate.ratio", "decimate.quadrics"}
    assert set(handlers.keys()) == expected


# ---------------------------------------------------------------------------
# Quality-bar tests (regression spec for the C++ port)
#
# These are TIGHTER than the original suite.  They define the contract the
# C++ port must satisfy, and they exercise behavior the closed-mesh tests
# above never reach (boundary preservation, topology preservation, Hausdorff
# bound, near-target face counts).
# ---------------------------------------------------------------------------

from collections import defaultdict

pytestmark = [pytest.mark.forgekernel_only]


def _edge_face_counts(tris):
    """Map (min(a,b), max(a,b)) → count of incident triangles."""
    counts = defaultdict(int)
    for tri in tris:
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i + 1) % 3])
            counts[(min(a, b), max(a, b))] += 1
    return counts


def _is_manifold(tris):
    """Every edge has ≤ 2 incident faces (no edge shared by 3+)."""
    return all(c <= 2 for c in _edge_face_counts(tris).values())


def _is_closed(tris):
    """Every edge has exactly 2 incident faces (no boundary edges)."""
    counts = _edge_face_counts(tris)
    return len(counts) > 0 and all(c == 2 for c in counts.values())


def _hausdorff_one_sided(verts_a, verts_b):
    """Max over a∈A of min distance from a to any vertex in B.
    O(|A|·|B|) — fine for test meshes."""
    if len(verts_a) == 0 or len(verts_b) == 0:
        return float("inf")
    max_d = 0.0
    for pa in verts_a:
        d = float(np.min(np.linalg.norm(verts_b - pa, axis=1)))
        if d > max_d:
            max_d = d
    return max_d


def _hausdorff_symmetric(verts_a, verts_b):
    return max(_hausdorff_one_sided(verts_a, verts_b),
               _hausdorff_one_sided(verts_b, verts_a))


def make_open_half_sphere(n_lat=8, n_lon=8):
    """Northern hemisphere only — open mesh with a boundary loop on the
    equator.  Used to exercise boundary preservation in decimation."""
    verts = []
    rows = n_lat // 2 + 1
    for i in range(rows):
        phi = (np.pi / 2) * i / (rows - 1)   # 0 (pole) → π/2 (equator)
        for j in range(n_lon):
            theta = 2 * np.pi * j / n_lon
            verts.append([
                np.sin(phi) * np.cos(theta),
                np.sin(phi) * np.sin(theta),
                np.cos(phi),
            ])
    verts = np.array(verts)
    tris = []
    for i in range(rows - 1):
        for j in range(n_lon):
            a = i * n_lon + j
            b = i * n_lon + (j + 1) % n_lon
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + (j + 1) % n_lon
            tris.append([a, b, d])
            tris.append([a, d, c])
    return verts, np.array(tris)


# ── Sanity checks on the helpers ────────────────────────────────────────────

def test_input_box_helper_is_closed_manifold():
    v, t = make_box()
    assert _is_manifold(t)
    assert _is_closed(t)


def test_input_sphere_helper_is_manifold():
    """UV sphere is manifold but NOT closed: the n_lon distinct vertices at
    each pole leave the polar caps topologically open.  Manifold-ness is the
    only sanity check the sphere helper supports."""
    v, t = make_sphere_mesh(12, 12)
    assert _is_manifold(t)


def test_input_half_sphere_is_open_manifold():
    v, t = make_open_half_sphere()
    assert _is_manifold(t)
    assert not _is_closed(t)   # equator forms a boundary loop


# ── Quality-bar tests ──────────────────────────────────────────────────────

def test_decimate_face_count_within_5pct():
    """C++ regression spec: face count after decimation should land within
    ±5 % of the target.  Loose enough to absorb boundary-skip + degenerate
    rejections, tight enough to expose drift."""
    v, t = make_sphere_mesh(16, 16)
    target = len(t) // 2
    _, nt = decimate(v, t, target_faces=target)
    err_pct = abs(len(nt) - target) / target * 100.0
    assert err_pct < 5.0, (
        f"face count {len(nt)} off target {target} by {err_pct:.1f}%"
    )


def test_decimate_preserves_manifold_sphere():
    v, t = make_sphere_mesh(12, 12)
    _, nt = decimate(v, t, target_faces=len(t) // 2)
    assert _is_manifold(nt), (
        "decimated sphere has at least one edge with >2 incident faces "
        "(non-manifold collapse)"
    )


def test_decimate_preserves_closed_box():
    """A truly-closed input (box) must produce a closed output: every
    collapse merges two vertices whose shared faces vanish, but the rest
    of the topology should remain watertight.  Uses box rather than UV
    sphere because UV sphere is not topologically closed (duplicate pole
    verts)."""
    v, t = make_box()
    _, nt = decimate(v, t, target_faces=max(len(t) // 2, 4))
    assert _is_closed(nt), (
        "decimated box is no longer closed (boundary edges appeared)"
    )


def test_decimate_hausdorff_bound_sphere():
    """Symmetric Hausdorff between original and decimated vertex sets must
    stay within 10 % of the bounding-box diagonal at a 50 % target.
    Sphere QEM naturally produces O(edge_length²/radius) deviation from the
    true surface; 10 % is comfortably above the theoretical bound for
    n_lat=n_lon=16 with v_opt placement and below it makes the test brittle."""
    v, t = make_sphere_mesh(16, 16)
    nv, _ = decimate(v, t, target_faces=len(t) // 2)
    h = _hausdorff_symmetric(v, nv)
    bbox = v.max(axis=0) - v.min(axis=0)
    diag = float(np.linalg.norm(bbox))
    assert h < 0.10 * diag, (
        f"Hausdorff {h:.4f} > 10 % of bbox diag {diag:.4f}"
    )


def test_decimate_open_mesh_boundary_preserved():
    """Boundary loop on an open input must survive decimation unchanged.
    The algorithm skips boundary edges in push_edge; this test exercises
    that path with an aggressive target-face budget."""
    v, t = make_open_half_sphere()

    orig_counts = _edge_face_counts(t)
    orig_boundary_edges = {e for e, c in orig_counts.items() if c == 1}
    orig_boundary_verts = set()
    for a, b in orig_boundary_edges:
        orig_boundary_verts.add(a)
        orig_boundary_verts.add(b)
    orig_positions = sorted(
        tuple(np.round(v[vi], 8)) for vi in orig_boundary_verts
    )

    _, nt_decim = decimate(v, t, target_faces=max(len(t) // 2, 4))
    # We compare in terms of position sets because vertex indices are
    # re-numbered after compaction.
    nv2, nt2 = decimate(v, t, target_faces=max(len(t) // 2, 4))

    new_counts = _edge_face_counts(nt2)
    new_boundary_edges = {e for e, c in new_counts.items() if c == 1}
    new_boundary_verts = set()
    for a, b in new_boundary_edges:
        new_boundary_verts.add(a)
        new_boundary_verts.add(b)
    new_positions = sorted(
        tuple(np.round(nv2[vi], 8)) for vi in new_boundary_verts
    )

    assert orig_positions == new_positions, (
        f"boundary loop changed during decimation: "
        f"orig {len(orig_positions)} verts → new {len(new_positions)} verts"
    )
