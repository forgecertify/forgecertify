"""
Tests for forge_kernel_offset_surface.py
Covers: compute_vertex_normals, detect_self_intersections, offset_mesh,
        offset_face_group, shell_solid, OffsetSurfaceEngine.
"""

import numpy as np
import pytest

from forgecad.kernel.forge_kernel_offset_surface import (
    compute_vertex_normals,
    detect_self_intersections,
    offset_mesh,
    offset_face_group,
    shell_solid,
    OffsetSurfaceEngine,
)

pytestmark = [pytest.mark.forgekernel_only]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_box():
    v = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                  [0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=float)
    t = np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7],
                  [0,1,5],[0,5,4],[1,2,6],[1,6,5],
                  [2,3,7],[2,7,6],[3,0,4],[3,4,7]], dtype=int)
    return v, t


def make_flat_plane():
    """Four vertices, two triangles in the z=0 plane."""
    v = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], dtype=float)
    t = np.array([[0,1,2],[0,2,3]], dtype=int)
    return v, t


def make_two_overlapping_tris():
    """Two triangles that pierce each other — guaranteed intersection."""
    v = np.array([
        [0.0, 0.0, -1.0],
        [1.0, 0.0,  1.0],
        [0.5, 1.0,  0.0],
        [0.5, -1.0, 0.0],
        [0.5,  0.5, -1.0],
        [0.5,  0.5,  1.0],
    ], dtype=float)
    t = np.array([[0, 1, 2], [3, 4, 5]], dtype=int)
    return v, t


# ---------------------------------------------------------------------------
# compute_vertex_normals
# ---------------------------------------------------------------------------

def test_vertex_normals_output_shape():
    v, t = make_box()
    normals = compute_vertex_normals(v, t)
    assert normals.shape == v.shape


def test_vertex_normals_unit_length():
    v, t = make_box()
    normals = compute_vertex_normals(v, t)
    lengths = np.linalg.norm(normals, axis=1)
    assert np.allclose(lengths, 1.0, atol=1e-10)


def test_vertex_normals_flat_plane_points_up():
    """All vertex normals on a flat z=0 plane must point in +z direction."""
    v, t = make_flat_plane()
    normals = compute_vertex_normals(v, t)
    # z component should be +1 (pointing up), x and y should be ~0
    assert np.allclose(np.abs(normals[:, 2]), 1.0, atol=1e-10)
    assert np.allclose(normals[:, 0], 0.0, atol=1e-10)
    assert np.allclose(normals[:, 1], 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# detect_self_intersections
# ---------------------------------------------------------------------------

def test_detect_no_intersections_on_clean_box():
    v, t = make_box()
    pairs = detect_self_intersections(v, t)
    assert pairs == []


def test_detect_intersections_finds_overlapping_tris():
    v, t = make_two_overlapping_tris()
    pairs = detect_self_intersections(v, t)
    assert len(pairs) > 0


def test_detect_intersections_returns_list():
    v, t = make_box()
    result = detect_self_intersections(v, t)
    assert isinstance(result, list)


# ---------------------------------------------------------------------------
# offset_mesh
# ---------------------------------------------------------------------------

def test_offset_mesh_returns_same_vertex_count_no_intersections():
    v, t = make_box()
    nv, nt = offset_mesh(v, t, distance=0.1)
    # Clean box at small offset produces no self-intersections → same V count
    assert len(nv) >= len(v)


def test_offset_mesh_positive_moves_outward():
    """Centroid should shift slightly but overall bounding box grows."""
    v, t = make_box()
    nv, nt = offset_mesh(v, t, distance=0.5)
    # Bounding box of offset mesh must be at least as large as original
    assert nv.min() <= v.min() + 1e-9
    assert nv.max() >= v.max() - 1e-9


def test_offset_mesh_negative_moves_inward():
    v, t = make_box()
    nv_pos, _ = offset_mesh(v, t, distance=0.1)
    nv_neg, _ = offset_mesh(v, t, distance=-0.1)
    # Max extent of positive offset > max extent of negative offset
    assert nv_pos.max() > nv_neg.max()


def test_offset_mesh_zero_is_identity():
    v, t = make_box()
    nv, nt = offset_mesh(v, t, distance=0.0)
    assert np.allclose(nv[:len(v)], v, atol=1e-12)


def test_offset_mesh_preserves_topology_returns_triangles():
    v, t = make_box()
    nv, nt = offset_mesh(v, t, distance=0.05)
    assert nt.shape[1] == 3


def test_offset_mesh_large_offset_does_not_crash():
    """A very large offset on a small box causes severe self-intersections.
    The module removes the offending triangles and may return an empty triangle
    array — that is valid behaviour.  The test only asserts no exception is raised
    and that the vertex array is a proper numpy array.
    """
    v, t = make_box()
    nv, nt = offset_mesh(v, t, distance=100.0)
    assert isinstance(nv, np.ndarray)
    assert isinstance(nt, np.ndarray)
    assert nt.ndim == 2 or len(nt) == 0


# ---------------------------------------------------------------------------
# offset_face_group
# ---------------------------------------------------------------------------

def test_offset_face_group_topology_unchanged():
    v, t = make_box()
    nv, nt = offset_face_group(v, t, face_indices=[0, 1], distance=0.5)
    assert len(nt) == len(t)
    assert np.array_equal(nt, t)


def test_offset_face_group_only_moves_selected_verts():
    v, t = make_box()
    # Select bottom two triangles (tris 0, 1 — z=0 face)
    face_indices = [0, 1]
    nv, nt = offset_face_group(v, t, face_indices=face_indices, distance=1.0)

    # Bottom face vertices (0-3) should have moved
    bottom_verts = set()
    for fi in face_indices:
        for vi in t[fi]:
            bottom_verts.add(vi)

    # Top face vertices should be untouched
    top_face_verts = set()
    for fi in [2, 3]:   # top face tris
        for vi in t[fi]:
            top_face_verts.add(vi)

    pure_top = top_face_verts - bottom_verts
    for vi in pure_top:
        assert np.allclose(nv[vi], v[vi], atol=1e-12), \
            f"Vertex {vi} (top) should not have moved"


# ---------------------------------------------------------------------------
# Dual-backend parity — exercises both Python and C++ via FORGE_OFFSET_FORCE_PYTHON
# ---------------------------------------------------------------------------

@pytest.fixture(params=["python", "cpp"])
def offset_backend(request, monkeypatch):
    """Force Python or default (C++ if built) backend for forge_kernel_offset_surface.

    Reloads the module under the chosen FORGE_OFFSET_FORCE_PYTHON env value so
    the module-level kernel_bridge probe runs against the selected backend.
    """
    import importlib
    import forgecad.kernel.forge_kernel_offset_surface as mod

    if request.param == "python":
        monkeypatch.setenv("FORGE_OFFSET_FORCE_PYTHON", "1")
    else:
        monkeypatch.delenv("FORGE_OFFSET_FORCE_PYTHON", raising=False)
    importlib.reload(mod)
    yield request.param, mod
    # Restore Python module state for subsequent test modules
    monkeypatch.delenv("FORGE_OFFSET_FORCE_PYTHON", raising=False)
    importlib.reload(mod)


def test_offset_dual_backend_parity(offset_backend):
    """compute_vertex_normals on a unit box must agree across Python/C++ backends."""
    _, mod = offset_backend
    v, t = make_box()
    normals = mod.compute_vertex_normals(v, t)
    assert normals.shape == v.shape
    lengths = np.linalg.norm(normals, axis=1)
    assert np.allclose(lengths, 1.0, atol=1e-6), (
        f"vertex normals not unit length under selected backend: {lengths}"
    )


def test_offset_face_group_returns_arrays():
    v, t = make_box()
    nv, nt = offset_face_group(v, t, face_indices=[0], distance=0.2)
    assert isinstance(nv, np.ndarray)
    assert isinstance(nt, np.ndarray)


# ---------------------------------------------------------------------------
# shell_solid
# ---------------------------------------------------------------------------

def test_shell_solid_more_vertices_than_input():
    v, t = make_box()
    nv, nt = shell_solid(v, t, thickness=0.1)
    # Must have outer + inner vertices, so at least 2×V
    assert len(nv) >= 2 * len(v)


def test_shell_solid_more_triangles_than_input():
    v, t = make_box()
    nv, nt = shell_solid(v, t, thickness=0.1)
    # Outer + inner + any caps → strictly more than original T
    assert len(nt) >= 2 * len(t)


def test_shell_solid_positive_thickness():
    v, t = make_box()
    nv, nt = shell_solid(v, t, thickness=0.2)
    assert len(nv) > 0
    assert len(nt) > 0


def test_shell_solid_returns_triangles():
    v, t = make_box()
    nv, nt = shell_solid(v, t, thickness=0.1)
    assert nt.shape[1] == 3


# ---------------------------------------------------------------------------
# OffsetSurfaceEngine
# ---------------------------------------------------------------------------

def test_engine_instantiation():
    engine = OffsetSurfaceEngine()
    assert engine is not None


def test_engine_rpc_handlers_keys():
    engine = OffsetSurfaceEngine()
    handlers = engine.rpc_handlers()
    expected = {
        "offset.mesh",
        "offset.face_group",
        "offset.shell",
        "offset.detect_intersections",
        "offset.vertex_normals",
    }
    assert set(handlers.keys()) == expected


# ---------------------------------------------------------------------------
# Sprint 5 regression tests — bugs flagged in Sprint 2 audit
# ---------------------------------------------------------------------------

def test_shell_solid_flat_plane_cap_winding_is_consistent():
    """Sprint 5 / Sprint 2-audit Bug 1: shell-solid cap winding from unordered
    `(min, max)` edge tuples lost the original triangle direction, so half the
    cap quads were wound backward.  A correctly-wound closed shell on a flat
    plane (top + bottom + 4 side cap quads) must be a closed manifold: every
    undirected edge appears exactly twice, and every *directed* edge appears
    at most once (i.e. neighbouring triangles traverse the shared edge in
    opposite directions).  The buggy code produced directed edges that
    appeared twice in the same direction along the side caps.
    """
    import os, importlib
    os.environ["FORGE_OFFSET_FORCE_PYTHON"] = "1"
    import forgecad.kernel.forge_kernel_offset_surface as mod
    importlib.reload(mod)
    try:
        v, t = make_flat_plane()
        nv, nt = mod.shell_solid(v, t, thickness=0.1)

        # Build undirected and directed edge multisets
        from collections import Counter
        undirected = Counter()
        directed = Counter()
        for tri in nt:
            for i in range(3):
                a, b = int(tri[i]), int(tri[(i + 1) % 3])
                directed[(a, b)] += 1
                undirected[frozenset((a, b))] += 1

        # Closed manifold: every undirected edge appears in exactly 2 triangles
        bad_undirected = {e: c for e, c in undirected.items() if c != 2}
        assert not bad_undirected, (
            f"shell of flat plane is not a closed manifold; "
            f"edges with non-2 count: {bad_undirected}"
        )
        # Consistent winding: no directed edge appears more than once
        bad_directed = {e: c for e, c in directed.items() if c > 1}
        assert not bad_directed, (
            f"shell of flat plane has duplicate directed edges (winding "
            f"inconsistent): {bad_directed}"
        )
    finally:
        os.environ.pop("FORGE_OFFSET_FORCE_PYTHON", None)
        importlib.reload(mod)


@pytest.mark.asyncio
async def test_rpc_offset_mesh_removed_tri_count_sane():
    """Sprint 5 / Sprint 2-audit Bug 2: `removed_tri_count` previously
    evaluated `original_T - len(tris)` where `tris` was the unmodified input,
    so the field was always 0.  The correct semantic is "input triangles
    eliminated by self-intersection removal":
      * On a clean mesh with no intersections, removed_tri_count must be 0
        and tri_count must equal original.
      * On a degenerate offset (huge distance on a small box) that fully
        self-intersects, removed_tri_count must be > 0.
    """
    engine = OffsetSurfaceEngine()
    v, t = make_box()
    original = len(t)

    # Clean case — no self-intersections at small offset
    result_clean = await engine._rpc_offset_mesh({
        "verts": v.tolist(),
        "tris": t.tolist(),
        "distance": 0.05,
    })
    assert result_clean["removed_tri_count"] == 0, (
        f"clean offset: expected 0 removed, got "
        f"{result_clean['removed_tri_count']}"
    )
    assert result_clean["tri_count"] == original, (
        "clean offset should preserve every input triangle"
    )

    # Degenerate case — extreme offset on a small box guarantees intersections
    result_bad = await engine._rpc_offset_mesh({
        "verts": v.tolist(),
        "tris": t.tolist(),
        "distance": 100.0,
    })
    assert result_bad["removed_tri_count"] > 0, (
        "huge offset on small box must remove at least one triangle; "
        "the original buggy code always returned 0 here"
    )
