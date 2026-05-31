"""
Tests for forge_kernel_medial_axis.py — medial axis transform and wall-thickness analysis.
"""
from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest

from forgecad.kernel.forge_kernel_medial_axis import (
    MedialAxisEngine,
    _moller_trumbore,
    _compute_face_normals,
    _compute_vertex_normals,
    _ray_mesh_intersect,
    _point_inside_mesh,
    compute_wall_thickness,
    medial_axis_from_sdf,
    skeleton_from_mesh,
    thickness_histogram,
    find_thin_regions,
    inscribed_sphere_radius,
)

pytestmark = [pytest.mark.forgekernel_only]


# ── helpers ────────────────────────────────────────────────────────────────────

def make_box():
    v = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=float)
    t = np.array([
        [0, 1, 2], [0, 2, 3],  # -Z face
        [4, 5, 6], [4, 6, 7],  # +Z face
        [0, 1, 5], [0, 5, 4],  # -Y face
        [1, 2, 6], [1, 6, 5],  # +X face
        [2, 3, 7], [2, 7, 6],  # +Y face
        [3, 0, 4], [3, 4, 7],  # -X face
    ], dtype=int)
    return v, t


def make_simple_sdf(size=5, peak=1.0):
    """Create a small SDF grid with a clear peak at the centre."""
    arr = np.zeros((size, size, size))
    c = size // 2
    for x in range(size):
        for y in range(size):
            for z in range(size):
                arr[x, y, z] = peak - (
                    abs(x - c) + abs(y - c) + abs(z - c)
                ) * 0.3
    return arr


# ── 1. Module instantiation ────────────────────────────────────────────────────

def test_engine_instantiation():
    eng = MedialAxisEngine()
    assert eng is not None


# ── 2. rpc_handlers keys ──────────────────────────────────────────────────────

def test_rpc_handlers_keys():
    eng = MedialAxisEngine()
    handlers = eng.rpc_handlers()
    expected = {
        "medial.wall_thickness",
        "medial.from_sdf",
        "medial.skeleton",
        "medial.thickness_histogram",
        "medial.thin_regions",
        "medial.inscribed_sphere",
    }
    assert set(handlers.keys()) == expected


def test_rpc_handlers_all_callable():
    eng = MedialAxisEngine()
    for name, fn in eng.rpc_handlers().items():
        assert callable(fn), f"{name} is not callable"


# ── 3. _moller_trumbore ────────────────────────────────────────────────────────

def test_moller_trumbore_hit():
    orig  = np.array([0.25, 0.25, 1.0])
    direc = np.array([0.0,  0.0, -1.0])
    v0 = np.array([0.0, 0.0, 0.0])
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([0.0, 1.0, 0.0])
    t = _moller_trumbore(orig, direc, v0, v1, v2)
    assert t is not None
    assert abs(t - 1.0) < 1e-6


def test_moller_trumbore_miss():
    orig  = np.array([5.0, 5.0, 1.0])
    direc = np.array([0.0, 0.0, -1.0])
    v0 = np.array([0.0, 0.0, 0.0])
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([0.0, 1.0, 0.0])
    t = _moller_trumbore(orig, direc, v0, v1, v2)
    assert t is None


# ── 4. _compute_face_normals ──────────────────────────────────────────────────

def test_face_normals_shape():
    v, t = make_box()
    fn = _compute_face_normals(v, t)
    assert fn.shape == (len(t), 3)


def test_face_normals_nonzero():
    v, t = make_box()
    fn = _compute_face_normals(v, t)
    norms = np.linalg.norm(fn, axis=1)
    assert np.all(norms > 0)


# ── 5. _compute_vertex_normals ────────────────────────────────────────────────

def test_vertex_normals_unit_length():
    v, t = make_box()
    vn = _compute_vertex_normals(v, t)
    norms = np.linalg.norm(vn, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-10)


def test_vertex_normals_shape():
    v, t = make_box()
    vn = _compute_vertex_normals(v, t)
    assert vn.shape == v.shape


# ── 6. _point_inside_mesh ─────────────────────────────────────────────────────

def test_point_inside_box():
    v, t = make_box()
    inside = _point_inside_mesh(np.array([0.5, 0.5, 0.5]), v, t)
    assert inside is True


def test_point_outside_box():
    v, t = make_box()
    outside = _point_inside_mesh(np.array([2.0, 2.0, 2.0]), v, t)
    assert outside is False


# ── 7. compute_wall_thickness ─────────────────────────────────────────────────

def test_wall_thickness_shape():
    v, t = make_box()
    tf = compute_wall_thickness(v, t, n_rays=4)
    assert tf.shape == (len(v),)


def test_wall_thickness_positive():
    v, t = make_box()
    tf = compute_wall_thickness(v, t, n_rays=4)
    # thickness values should be >= 0
    assert np.all(tf >= 0)


def test_wall_thickness_finite_or_zero():
    v, t = make_box()
    tf = compute_wall_thickness(v, t, n_rays=4)
    # No negative values, no NaN
    assert not np.any(np.isnan(tf))
    assert not np.any(tf < 0)


# ── 8. medial_axis_from_sdf ───────────────────────────────────────────────────

def test_sdf_returns_lists():
    arr = make_simple_sdf(size=7, peak=1.5)
    sdf_dict = {"values": arr, "origin": [0.0, 0.0, 0.0], "spacing": 1.0}
    verts, edges = medial_axis_from_sdf(sdf_dict, threshold=0.5)
    assert isinstance(verts, list)
    assert isinstance(edges, list)


def test_sdf_world_coords_respect_spacing():
    arr = make_simple_sdf(size=7, peak=1.5)
    origin  = [10.0, 20.0, 30.0]
    spacing = 2.0
    sdf_dict = {"values": arr, "origin": origin, "spacing": spacing}
    verts, _ = medial_axis_from_sdf(sdf_dict, threshold=0.5)
    if verts:
        # All returned world positions should be >= origin in each dim
        va = np.array(verts)
        assert np.all(va[:, 0] >= origin[0] - 1e-9)


def test_sdf_edge_indices_valid():
    arr = make_simple_sdf(size=7, peak=1.5)
    sdf_dict = {"values": arr, "origin": [0.0, 0.0, 0.0], "spacing": 1.0}
    verts, edges = medial_axis_from_sdf(sdf_dict, threshold=0.5)
    n = len(verts)
    for e in edges:
        assert 0 <= e[0] < n
        assert 0 <= e[1] < n


# ── 9. thickness_histogram ────────────────────────────────────────────────────

def test_histogram_keys():
    tf = np.linspace(0.1, 2.0, 50)
    result = thickness_histogram(tf)
    for k in ("min", "max", "mean", "std", "bins", "counts"):
        assert k in result


def test_histogram_values():
    tf = np.array([1.0, 2.0, 3.0, 4.0])
    result = thickness_histogram(tf)
    assert abs(result["min"] - 1.0) < 1e-9
    assert abs(result["max"] - 4.0) < 1e-9
    assert abs(result["mean"] - 2.5) < 1e-9


def test_histogram_empty_input():
    result = thickness_histogram(np.array([]))
    assert result["min"] == 0.0
    assert result["max"] == 0.0


# ── 10. find_thin_regions ─────────────────────────────────────────────────────

def test_thin_regions_returns_indices():
    v, t = make_box()
    tf = np.ones(len(v))
    tf[2] = 0.3
    tf[5] = 0.1
    indices = find_thin_regions(v, t, tf, threshold=0.5)
    assert 2 in indices
    assert 5 in indices
    assert 0 not in indices


def test_thin_regions_all_thick():
    v, t = make_box()
    tf = np.ones(len(v)) * 2.0
    indices = find_thin_regions(v, t, tf, threshold=0.5)
    assert indices == []


# ── 11. inscribed_sphere_radius ───────────────────────────────────────────────

def test_inscribed_sphere_centre():
    v, t = make_box()
    # Centre of unit box is equidistant to all faces at ~0.5
    r = inscribed_sphere_radius(v, t, np.array([0.5, 0.5, 0.5]))
    assert r > 0.0
    assert r <= 0.5 + 1e-6


def test_inscribed_sphere_positive():
    v, t = make_box()
    r = inscribed_sphere_radius(v, t, np.array([0.3, 0.3, 0.3]))
    assert r > 0.0


# ── 12. RPC: medial.wall_thickness ────────────────────────────────────────────

def test_rpc_wall_thickness_ok():
    eng = MedialAxisEngine()
    v, t = make_box()
    result = asyncio.run(eng.rpc_handlers()["medial.wall_thickness"]({
        "verts": v.tolist(),
        "tris": t.tolist(),
        "n_rays": 4,
    }))
    assert result["ok"] is True
    assert "thickness" in result
    assert len(result["thickness"]) == len(v)


# ── 13. RPC: medial.from_sdf ──────────────────────────────────────────────────

def test_rpc_from_sdf_ok():
    eng = MedialAxisEngine()
    arr = make_simple_sdf(size=7, peak=1.5)
    result = asyncio.run(eng.rpc_handlers()["medial.from_sdf"]({
        "sdf": {"values": arr.tolist(), "origin": [0, 0, 0], "spacing": 1.0},
        "threshold": 0.5,
    }))
    assert result["ok"] is True
    assert "verts" in result
    assert "edges" in result


# ── 14. RPC: medial.thickness_histogram ───────────────────────────────────────

def test_rpc_histogram_ok():
    eng = MedialAxisEngine()
    result = asyncio.run(eng.rpc_handlers()["medial.thickness_histogram"]({
        "thickness": [0.5, 1.0, 1.5, 2.0],
    }))
    assert result["ok"] is True
    assert "mean" in result


# ── 15. RPC: medial.thin_regions ─────────────────────────────────────────────

def test_rpc_thin_regions_ok():
    eng = MedialAxisEngine()
    v, t = make_box()
    tf = [1.0] * len(v)
    tf[3] = 0.1
    result = asyncio.run(eng.rpc_handlers()["medial.thin_regions"]({
        "verts": v.tolist(),
        "tris": t.tolist(),
        "thickness": tf,
        "threshold": 0.5,
    }))
    assert result["ok"] is True
    assert 3 in result["thin_vertex_indices"]


# ── 16. RPC: medial.inscribed_sphere ─────────────────────────────────────────

def test_rpc_inscribed_sphere_ok():
    eng = MedialAxisEngine()
    v, t = make_box()
    result = asyncio.run(eng.rpc_handlers()["medial.inscribed_sphere"]({
        "verts": v.tolist(),
        "tris": t.tolist(),
        "point": [0.5, 0.5, 0.5],
    }))
    assert result["ok"] is True
    assert result["radius"] > 0.0


# ── 17. RPC error handling ────────────────────────────────────────────────────

def test_rpc_wall_thickness_missing_key():
    eng = MedialAxisEngine()
    result = asyncio.run(eng.rpc_handlers()["medial.wall_thickness"]({}))
    assert result["ok"] is False
    assert "error" in result


def test_rpc_inscribed_sphere_missing_key():
    eng = MedialAxisEngine()
    result = asyncio.run(eng.rpc_handlers()["medial.inscribed_sphere"]({}))
    assert result["ok"] is False


# ── 18. histogram bin/count lengths ──────────────────────────────────────────

def test_histogram_bin_count_length():
    tf = np.random.uniform(0.1, 3.0, 100)
    result = thickness_histogram(tf)
    assert len(result["bins"]) == len(result["counts"])


# ── 19. _ray_mesh_intersect ───────────────────────────────────────────────────

def test_ray_mesh_intersect_finds_hit():
    v, t = make_box()
    # Ray from outside box downward should hit the top face
    orig  = np.array([0.5, 0.5, 2.0])
    direc = np.array([0.0, 0.0, -1.0])
    t_hit = _ray_mesh_intersect(orig, direc, v, t)
    assert t_hit is not None
    assert t_hit > 0.0


# ── 20. RPC: medial.skeleton smoke test ───────────────────────────────────────

def test_rpc_skeleton_returns_structure():
    eng = MedialAxisEngine()
    v, t = make_box()
    result = asyncio.run(eng.rpc_handlers()["medial.skeleton"]({
        "verts": v.tolist(),
        "tris": t.tolist(),
        "sample_pts": 20,
    }))
    assert result["ok"] is True
    assert "skel_verts" in result
    assert "skel_edges" in result
    assert "n_verts" in result


# ---------------------------------------------------------------------------
# Dual-backend parity — exercises both Python and C++ via FORGE_MEDIAL_FORCE_PYTHON
# ---------------------------------------------------------------------------
# NOTE: the Python medial_axis module does not yet read this env var; once
# the C++ bridge lands the reload below will pick up the correct backend.

@pytest.fixture(params=["python", "cpp"])
def medial_backend(request, monkeypatch):
    """Force Python or default (C++ if built) backend for forge_kernel_medial_axis."""
    import importlib
    import forgecad.kernel.forge_kernel_medial_axis as mod

    if request.param == "python":
        monkeypatch.setenv("FORGE_MEDIAL_FORCE_PYTHON", "1")
    else:
        monkeypatch.delenv("FORGE_MEDIAL_FORCE_PYTHON", raising=False)
    importlib.reload(mod)
    yield request.param, mod
    monkeypatch.delenv("FORGE_MEDIAL_FORCE_PYTHON", raising=False)
    importlib.reload(mod)


def test_medial_axis_dual_backend_parity(medial_backend):
    """compute_wall_thickness on a unit box returns one value per vertex under both backends."""
    _, mod = medial_backend
    v, t = make_box()
    thickness = mod.compute_wall_thickness(v, t)
    assert len(thickness) == len(v), (
        "wall thickness array length differs between backends"
    )
    assert all(x >= 0.0 for x in thickness), (
        "wall thickness should be non-negative under selected backend"
    )
