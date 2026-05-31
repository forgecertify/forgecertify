"""
Phase 6 kernel tests — test_42_sdf.py
Tests for forge_kernel_sdf: SDFEngine and SDF utility functions.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from forgecad.kernel.forge_kernel_sdf import (
    SDFEngine,
    sdf_sphere,
    sdf_box,
    sdf_union,
    sdf_difference,
    sdf_intersection,
    sdf_smooth_union,
    sdf_to_mesh,
    sdf_query_point,
    sdf_gradient,
    mesh_to_sdf,
)

pytestmark = [pytest.mark.forgekernel_only]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sphere_sdf(res: int = 16) -> dict:
    """Small sphere SDF at origin with radius 1, low-res for speed."""
    return sdf_sphere([0, 0, 0], 1.0, grid_res=res, bbox_size=4.0)


def _box_sdf(res: int = 16) -> dict:
    return sdf_box([1.0, 1.0, 1.0], grid_res=res)


# ---------------------------------------------------------------------------
# sdf_sphere
# ---------------------------------------------------------------------------

def test_sdf_sphere_returns_dict():
    s = _sphere_sdf()
    assert isinstance(s, dict)


def test_sdf_sphere_has_required_keys():
    s = _sphere_sdf()
    for key in ("grid", "bbox_min", "bbox_max", "res"):
        assert key in s, f"Missing key: {key}"


def test_sdf_sphere_grid_shape_matches_res():
    res = 16
    s = sdf_sphere([0, 0, 0], 1.0, grid_res=res, bbox_size=4.0)
    grid = s["grid"]
    assert grid.shape == (res, res, res)


def test_sdf_sphere_center_is_negative():
    """Grid center should be inside sphere (negative SDF value)."""
    s = _sphere_sdf(32)
    mid = 32 // 2
    assert s["grid"][mid, mid, mid] < 0.0


def test_sdf_sphere_far_corner_is_positive():
    """Corners of the bbox (well outside radius=1) should be positive."""
    s = _sphere_sdf(16)
    # Corner [0,0,0] is at bbox_min which is [-2,-2,-2] for bbox_size=4
    assert s["grid"][0, 0, 0] > 0.0


# ---------------------------------------------------------------------------
# sdf_box
# ---------------------------------------------------------------------------

def test_sdf_box_returns_dict():
    b = _box_sdf()
    assert isinstance(b, dict)


def test_sdf_box_has_required_keys():
    b = _box_sdf()
    for key in ("grid", "bbox_min", "bbox_max", "res"):
        assert key in b


# ---------------------------------------------------------------------------
# sdf_union
# ---------------------------------------------------------------------------

def test_sdf_union_values_leq_min_of_inputs():
    """Union result must be <= min(a, b) at every voxel (it IS the min)."""
    a = sdf_sphere([0, 0, 0], 1.0, grid_res=8, bbox_size=4.0)
    b = sdf_sphere([0.5, 0, 0], 1.0, grid_res=8, bbox_size=4.0)
    u = sdf_union(a, b)
    expected = np.minimum(a["grid"], b["grid"])
    np.testing.assert_allclose(u["grid"], expected)


# ---------------------------------------------------------------------------
# sdf_difference
# ---------------------------------------------------------------------------

def test_sdf_difference_interior_of_b_is_positive():
    """In the core of sphere B, difference A\B should be positive."""
    # A = large sphere, B = sphere at same origin but smaller
    a = sdf_sphere([0, 0, 0], 2.0, grid_res=16, bbox_size=6.0)
    b = sdf_sphere([0, 0, 0], 1.0, grid_res=16, bbox_size=6.0)
    diff = sdf_difference(a, b)
    # Query at origin: inside A (negative) but also inside B (negative),
    # so max(a, -b) = max(negative, positive) = positive
    mid = 16 // 2
    assert diff["grid"][mid, mid, mid] > 0.0


# ---------------------------------------------------------------------------
# sdf_intersection
# ---------------------------------------------------------------------------

def test_sdf_intersection_result_geq_max_of_inputs():
    """Intersection result must equal max(a, b) at every voxel."""
    a = sdf_sphere([0, 0, 0], 1.0, grid_res=8, bbox_size=4.0)
    b = sdf_sphere([0.5, 0, 0], 1.0, grid_res=8, bbox_size=4.0)
    inter = sdf_intersection(a, b)
    expected = np.maximum(a["grid"], b["grid"])
    np.testing.assert_allclose(inter["grid"], expected)


# ---------------------------------------------------------------------------
# sdf_smooth_union
# ---------------------------------------------------------------------------

def test_sdf_smooth_union_result_bounded():
    """Smooth union values should be <= the hard union everywhere."""
    a = sdf_sphere([0, 0, 0], 1.0, grid_res=8, bbox_size=4.0)
    b = sdf_sphere([1.0, 0, 0], 1.0, grid_res=8, bbox_size=4.0)
    su = sdf_smooth_union(a, b, k=0.3)
    hard_union = np.minimum(a["grid"], b["grid"])
    # The smooth union blends downward (softens), so it should be ≤ hard union
    assert np.all(su["grid"] <= hard_union + 1e-6)


# ---------------------------------------------------------------------------
# sdf_to_mesh
# ---------------------------------------------------------------------------

def test_sdf_to_mesh_returns_tuple():
    s = _sphere_sdf(16)
    result = sdf_to_mesh(s)
    assert isinstance(result, tuple) and len(result) == 2


def test_sdf_to_mesh_sphere_nonempty():
    s = _sphere_sdf(16)
    verts, tris = sdf_to_mesh(s)
    assert len(verts) > 0
    assert len(tris) > 0


def test_sdf_to_mesh_tri_indices_valid():
    s = _sphere_sdf(16)
    verts, tris = sdf_to_mesh(s)
    if len(tris) > 0:
        assert tris.max() < len(verts)
        assert tris.min() >= 0


# ---------------------------------------------------------------------------
# sdf_query_point
# ---------------------------------------------------------------------------

def test_sdf_query_point_returns_float():
    s = _sphere_sdf(16)
    val = sdf_query_point(s, [0, 0, 0])
    assert isinstance(val, float)


def test_sdf_query_point_inside_sphere_negative():
    """Origin is inside a unit sphere; SDF should be negative."""
    s = _sphere_sdf(32)
    val = sdf_query_point(s, [0, 0, 0])
    assert val < 0.0


def test_sdf_query_point_outside_sphere_positive():
    """A point far from origin should have a positive SDF value."""
    s = _sphere_sdf(32)
    # Point at distance ~1.8 from origin with sphere radius 1 → outside
    val = sdf_query_point(s, [1.8, 0, 0])
    assert val > 0.0


# ---------------------------------------------------------------------------
# sdf_gradient
# ---------------------------------------------------------------------------

def test_sdf_gradient_returns_3_array():
    s = _sphere_sdf(32)
    g = sdf_gradient(s, [0.9, 0, 0])
    assert g.shape == (3,)


def test_sdf_gradient_near_surface_approx_unit_length():
    """Gradient near the sphere surface should be approximately unit length
    (returned normalised inside sdf_gradient)."""
    s = _sphere_sdf(32)
    g = sdf_gradient(s, [1.0, 0, 0])
    length = np.linalg.norm(g)
    # sdf_gradient normalises the result, so length should be ~1
    assert abs(length - 1.0) < 0.2


# ---------------------------------------------------------------------------
# mesh_to_sdf
# ---------------------------------------------------------------------------

def test_mesh_to_sdf_returns_dict_with_keys():
    # Simple tetrahedron
    verts = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=np.float64)
    tris  = np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]], dtype=np.int32)
    result = mesh_to_sdf(verts, tris, grid_res=8)
    for key in ("grid", "bbox_min", "bbox_max", "res"):
        assert key in result


# ---------------------------------------------------------------------------
# SDFEngine
# ---------------------------------------------------------------------------

def test_sdfengine_instantiation():
    eng = SDFEngine()
    assert eng is not None


def test_sdfengine_rpc_handlers_has_expected_keys():
    eng = SDFEngine()
    handlers = eng.rpc_handlers()
    expected = {
        "sdf.from_mesh",
        "sdf.union",
        "sdf.difference",
        "sdf.intersection",
        "sdf.smooth_union",
        "sdf.to_mesh",
        "sdf.query",
        "sdf.gradient",
        "sdf.sphere",
        "sdf.box",
    }
    for key in expected:
        assert key in handlers, f"Missing RPC handler: {key}"


# ---------------------------------------------------------------------------
# Dual-backend parity — exercises both Python and C++ via FORGE_SDF_FORCE_PYTHON
# ---------------------------------------------------------------------------

@pytest.fixture(params=["python", "cpp"])
def sdf_backend(request, monkeypatch):
    """Force Python or default (C++ if built) backend for forge_kernel_sdf.

    Reloads the module under the chosen FORGE_SDF_FORCE_PYTHON env value.
    """
    import importlib
    import forgecad.kernel.forge_kernel_sdf as mod

    if request.param == "python":
        monkeypatch.setenv("FORGE_SDF_FORCE_PYTHON", "1")
    else:
        monkeypatch.delenv("FORGE_SDF_FORCE_PYTHON", raising=False)
    importlib.reload(mod)
    yield request.param, mod
    monkeypatch.delenv("FORGE_SDF_FORCE_PYTHON", raising=False)
    importlib.reload(mod)


def test_sdf_dual_backend_parity(sdf_backend):
    """sdf_sphere center is inside (negative); far corner is outside (positive) — both backends."""
    _, mod = sdf_backend
    s = mod.sdf_sphere([0, 0, 0], 1.0, grid_res=16, bbox_size=4.0)
    mid = 16 // 2
    assert s["grid"][mid, mid, mid] < 0.0, "sphere SDF center sign wrong under selected backend"
    assert s["grid"][0, 0, 0] > 0.0, "sphere SDF far-corner sign wrong under selected backend"
