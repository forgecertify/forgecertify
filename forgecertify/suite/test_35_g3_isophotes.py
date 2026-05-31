"""
Tests for forge_kernel_g3_surfaces.py — G3 continuity loft and isophote analysis.

Covers: G3Loft construction, build(), surface evaluation, g3_continuity_check,
compute_isophotes, compute_reflection_lines, G3SurfaceEngine RPC handlers,
and various numeric correctness checks.
"""
from __future__ import annotations

import math
import pytest
import numpy as np

from forgecad.kernel.forge_kernel_g3_surfaces import (
    G3Loft,
    G3SurfaceEngine,
    _de_boor,
    compute_isophotes,
    compute_reflection_lines,
    g3_continuity_check,
)

pytestmark = [pytest.mark.forgekernel_only]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _flat_profile(y: float, n: int = 5) -> np.ndarray:
    """Return n equally-spaced points on the line z=y in the XZ-plane."""
    xs = np.linspace(0.0, 1.0, n)
    return np.column_stack([xs, np.full(n, y), np.zeros(n)])


def _simple_mesh():
    """Two triangles forming a unit square in the XY-plane."""
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    return verts, tris


# ── 1  G3Loft construction with 3+ profiles ──────────────────────────────────

def test_g3loft_construction_three_profiles():
    profiles = [_flat_profile(y) for y in [0.0, 0.5, 1.0]]
    loft = G3Loft(profiles)
    assert loft.degree_v == 7
    assert loft.degree_u == 3
    assert len(loft.profiles) == 3


def test_g3loft_construction_five_profiles():
    profiles = [_flat_profile(y) for y in np.linspace(0, 2, 5)]
    loft = G3Loft(profiles)
    assert len(loft.profiles) == 5
    assert loft._surface is None  # not built yet


# ── 2  G3Loft.build() returns expected keys ───────────────────────────────────

def test_build_returns_required_keys():
    profiles = [_flat_profile(y) for y in [0.0, 0.5, 1.0]]
    surf = G3Loft(profiles).build()
    for key in ("control_points", "knots_u", "knots_v", "degree_u", "degree_v",
                "g3_errors", "is_g3"):
        assert key in surf, f"Missing key: {key}"


def test_build_sets_surface_attribute():
    profiles = [_flat_profile(y) for y in [0.0, 0.5, 1.0]]
    loft = G3Loft(profiles)
    loft.build()
    assert loft._surface is not None


# ── 3  Surface evaluation at boundary params ──────────────────────────────────

def test_de_boor_at_start_of_domain():
    """_de_boor evaluated at the left clamp should return the first control point."""
    degree = 3
    n_ctrl = 6
    knots = np.concatenate([np.zeros(degree + 1), np.ones(degree + 1),
                             np.array([0.5])])
    # Use a simple uniform clamped knot vector instead
    knots = np.array([0, 0, 0, 0, 0.5, 1, 1, 1, 1], dtype=float)
    cps = np.array([[i * 1.0] for i in range(5)], dtype=float)
    result = _de_boor(0.0, knots, cps, degree)
    assert float(result[0]) == pytest.approx(0.0, abs=1e-9)


def test_de_boor_at_end_of_domain():
    """_de_boor at right boundary should return the last control point."""
    degree = 3
    knots = np.array([0, 0, 0, 0, 0.5, 1, 1, 1, 1], dtype=float)
    cps = np.array([[float(i)] for i in range(5)], dtype=float)
    result = _de_boor(1.0 - 1e-12, knots, cps, degree)
    assert float(result[0]) == pytest.approx(4.0, abs=1e-3)


# ── 4  Surface evaluation at interior params ──────────────────────────────────

def test_de_boor_interior_is_between_endpoints():
    degree = 3
    knots = np.array([0, 0, 0, 0, 0.5, 1, 1, 1, 1], dtype=float)
    cps = np.array([[0.0], [0.0], [1.0], [2.0], [2.0]], dtype=float)
    mid = _de_boor(0.5, knots, cps, degree)
    assert 0.0 <= float(mid[0]) <= 2.0


def test_de_boor_clamps_out_of_range():
    """Values outside the domain are clamped, not errored."""
    degree = 3
    knots = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    cps = np.array([[float(i)] for i in range(4)], dtype=float)
    r_low = _de_boor(-1.0, knots, cps, degree)
    r_high = _de_boor(2.0, knots, cps, degree)
    assert np.isfinite(float(r_low[0]))
    assert np.isfinite(float(r_high[0]))


# ── 5  G3 continuity check function ──────────────────────────────────────────

def test_g3_continuity_check_returns_required_keys():
    profiles = [_flat_profile(y) for y in [0.0, 0.5, 1.0]]
    surf = G3Loft(profiles).build()
    result = g3_continuity_check(surf)
    for key in ("is_g0", "is_g1", "is_g2", "is_g3",
                "max_error_g0", "max_error_g1", "max_error_g2", "max_error_g3"):
        assert key in result, f"Missing key: {key}"


def test_g3_continuity_check_errors_are_non_negative():
    profiles = [_flat_profile(y) for y in [0.0, 0.5, 1.0]]
    surf = G3Loft(profiles).build()
    result = g3_continuity_check(surf)
    assert result["max_error_g0"] >= 0.0
    assert result["max_error_g1"] >= 0.0
    assert result["max_error_g2"] >= 0.0
    assert result["max_error_g3"] >= 0.0


# ── 6  Isophote computation ───────────────────────────────────────────────────

def test_compute_isophotes_returns_required_keys():
    verts, tris = _simple_mesh()
    result = compute_isophotes(verts, tris)
    for key in ("vertex_intensities", "isophote_levels", "band_membership",
                "smoothness_score", "g1_violations", "gradient_magnitudes",
                "max_gradient", "mean_gradient"):
        assert key in result, f"Missing key: {key}"


def test_compute_isophotes_intensity_length():
    verts, tris = _simple_mesh()
    result = compute_isophotes(verts, tris)
    assert len(result["vertex_intensities"]) == len(verts)


# ── 7  Reflection line computation ───────────────────────────────────────────

def test_compute_reflection_lines_returns_required_keys():
    verts, tris = _simple_mesh()
    result = compute_reflection_lines(verts, tris)
    for key in ("vertex_reflection_band", "n_bands", "reflection_directions"):
        assert key in result, f"Missing key: {key}"


def test_compute_reflection_lines_n_bands_matches():
    verts, tris = _simple_mesh()
    result = compute_reflection_lines(verts, tris, n_lines=6)
    assert result["n_bands"] == 6
    bands = result["vertex_reflection_band"]
    assert all(0 <= b < 6 for b in bands)


# ── 8  Surface quality / smoothness score ────────────────────────────────────

def test_smoothness_score_in_valid_range():
    """smoothness_score must be in [0, 1]."""
    verts, tris = _simple_mesh()
    result = compute_isophotes(verts, tris)
    assert 0.0 <= result["smoothness_score"] <= 1.0


def test_flat_mesh_has_high_smoothness():
    """A perfectly flat mesh illuminated from directly above should score high."""
    # All normals point straight up → uniform N·L → zero gradient → smooth
    verts = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], dtype=float)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    result = compute_isophotes(verts, tris, light_axis=np.array([0.0, 0.0, 1.0]))
    assert result["smoothness_score"] > 0.5


# ── 9  Edge cases (many profiles) ─────────────────────────────────────────────

def test_g3loft_many_profiles():
    """8 profiles should still build without error."""
    profiles = [_flat_profile(y) for y in np.linspace(0, 3, 8)]
    surf = G3Loft(profiles).build()
    assert surf["control_points"].shape[1] == 5  # n_pts per profile


# ── 10  degree_v=7 for G3 ────────────────────────────────────────────────────

def test_build_degree_v_is_7_by_default():
    profiles = [_flat_profile(y) for y in [0.0, 0.5, 1.0]]
    surf = G3Loft(profiles).build()
    assert surf["degree_v"] == 7


def test_build_degree_v_custom():
    profiles = [_flat_profile(y) for y in [0.0, 0.5, 1.0]]
    surf = G3Loft(profiles, degree_v=5).build()
    assert surf["degree_v"] == 5


# ── 11  _de_boor function evaluation ─────────────────────────────────────────

def test_de_boor_linear_interpolation():
    """Degree-1 B-spline should linearly interpolate the control points."""
    degree = 1
    knots = np.array([0.0, 0.0, 1.0, 1.0])
    cps = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    mid = _de_boor(0.5, knots, cps, degree)
    assert float(mid[0]) == pytest.approx(0.5, abs=1e-9)
    assert float(mid[1]) == pytest.approx(0.5, abs=1e-9)


# ── 12  Profile points are on the surface (interpolation check) ───────────────

def test_g3_errors_list_length_matches_profile_points():
    """g3_errors has one entry per column of profile points."""
    n_pts = 5
    profiles = [_flat_profile(y, n=n_pts) for y in [0.0, 0.5, 1.0]]
    surf = G3Loft(profiles).build()
    assert len(surf["g3_errors"]) == n_pts


# ── 13  G3SurfaceEngine RPC handlers dict ────────────────────────────────────

def test_g3_surface_engine_rpc_handlers():
    engine = G3SurfaceEngine()
    handlers = engine.rpc_handlers()
    assert isinstance(handlers, dict)
    assert "surface.g3_loft" in handlers
    assert "surface.isophotes" in handlers
    assert "surface.reflection_lines" in handlers
    assert "surface.g3_check" in handlers


# ── 14  Isophote bands count ─────────────────────────────────────────────────

def test_isophote_levels_count_matches_n_bands():
    verts, tris = _simple_mesh()
    n_bands = 7
    result = compute_isophotes(verts, tris, n_bands=n_bands)
    # levels has n_bands+1 entries (the boundary values between bands)
    assert len(result["isophote_levels"]) == n_bands + 1


def test_band_membership_within_valid_range():
    verts, tris = _simple_mesh()
    n_bands = 5
    result = compute_isophotes(verts, tris, n_bands=n_bands)
    for b in result["band_membership"]:
        assert 0 <= b < n_bands


# ── 15  Numeric correctness — gradient vs intensity ───────────────────────────

def test_max_gradient_geq_mean_gradient():
    verts, tris = _simple_mesh()
    result = compute_isophotes(verts, tris)
    assert result["max_gradient"] >= result["mean_gradient"] - 1e-12


# ── 16  G3SurfaceEngine async handlers are callable ──────────────────────────

@pytest.mark.asyncio
async def test_engine_handle_g3_loft():
    engine = G3SurfaceEngine()
    profiles = [_flat_profile(y, n=4).tolist() for y in [0.0, 0.5, 1.0]]
    result = await engine.rpc_handlers()["surface.g3_loft"]({"profiles": profiles})
    assert "control_points" in result
    assert result["degree_v"] == 7


@pytest.mark.asyncio
async def test_engine_handle_isophotes():
    engine = G3SurfaceEngine()
    verts, tris = _simple_mesh()
    result = await engine.rpc_handlers()["surface.isophotes"](
        {"verts": verts.tolist(), "tris": tris.tolist(), "n_bands": 4}
    )
    assert len(result["isophote_levels"]) == 5  # n_bands + 1
