"""
Tests for forge_kernel_ffd.py — Free-Form Deformation (Sederberg & Parry 1986).
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from forgecad.kernel.forge_kernel_ffd import (
    FFDEngine,
    FFDLattice,
    apply_ffd,
    bernstein,
    ffd_bend,
    ffd_taper,
    ffd_twist,
)

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ──────────────────────────────────────────────────────────────────────────────

def make_unit_lattice(l: int = 2, m: int = 2, n: int = 2) -> FFDLattice:
    """Return an FFDLattice over the [0,1]^3 unit box."""
    return FFDLattice(l, m, n,
                      bbox_min=np.array([0.0, 0.0, 0.0]),
                      bbox_max=np.array([1.0, 1.0, 1.0]))


def make_unit_verts(k: int = 5) -> np.ndarray:
    """Return k^3 vertices uniformly sampled inside the unit box."""
    xs = np.linspace(0.0, 1.0, k)
    pts = np.array([[x, y, z] for x in xs for y in xs for z in xs], dtype=float)
    return pts


# ──────────────────────────────────────────────────────────────────────────────
# FFDLattice construction
# ──────────────────────────────────────────────────────────────────────────────

def test_ffd_lattice_construction():
    """FFDLattice can be constructed with l,m,n=2,2,2."""
    lat = make_unit_lattice(2, 2, 2)
    assert lat is not None
    assert lat.l == 2 and lat.m == 2 and lat.n == 2


def test_ffd_lattice_control_points_shape():
    """FFDLattice control_points has shape (l+1, m+1, n+1, 3)."""
    lat = make_unit_lattice(2, 2, 2)
    assert lat.control_points.shape == (3, 3, 3, 3)


def test_ffd_lattice_move_point():
    """FFDLattice.move_point displaces the correct control point."""
    lat = make_unit_lattice(2, 2, 2)
    original = lat.control_points[1, 1, 1].copy()
    delta = np.array([0.1, 0.2, -0.05])
    lat.move_point(1, 1, 1, delta)
    expected = original + delta
    np.testing.assert_allclose(lat.control_points[1, 1, 1], expected, atol=1e-12)


def test_ffd_lattice_set_point():
    """FFDLattice.set_point sets an absolute position."""
    lat = make_unit_lattice(2, 2, 2)
    new_pos = np.array([0.42, 0.73, 0.11])
    lat.set_point(0, 0, 2, new_pos)
    np.testing.assert_allclose(lat.control_points[0, 0, 2], new_pos, atol=1e-12)


def test_ffd_lattice_bbox_min_max():
    """FFDLattice stores bbox_min and bbox_max correctly."""
    bmin = np.array([-1.0, -2.0, 0.0])
    bmax = np.array([3.0, 4.0, 5.0])
    lat = FFDLattice(2, 2, 2, bmin, bmax)
    np.testing.assert_allclose(lat.bbox_min, bmin)
    np.testing.assert_allclose(lat.bbox_max, bmax)


# ──────────────────────────────────────────────────────────────────────────────
# bernstein basis
# ──────────────────────────────────────────────────────────────────────────────

def test_bernstein_B0_at_0():
    """B_n^0(0) = 1 for any n."""
    for n in [1, 2, 3, 4]:
        assert bernstein(n, 0, 0.0) == pytest.approx(1.0, abs=1e-12)


def test_bernstein_Bn_at_1():
    """B_n^n(1) = 1 for any n."""
    for n in [1, 2, 3, 4]:
        assert bernstein(n, n, 1.0) == pytest.approx(1.0, abs=1e-12)


def test_bernstein_partition_of_unity():
    """Bernstein polynomials form a partition of unity: Σ_i B_n^i(t) = 1."""
    for n in [1, 2, 3, 4]:
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            total = sum(bernstein(n, i, t) for i in range(n + 1))
            assert total == pytest.approx(1.0, abs=1e-10), (
                f"Partition of unity failed for n={n}, t={t}: sum={total}"
            )


# ──────────────────────────────────────────────────────────────────────────────
# apply_ffd
# ──────────────────────────────────────────────────────────────────────────────

def test_apply_ffd_unchanged_lattice_identity():
    """Unmodified lattice leaves input vertices unchanged."""
    lat = make_unit_lattice(2, 2, 2)
    verts = make_unit_verts(4)
    result = apply_ffd(verts, lat)
    np.testing.assert_allclose(result, verts, atol=1e-10,
                               err_msg="Undeformed FFD should be identity")


def test_apply_ffd_output_shape_same_as_input():
    """apply_ffd output has the same shape as the input."""
    lat = make_unit_lattice(2, 2, 2)
    verts = make_unit_verts(3)
    result = apply_ffd(verts, lat)
    assert result.shape == verts.shape


def test_apply_ffd_moved_point_deforms_nearby_vertices():
    """Moving a central control point deforms vertices near that region."""
    lat = make_unit_lattice(2, 2, 2)
    verts = make_unit_verts(4)
    result_before = apply_ffd(verts, lat)

    # Move the central control point significantly
    lat.move_point(1, 1, 1, np.array([0.3, 0.3, 0.3]))
    result_after = apply_ffd(verts, lat)

    # Some vertices should have moved
    max_diff = float(np.max(np.abs(result_after - result_before)))
    assert max_diff > 0.01, "Moving a control point should deform nearby vertices"


def test_apply_ffd_vertices_outside_bbox_no_crash():
    """Vertices outside the lattice bbox are handled gracefully (clamped, no crash)."""
    lat = make_unit_lattice(2, 2, 2)
    # Vertices well outside [0,1]^3
    verts_outside = np.array([
        [-5.0, -5.0, -5.0],
        [ 5.0,  5.0,  5.0],
        [ 2.0,  0.5,  0.5],
    ], dtype=float)
    result = apply_ffd(verts_outside, lat)
    assert result.shape == verts_outside.shape
    assert not np.any(np.isnan(result)), "Result should not contain NaN"


# ──────────────────────────────────────────────────────────────────────────────
# Lattice corner evaluation
# ──────────────────────────────────────────────────────────────────────────────

def test_ffd_evaluate_corner_000_equals_bbox_min():
    """Evaluating at (s,t,u)=(0,0,0) returns the lattice bbox_min control point."""
    lat = make_unit_lattice(2, 2, 2)
    result = lat.evaluate(0.0, 0.0, 0.0)
    # In a uniform undeformed lattice, (0,0,0) maps to bbox_min = [0,0,0]
    np.testing.assert_allclose(result, lat.control_points[0, 0, 0], atol=1e-10)


def test_ffd_evaluate_corner_111_equals_bbox_max():
    """Evaluating at (s,t,u)=(1,1,1) returns the lattice bbox_max control point."""
    lat = make_unit_lattice(2, 2, 2)
    result = lat.evaluate(1.0, 1.0, 1.0)
    # In a uniform undeformed lattice, (1,1,1) maps to bbox_max = [1,1,1]
    np.testing.assert_allclose(result, lat.control_points[-1, -1, -1], atol=1e-10)


# ──────────────────────────────────────────────────────────────────────────────
# Convenience deformers
# ──────────────────────────────────────────────────────────────────────────────

def test_ffd_twist_modifies_control_points():
    """ffd_twist modifies lattice control points (before/after differ)."""
    lat = make_unit_lattice(2, 2, 2)
    cp_before = lat.control_points.copy()
    ffd_twist(lat, axis=2, angle_per_unit=math.pi / 4)
    assert not np.allclose(lat.control_points, cp_before), \
        "ffd_twist should modify control points"


def test_ffd_taper_modifies_control_points():
    """ffd_taper modifies lattice control points."""
    lat = make_unit_lattice(2, 2, 2)
    cp_before = lat.control_points.copy()
    ffd_taper(lat, axis=2, factor=0.5)
    assert not np.allclose(lat.control_points, cp_before), \
        "ffd_taper should modify control points"


def test_ffd_bend_modifies_control_points():
    """ffd_bend modifies lattice control points."""
    lat = make_unit_lattice(2, 2, 2)
    cp_before = lat.control_points.copy()
    ffd_bend(lat, axis=0, radius=5.0)
    assert not np.allclose(lat.control_points, cp_before), \
        "ffd_bend should modify control points"


def test_ffd_twist_top_differs_from_untwisted():
    """After twist, points near the top of the lattice differ from the untwisted result."""
    lat_plain = make_unit_lattice(2, 2, 2)
    lat_twist = make_unit_lattice(2, 2, 2)
    ffd_twist(lat_twist, axis=2, angle_per_unit=math.pi / 2)

    # Create test vertices near the top (z ≈ 1)
    top_verts = np.array([
        [0.5, 0.5, 0.95],
        [0.3, 0.7, 0.9],
        [0.7, 0.3, 0.85],
    ], dtype=float)

    result_plain = apply_ffd(top_verts, lat_plain)
    result_twist = apply_ffd(top_verts, lat_twist)

    max_diff = float(np.max(np.abs(result_twist - result_plain)))
    assert max_diff > 0.01, (
        "Twisted lattice should produce different results near the top compared to plain"
    )


# ──────────────────────────────────────────────────────────────────────────────
# FFDEngine instantiation and RPC handlers
# ──────────────────────────────────────────────────────────────────────────────

def test_ffd_engine_instantiation():
    """FFDEngine can be instantiated without errors."""
    engine = FFDEngine()
    assert engine is not None


def test_ffd_engine_rpc_handlers_keys():
    """FFDEngine.rpc_handlers() contains all expected method names."""
    engine = FFDEngine()
    handlers = engine.rpc_handlers()
    expected = {
        "ffd.create_lattice",
        "ffd.move_point",
        "ffd.apply",
        "ffd.twist",
        "ffd.taper",
        "ffd.bend",
    }
    assert expected.issubset(set(handlers.keys()))
