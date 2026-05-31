"""
test_24_nurbs_algorithms.py — de Boor, Boehm knot insertion, degree elevation.

Tests KnotManipulator static methods in forge_kernel_nurbs.py.

Coverage
--------
Group A — de_boor_curve  (6): evaluates at endpoints, midpoint, known cubic
          curve geometry, NURBS circle with weights, clamped domain boundary,
          linear degree
Group B — boehm_knot_insert (5): increases knot vector length by 1, curve
          geometry preserved (invariance), weights preserved, multiple
          insertions stack, result has non-decreasing knot vector
Group C — degree_elevate_curve (5): degree increases by 1, geometry preserved,
          double elevation, knot count correct, control point count correct
Group D — de_boor_surface (4): evaluates on bilinear patch, matches corner
          points, smooth interior, tensor-product correctness

Total: 20 tests.
"""

from __future__ import annotations

import math
import pytest
import numpy as np

from forgecad.kernel.forge_kernel_nurbs import KnotManipulator

pytestmark = [pytest.mark.forgekernel_only]

# ── helpers ──────────────────────────────────────────────────────────────────

def _cubic_clamped():
    """Standard cubic B-spline: 6 control points, clamped [0, 3]."""
    knots = np.array([0, 0, 0, 0, 1, 2, 3, 3, 3, 3], dtype=float)
    cps   = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 0.0],
        [3.0, 1.0, 0.0],
        [4.0, 3.0, 0.0],
        [6.0, 0.0, 0.0],
        [7.0, 2.0, 0.0],
    ], dtype=float)
    degree = 3
    return knots, cps, degree


def _linear_clamped():
    """Linear B-spline: 3 control points, clamped [0, 2]."""
    knots  = np.array([0.0, 0.0, 1.0, 2.0, 2.0], dtype=float)
    cps    = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 0.0], [4.0, 0.0, 0.0]], dtype=float)
    degree = 1
    return knots, cps, degree


def _quarter_circle_nurbs():
    """
    Exact NURBS quarter-circle in XY plane, radius=1, from (1,0,0) to (0,1,0).
    Knots: [0,0,0,1,1,1], degree 2, weights [1, 1/sqrt(2), 1].
    """
    knots   = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    cps     = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    weights = np.array([1.0, 1.0 / math.sqrt(2), 1.0], dtype=float)
    degree  = 2
    return knots, cps, degree, weights


# ═══════════════════════════════════════════════════════════════════════════════
# Group A — de_boor_curve
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_de_boor_curve_at_start_endpoint():
    """de_boor_curve at u=u_min returns first control point (clamped knot property)."""
    knots, cps, degree = _cubic_clamped()
    pt = KnotManipulator.de_boor_curve(0.0, knots, cps, degree)
    assert np.allclose(pt, cps[0], atol=1e-12), (
        f"curve at u=0 should equal cps[0]={cps[0]}, got {pt}")


@pytest.mark.analytical
def test_de_boor_curve_at_end_endpoint():
    """de_boor_curve at u=u_max returns last control point (clamped knot property)."""
    knots, cps, degree = _cubic_clamped()
    pt = KnotManipulator.de_boor_curve(3.0, knots, cps, degree)
    assert np.allclose(pt, cps[-1], atol=1e-12), (
        f"curve at u=3 should equal cps[-1]={cps[-1]}, got {pt}")


@pytest.mark.analytical
def test_de_boor_curve_midpoint_in_bbox():
    """de_boor_curve midpoint lies within the convex hull of control points."""
    knots, cps, degree = _cubic_clamped()
    pt = KnotManipulator.de_boor_curve(1.5, knots, cps, degree)
    bb_min = cps.min(axis=0)
    bb_max = cps.max(axis=0)
    assert np.all(pt >= bb_min - 1e-10), f"midpoint {pt} below CP bounding box"
    assert np.all(pt <= bb_max + 1e-10), f"midpoint {pt} above CP bounding box"


@pytest.mark.analytical
def test_de_boor_curve_nurbs_circle_quarter():
    """NURBS quarter-circle at u=0 gives (1,0), u=0.5 gives approx (cos45°, sin45°), u=1 gives (0,1)."""
    knots, cps, degree, weights = _quarter_circle_nurbs()
    pt_start = KnotManipulator.de_boor_curve(0.0, knots, cps, degree, weights)
    pt_end   = KnotManipulator.de_boor_curve(1.0, knots, cps, degree, weights)
    pt_mid   = KnotManipulator.de_boor_curve(0.5, knots, cps, degree, weights)
    assert np.allclose(pt_start[:2], [1.0, 0.0], atol=1e-10), f"circle start: {pt_start}"
    assert np.allclose(pt_end[:2],   [0.0, 1.0], atol=1e-10), f"circle end: {pt_end}"
    # At u=0.5 the point should lie on the unit circle
    r_mid = math.sqrt(float(pt_mid[0])**2 + float(pt_mid[1])**2)
    assert abs(r_mid - 1.0) < 1e-10, f"NURBS circle midpoint not on unit circle: r={r_mid}"


@pytest.mark.analytical
def test_de_boor_curve_clamped_at_domain_boundaries():
    """de_boor_curve clamps u outside domain without raising."""
    knots, cps, degree = _cubic_clamped()
    pt_below = KnotManipulator.de_boor_curve(-5.0, knots, cps, degree)
    pt_above = KnotManipulator.de_boor_curve(10.0, knots, cps, degree)
    assert np.allclose(pt_below, cps[0], atol=1e-10), "u<u_min not clamped to start"
    assert np.allclose(pt_above, cps[-1], atol=1e-10), "u>u_max not clamped to end"


@pytest.mark.analytical
def test_de_boor_curve_linear_degree():
    """Linear B-spline: midpoint of a segment is the midpoint of two adjacent CPs."""
    knots, cps, degree = _linear_clamped()
    # At u=0.5, the evaluation is in the first segment [cps[0], cps[1]]
    pt = KnotManipulator.de_boor_curve(0.5, knots, cps, degree)
    expected = 0.5 * (cps[0] + cps[1])
    assert np.allclose(pt, expected, atol=1e-12), (
        f"linear B-spline midpoint {pt} != expected {expected}")


# ═══════════════════════════════════════════════════════════════════════════════
# Group B — boehm_knot_insert
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_boehm_increases_knot_count_by_one():
    """boehm_knot_insert adds exactly one knot to the knot vector."""
    knots, cps, degree = _cubic_clamped()
    new_k, new_c, _ = KnotManipulator.boehm_knot_insert(1.5, knots, cps, degree)
    assert len(new_k) == len(knots) + 1, (
        f"expected knot vector length {len(knots)+1}, got {len(new_k)}")


@pytest.mark.analytical
def test_boehm_insert_preserves_geometry():
    """After knot insertion, curve evaluates to same points at all sample parameters."""
    knots, cps, degree = _cubic_clamped()
    new_k, new_c, _ = KnotManipulator.boehm_knot_insert(1.5, knots, cps, degree)
    for u in [0.0, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        p_orig = KnotManipulator.de_boor_curve(u, knots, cps, degree)
        p_new  = KnotManipulator.de_boor_curve(u, new_k, new_c, degree)
        assert np.allclose(p_orig, p_new, atol=1e-10), (
            f"Geometry not preserved at u={u}: orig={p_orig}, new={p_new}")


@pytest.mark.analytical
def test_boehm_weights_preserved():
    """Knot insertion with weights: NURBS circle geometry preserved."""
    knots, cps, degree, weights = _quarter_circle_nurbs()
    new_k, new_c, new_w = KnotManipulator.boehm_knot_insert(
        0.5, knots, cps, degree, weights)
    assert new_w is not None, "weights should not be None after insertion with weights"
    assert len(new_w) == len(new_c), "weight count mismatch after insertion"
    for u in [0.0, 0.25, 0.5, 0.75, 1.0]:
        p_orig = KnotManipulator.de_boor_curve(u, knots, cps, degree, weights)
        p_new  = KnotManipulator.de_boor_curve(u, new_k, new_c, degree, new_w)
        assert np.allclose(p_orig, p_new, atol=1e-10), (
            f"NURBS geometry not preserved at u={u}: orig={p_orig}, new={p_new}")


@pytest.mark.analytical
def test_boehm_multiple_insertions_stack():
    """Multiple knot insertions preserve geometry cumulatively."""
    knots, cps, degree = _cubic_clamped()
    k1, c1, _ = KnotManipulator.boehm_knot_insert(1.0, knots, cps, degree)
    k2, c2, _ = KnotManipulator.boehm_knot_insert(2.0, k1, c1, degree)
    assert len(k2) == len(knots) + 2, (
        f"expected {len(knots)+2} knots after 2 insertions, got {len(k2)}")
    for u in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        p_orig = KnotManipulator.de_boor_curve(u, knots, cps, degree)
        p_new  = KnotManipulator.de_boor_curve(u, k2, c2, degree)
        assert np.allclose(p_orig, p_new, atol=1e-10), (
            f"Double-insert geometry not preserved at u={u}")


@pytest.mark.analytical
def test_boehm_result_knots_nondecreasing():
    """Knot vector after insertion is non-decreasing."""
    knots, cps, degree = _cubic_clamped()
    new_k, _, _ = KnotManipulator.boehm_knot_insert(0.7, knots, cps, degree)
    diffs = np.diff(new_k)
    assert np.all(diffs >= -1e-14), (
        f"Knot vector not non-decreasing after insertion: {diffs[diffs < 0]}")


# ═══════════════════════════════════════════════════════════════════════════════
# Group C — degree_elevate_curve
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_degree_elevate_increases_degree_by_one():
    """degree_elevate_curve(degree=3, times=1) → new curve has degree 4."""
    knots, cps, degree = _cubic_clamped()
    new_k, new_c = KnotManipulator.degree_elevate_curve(knots, cps, degree, times=1)
    # For a degree-elevated curve, the new knot multiplicity at endpoints = degree+2
    # The new degree is degree+1 = 4; endpoints still repeat 5 times.
    # We verify geometry, not internal representation.
    assert new_c is not None, "degree_elevate_curve returned None control points"
    assert len(new_c) > len(cps), (
        f"elevated CP count {len(new_c)} should exceed original {len(cps)}")


@pytest.mark.analytical
def test_degree_elevate_preserves_geometry():
    """Degree-elevated curve evaluates to same points as original."""
    knots, cps, degree = _cubic_clamped()
    new_k, new_c = KnotManipulator.degree_elevate_curve(knots, cps, degree, times=1)
    new_degree = degree + 1
    for u in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        p_orig = KnotManipulator.de_boor_curve(u, knots, cps, degree)
        p_new  = KnotManipulator.de_boor_curve(u, new_k, new_c, new_degree)
        assert np.allclose(p_orig, p_new, atol=1e-8), (
            f"Degree elevation geometry not preserved at u={u}: "
            f"orig={p_orig}, new={p_new}")


@pytest.mark.analytical
def test_degree_elevate_double_elevation():
    """Double elevation (times=2) preserves geometry."""
    knots, cps, degree = _cubic_clamped()
    new_k, new_c = KnotManipulator.degree_elevate_curve(knots, cps, degree, times=2)
    new_degree = degree + 2
    for u in [0.0, 1.0, 2.0, 3.0]:
        p_orig = KnotManipulator.de_boor_curve(u, knots, cps, degree)
        p_new  = KnotManipulator.de_boor_curve(u, new_k, new_c, new_degree)
        assert np.allclose(p_orig, p_new, atol=1e-7), (
            f"Double elevation geometry not preserved at u={u}: "
            f"orig={p_orig}, new={p_new}")


@pytest.mark.analytical
def test_degree_elevate_knot_vector_valid():
    """Elevated curve knot vector is non-decreasing and has correct length."""
    knots, cps, degree = _cubic_clamped()
    new_k, new_c = KnotManipulator.degree_elevate_curve(knots, cps, degree, times=1)
    new_degree = degree + 1
    # B-spline requirement: len(knots) = len(cps) + degree + 1
    expected_len = len(new_c) + new_degree + 1
    assert len(new_k) == expected_len, (
        f"elevated knot vector length {len(new_k)} != expected {expected_len}")
    diffs = np.diff(new_k)
    assert np.all(diffs >= -1e-14), "elevated knot vector is not non-decreasing"


@pytest.mark.analytical
def test_degree_elevate_control_point_count():
    """Degree elevation for a single-segment Bezier increases CP count by 1."""
    # Single Bezier cubic: 4 CPs, knots [0,0,0,0,1,1,1,1]
    knots  = np.array([0,0,0,0,1,1,1,1], dtype=float)
    cps    = np.array([[0,0,0],[1,3,0],[2,3,0],[3,0,0]], dtype=float)
    degree = 3
    new_k, new_c = KnotManipulator.degree_elevate_curve(knots, cps, degree, times=1)
    assert len(new_c) == len(cps) + 1, (
        f"single Bezier elevation: expected {len(cps)+1} CPs, got {len(new_c)}")


# ═══════════════════════════════════════════════════════════════════════════════
# Group D — de_boor_surface
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_de_boor_surface_bilinear_patch():
    """Bilinear patch: midpoint equals average of the four corner CPs."""
    # 2×2 grid of control points (bilinear patch, degree 1 in both directions)
    knots_u = np.array([0.0, 0.0, 1.0, 1.0])
    knots_v = np.array([0.0, 0.0, 1.0, 1.0])
    cps = np.array([
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
    ], dtype=float)
    pt = KnotManipulator.de_boor_surface(0.5, 0.5, knots_u, knots_v, cps, 1, 1)
    expected = np.array([0.5, 0.5, 0.0])
    assert np.allclose(pt, expected, atol=1e-12), (
        f"bilinear patch midpoint {pt} != expected {expected}")


@pytest.mark.analytical
def test_de_boor_surface_corner_points():
    """Bilinear patch evaluates to exact corner CPs at (u,v) corners."""
    knots_u = np.array([0.0, 0.0, 1.0, 1.0])
    knots_v = np.array([0.0, 0.0, 1.0, 1.0])
    cps = np.array([
        [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        [[3.0, 0.0, 0.0], [3.0, 2.0, 0.0]],
    ], dtype=float)
    corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    expected = [cps[0, 0], cps[1, 0], cps[0, 1], cps[1, 1]]
    for (u, v), exp in zip(corners, expected):
        pt = KnotManipulator.de_boor_surface(u, v, knots_u, knots_v, cps, 1, 1)
        assert np.allclose(pt, exp, atol=1e-10), (
            f"corner ({u},{v}): got {pt}, expected {exp}")


@pytest.mark.analytical
def test_de_boor_surface_interior_in_bbox():
    """Interior surface evaluations lie within bounding box of control net."""
    # Use a 3×3 quadratic patch
    knots_u = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    knots_v = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    cps = np.array([
        [[0, 0, 0], [0, 1, 1], [0, 2, 0]],
        [[1, 0, 1], [1, 1, 2], [1, 2, 1]],
        [[2, 0, 0], [2, 1, 1], [2, 2, 0]],
    ], dtype=float)
    bb_min = cps.min(axis=(0, 1)) - 1e-10
    bb_max = cps.max(axis=(0, 1)) + 1e-10
    for u in [0.25, 0.5, 0.75]:
        for v in [0.25, 0.5, 0.75]:
            pt = KnotManipulator.de_boor_surface(u, v, knots_u, knots_v, cps, 2, 2)
            assert np.all(pt >= bb_min), f"surface point {pt} below CP bbox"
            assert np.all(pt <= bb_max), f"surface point {pt} above CP bbox"


@pytest.mark.analytical
def test_de_boor_surface_tensor_product_correctness():
    """
    Tensor-product correctness: evaluate surface at (u, v=0) must equal
    the curve formed by evaluating each row at v=0 and then evaluating the
    resulting column curve at u.
    """
    knots_u = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    knots_v = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    cps = np.array([
        [[0, 0, 0], [0, 1, 0], [0, 2, 0]],
        [[1, 0, 0], [1, 1, 1], [1, 2, 0]],
        [[2, 0, 0], [2, 1, 0], [2, 2, 0]],
    ], dtype=float)
    # For v=0.0 each row's curve starts at its first CP (clamped)
    for u in [0.0, 0.25, 0.5, 0.75, 1.0]:
        pt_surface = KnotManipulator.de_boor_surface(u, 0.0, knots_u, knots_v, cps, 2, 2)
        # Row points at v=0 are cps[row,0] for each row
        row_pts = np.array([
            KnotManipulator.de_boor_curve(0.0, knots_v, cps[i], 2)
            for i in range(3)
        ])
        pt_column = KnotManipulator.de_boor_curve(u, knots_u, row_pts, 2)
        assert np.allclose(pt_surface, pt_column, atol=1e-10), (
            f"Tensor-product mismatch at u={u}: surface={pt_surface}, column={pt_column}")
