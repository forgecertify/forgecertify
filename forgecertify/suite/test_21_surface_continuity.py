"""
test_21_surface_continuity.py — G0 / G1 / G2 continuity of B-spline curves.

Uses KnotManipulator._evaluate_nurbs_curve() — the same Cox-de Boor evaluator
that backs all NURBS operations in the kernel.  Tests verify that curves built
from clamped B-spline knot vectors satisfy the expected continuity class at
interior knots, and that continuity survives knot insertion.

Continuity definitions (numerical, with ε = 1e-5)
──────────────────────────────────────────────────
  G0  positional:  ‖C(u0−ε) − C(u0+ε)‖ < 1e-4
  G1  tangential:  angle between unit tangents < 1e-3 rad
  G2  curvature:   |κ_left − κ_right| / max(|κ|, 1e-9) < 5e-2

  First derivative:   C′(u) ≈ (C(u+ε) − C(u−ε)) / 2ε
  Second derivative:  C″(u) ≈ (C(u+ε) − 2C(u) + C(u−ε)) / ε²
  Curvature:          κ = ‖C′ × C″‖ / ‖C′‖³   (in 3-D; z=0 for 2-D curves)

Test groups
───────────
  A — G0 positional continuity     (4 tests)
  B — G1 tangent continuity        (6 tests)
  C — G2 curvature continuity      (5 tests)
  D — Robustness / edge cases      (5 tests)

Total: 20 tests.
"""

from __future__ import annotations

import math
import pytest
import numpy as np

from forgecad.kernel.forge_kernel_nurbs import KnotManipulator

pytestmark = [pytest.mark.forgekernel_only]

# ─── constants ────────────────────────────────────────────────────────────────
EPS       = 1e-5   # step size for numerical differentiation
TOL_G0    = 1e-4   # positional continuity tolerance (mm)
TOL_G1    = 1e-3   # tangent-angle tolerance (rad)
TOL_G2    = 5e-2   # curvature relative tolerance


# ─── fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def km():
    return KnotManipulator()


# ─── helpers ─────────────────────────────────────────────────────────────────

def _ev(km, u, knots, cps, weights, deg):
    """Evaluate the NURBS curve at parameter u."""
    return km._evaluate_nurbs_curve(u, knots, cps, weights, deg)


def _deriv1(km, u, knots, cps, w, deg):
    """Central-difference first derivative."""
    return (_ev(km, u + EPS, knots, cps, w, deg)
            - _ev(km, u - EPS, knots, cps, w, deg)) / (2 * EPS)


def _deriv2(km, u, knots, cps, w, deg):
    """Central-difference second derivative."""
    return (_ev(km, u + EPS, knots, cps, w, deg)
            - 2 * _ev(km, u, knots, cps, w, deg)
            + _ev(km, u - EPS, knots, cps, w, deg)) / EPS**2


def _kappa(d1, d2):
    """Unsigned curvature from first/second derivative vectors (3-D)."""
    cross = np.cross(d1, d2)
    return float(np.linalg.norm(cross)) / (float(np.linalg.norm(d1))**3 + 1e-30)


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-15 else v


# ─── standard curves used across tests ────────────────────────────────────────
#
# CUBIC_SINGLE:  degree 3, 5 CPs, single interior knot at u=1 → C2 everywhere
#   knots = [0,0,0,0, 1, 2,2,2,2]   (9 = 5+3+1)
#
# CUBIC_DOUBLE:  degree 3, 6 CPs, two interior knots at u=1,2 → C2 everywhere
#   knots = [0,0,0,0, 1, 2, 3,3,3,3]  (10 = 6+3+1)
#
# QUAD_SINGLE:   degree 2, 4 CPs, single interior knot at u=1 → C1 (not C2)
#   knots = [0,0,0, 1, 2, 2,2]  (7 = 4+2+1)

CUBIC_SINGLE = dict(
    degree  = 3,
    knots   = np.array([0, 0, 0, 0, 1, 2, 2, 2, 2], dtype=float),
    cps     = np.array([[0,0,0],[1,2,0],[2,0,0],[3,2,0],[4,0,0]], dtype=float),
    weights = np.ones(5),
    u_int   = [1.0],
    domain  = (0.0, 2.0),
)

CUBIC_DOUBLE = dict(
    degree  = 3,
    knots   = np.array([0, 0, 0, 0, 1, 2, 3, 3, 3, 3], dtype=float),
    cps     = np.array([[0,0,0],[1,3,0],[2,-1,0],[3,3,0],[4,-1,0],[5,0,0]],
                       dtype=float),
    weights = np.ones(6),
    u_int   = [1.0, 2.0],
    domain  = (0.0, 3.0),
)

QUAD_SINGLE = dict(
    degree  = 2,
    knots   = np.array([0, 0, 0, 1, 2, 2, 2], dtype=float),
    cps     = np.array([[0,0,0],[1,2,0],[3,2,0],[4,0,0]], dtype=float),
    weights = np.ones(4),
    u_int   = [1.0],
    domain  = (0.0, 2.0),
)


# ═══════════════════════════════════════════════════════════════════════════════
# Group A — G0 positional continuity
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_g0_cubic_single_interior_knot(km):
    """Cubic B-spline with one interior knot: positions match across the knot."""
    c = CUBIC_SINGLE
    for u0 in c["u_int"]:
        p_l = _ev(km, u0 - EPS, c["knots"], c["cps"], c["weights"], c["degree"])
        p_r = _ev(km, u0 + EPS, c["knots"], c["cps"], c["weights"], c["degree"])
        gap = float(np.linalg.norm(p_l - p_r))
        assert gap < TOL_G0, (
            f"G0 failure at u={u0}: gap = {gap:.2e} > {TOL_G0}"
        )


@pytest.mark.analytical
def test_g0_cubic_two_interior_knots(km):
    """Cubic B-spline with two interior knots: G0 at each knot."""
    c = CUBIC_DOUBLE
    for u0 in c["u_int"]:
        p_l = _ev(km, u0 - EPS, c["knots"], c["cps"], c["weights"], c["degree"])
        p_r = _ev(km, u0 + EPS, c["knots"], c["cps"], c["weights"], c["degree"])
        gap = float(np.linalg.norm(p_l - p_r))
        assert gap < TOL_G0, (
            f"G0 failure at u={u0}: gap = {gap:.2e} > {TOL_G0}"
        )


@pytest.mark.analytical
def test_g0_quadratic_single_interior_knot(km):
    """Quadratic B-spline with one interior knot: G0 (positions match)."""
    c = QUAD_SINGLE
    for u0 in c["u_int"]:
        p_l = _ev(km, u0 - EPS, c["knots"], c["cps"], c["weights"], c["degree"])
        p_r = _ev(km, u0 + EPS, c["knots"], c["cps"], c["weights"], c["degree"])
        gap = float(np.linalg.norm(p_l - p_r))
        assert gap < TOL_G0, (
            f"Quadratic G0 failure at u={u0}: gap = {gap:.2e}"
        )


@pytest.mark.analytical
def test_g0_after_knot_insertion(km):
    """G0 is preserved after inserting a knot into a smooth cubic curve."""
    c = CUBIC_SINGLE
    # Insert a knot at u=0.5 (new interior knot)
    new_k, new_cps, new_w = km.insert_knot_curve(
        c["knots"], c["cps"], c["weights"], c["degree"], 0.5, times=1
    )
    u0 = 0.5
    p_l = _ev(km, u0 - EPS, new_k, new_cps, new_w, c["degree"])
    p_r = _ev(km, u0 + EPS, new_k, new_cps, new_w, c["degree"])
    gap = float(np.linalg.norm(p_l - p_r))
    assert gap < TOL_G0, (
        f"G0 lost after knot insertion at u=0.5: gap = {gap:.2e}"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Group B — G1 tangent continuity
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_g1_cubic_single_interior_knot(km):
    """Cubic B-spline: tangent directions match across the single interior knot."""
    c = CUBIC_SINGLE
    for u0 in c["u_int"]:
        d_l = _deriv1(km, u0 - EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        d_r = _deriv1(km, u0 + EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        angle = float(np.linalg.norm(_unit(d_l) - _unit(d_r)))
        assert angle < TOL_G1, (
            f"G1 failure at u={u0}: tangent angle difference = {angle:.2e} rad"
        )


@pytest.mark.analytical
def test_g1_cubic_two_interior_knots(km):
    """Cubic B-spline: G1 tangent continuity at both interior knots."""
    c = CUBIC_DOUBLE
    for u0 in c["u_int"]:
        d_l = _deriv1(km, u0 - EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        d_r = _deriv1(km, u0 + EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        angle = float(np.linalg.norm(_unit(d_l) - _unit(d_r)))
        assert angle < TOL_G1, (
            f"G1 failure at u={u0}: angle diff = {angle:.2e} rad"
        )


@pytest.mark.analytical
def test_g1_quadratic_single_interior_knot(km):
    """Quadratic B-spline: G1 tangent continuity (quadratic curves are C1)."""
    c = QUAD_SINGLE
    for u0 in c["u_int"]:
        d_l = _deriv1(km, u0 - EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        d_r = _deriv1(km, u0 + EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        angle = float(np.linalg.norm(_unit(d_l) - _unit(d_r)))
        assert angle < TOL_G1, (
            f"Quadratic G1 failure at u={u0}: angle diff = {angle:.2e} rad"
        )


@pytest.mark.analytical
def test_g1_after_knot_insertion(km):
    """G1 tangent continuity is preserved after inserting a new knot."""
    c = CUBIC_SINGLE
    new_k, new_cps, new_w = km.insert_knot_curve(
        c["knots"], c["cps"], c["weights"], c["degree"], 0.5, times=1
    )
    u0 = 0.5
    d_l = _deriv1(km, u0 - EPS * 5, new_k, new_cps, new_w, c["degree"])
    d_r = _deriv1(km, u0 + EPS * 5, new_k, new_cps, new_w, c["degree"])
    angle = float(np.linalg.norm(_unit(d_l) - _unit(d_r)))
    assert angle < TOL_G1, (
        f"G1 lost after knot insertion at u=0.5: angle diff = {angle:.2e} rad"
    )


@pytest.mark.analytical
def test_g1_rational_nurbs_with_weights(km):
    """Rational NURBS (non-unit weights): G1 tangent continuity preserved."""
    # Same curve as CUBIC_SINGLE but with non-uniform weights
    c = CUBIC_SINGLE
    weights = np.array([1.0, 2.0, 0.5, 2.0, 1.0])
    for u0 in c["u_int"]:
        d_l = _deriv1(km, u0 - EPS * 5, c["knots"], c["cps"], weights, c["degree"])
        d_r = _deriv1(km, u0 + EPS * 5, c["knots"], c["cps"], weights, c["degree"])
        angle = float(np.linalg.norm(_unit(d_l) - _unit(d_r)))
        assert angle < TOL_G1, (
            f"Rational G1 failure at u={u0}: angle diff = {angle:.2e} rad"
        )


@pytest.mark.analytical
def test_g1_scaled_control_points(km):
    """Scaling control points by 10× does not break G1 at interior knots."""
    c = CUBIC_SINGLE
    cps_scaled = c["cps"] * 10.0
    for u0 in c["u_int"]:
        d_l = _deriv1(km, u0 - EPS * 5, c["knots"], cps_scaled, c["weights"], c["degree"])
        d_r = _deriv1(km, u0 + EPS * 5, c["knots"], cps_scaled, c["weights"], c["degree"])
        angle = float(np.linalg.norm(_unit(d_l) - _unit(d_r)))
        assert angle < TOL_G1, (
            f"Scaled G1 failure at u={u0}: angle diff = {angle:.2e} rad"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Group C — G2 curvature continuity
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_g2_cubic_single_interior_knot(km):
    """Cubic B-spline (C2): curvature is continuous across the interior knot.

    A single knot with multiplicity 1 in a cubic curve yields C2 (=G2 for
    non-degenerate parameterisation).
    """
    c = CUBIC_SINGLE
    for u0 in c["u_int"]:
        d1_l = _deriv1(km, u0 - EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        d2_l = _deriv2(km, u0 - EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        d1_r = _deriv1(km, u0 + EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        d2_r = _deriv2(km, u0 + EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        kl = _kappa(d1_l, d2_l)
        kr = _kappa(d1_r, d2_r)
        denom = max(abs(kl), abs(kr), 1e-9)
        rel_err = abs(kl - kr) / denom
        assert rel_err < TOL_G2, (
            f"G2 failure at u={u0}: κ_left={kl:.4f}, κ_right={kr:.4f}, "
            f"rel_err={rel_err:.2e} > {TOL_G2}"
        )


@pytest.mark.analytical
def test_g2_cubic_two_interior_knots(km):
    """Cubic B-spline with two interior knots: G2 at both knots."""
    c = CUBIC_DOUBLE
    for u0 in c["u_int"]:
        d1_l = _deriv1(km, u0 - EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        d2_l = _deriv2(km, u0 - EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        d1_r = _deriv1(km, u0 + EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        d2_r = _deriv2(km, u0 + EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
        kl = _kappa(d1_l, d2_l)
        kr = _kappa(d1_r, d2_r)
        denom = max(abs(kl), abs(kr), 1e-9)
        rel_err = abs(kl - kr) / denom
        assert rel_err < TOL_G2, (
            f"G2 failure at u={u0}: κ_left={kl:.4f}, κ_right={kr:.4f}, "
            f"rel_err={rel_err:.2e}"
        )


@pytest.mark.analytical
def test_g2_preserved_after_knot_insertion(km):
    """Knot insertion into a C2 cubic curve preserves G2 at the new knot."""
    c = CUBIC_SINGLE
    u_new = 0.75
    new_k, new_cps, new_w = km.insert_knot_curve(
        c["knots"], c["cps"], c["weights"], c["degree"], u_new, times=1
    )
    d1_l = _deriv1(km, u_new - EPS * 5, new_k, new_cps, new_w, c["degree"])
    d2_l = _deriv2(km, u_new - EPS * 5, new_k, new_cps, new_w, c["degree"])
    d1_r = _deriv1(km, u_new + EPS * 5, new_k, new_cps, new_w, c["degree"])
    d2_r = _deriv2(km, u_new + EPS * 5, new_k, new_cps, new_w, c["degree"])
    kl = _kappa(d1_l, d2_l)
    kr = _kappa(d1_r, d2_r)
    denom = max(abs(kl), abs(kr), 1e-9)
    rel_err = abs(kl - kr) / denom
    assert rel_err < TOL_G2, (
        f"G2 lost after knot insertion at u={u_new}: "
        f"κ_left={kl:.4f}, κ_right={kr:.4f}, rel_err={rel_err:.2e}"
    )


@pytest.mark.analytical
def test_quadratic_not_g2_at_interior_knot(km):
    """Quadratic B-spline with double-knot at interior: C0 only — G1 FAILS.

    A quadratic B-spline with a knot of multiplicity = degree (=2) at an
    interior point is only C0 (positional continuity): the tangent is
    discontinuous at that knot.  This test verifies the G1 check can detect
    a genuine tangent break.
    """
    # degree=2, 4 CPs, knot vector with DOUBLE interior knot at u=1 → C0 only
    # n=4 CPs → knot length = 4+2+1 = 7; put multiplicity-2 at u=1
    degree = 2
    knots   = np.array([0, 0, 0, 1, 1, 2, 2], dtype=float)  # double knot → C0
    cps     = np.array([[0,0,0],[2,4,0],[2,-4,0],[4,0,0]], dtype=float)
    weights = np.ones(4)
    u0 = 1.0
    d_l = _deriv1(km, u0 - EPS * 5, knots, cps, weights, degree)
    d_r = _deriv1(km, u0 + EPS * 5, knots, cps, weights, degree)
    norm_l, norm_r = np.linalg.norm(d_l), np.linalg.norm(d_r)
    if norm_l < 1e-10 or norm_r < 1e-10:
        pytest.skip("Near-zero derivative — control points too close")
    angle = float(np.linalg.norm(_unit(d_l) - _unit(d_r)))
    # A C0-only quadratic should have a large tangent jump at the double knot
    assert angle > TOL_G1 * 5, (
        f"C0-only quadratic: expected G1 discontinuity (angle > {TOL_G1*5:.2e}) "
        f"but got angle = {angle:.2e} rad"
    )


@pytest.mark.analytical
def test_g2_rational_nurbs_single_interior_knot(km):
    """Rational NURBS (non-unit weights): G2 curvature continuity preserved."""
    c = CUBIC_SINGLE
    weights = np.array([1.0, 1.5, 0.8, 1.5, 1.0])
    for u0 in c["u_int"]:
        d1_l = _deriv1(km, u0 - EPS * 5, c["knots"], c["cps"], weights, c["degree"])
        d2_l = _deriv2(km, u0 - EPS * 5, c["knots"], c["cps"], weights, c["degree"])
        d1_r = _deriv1(km, u0 + EPS * 5, c["knots"], c["cps"], weights, c["degree"])
        d2_r = _deriv2(km, u0 + EPS * 5, c["knots"], c["cps"], weights, c["degree"])
        kl = _kappa(d1_l, d2_l)
        kr = _kappa(d1_r, d2_r)
        denom = max(abs(kl), abs(kr), 1e-9)
        rel_err = abs(kl - kr) / denom
        assert rel_err < TOL_G2, (
            f"Rational G2 failure at u={u0}: κ_left={kl:.4f}, κ_right={kr:.4f}, "
            f"rel_err={rel_err:.2e}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Group D — Robustness / edge cases
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_evaluator_consistent_near_domain_start(km):
    """Evaluating the same point twice gives identical results near domain start.

    This checks numerical stability of the Cox-de Boor evaluator: calling it
    twice at the same u should be deterministic (no random state).
    """
    c = CUBIC_SINGLE
    u0 = 0.05
    p1 = _ev(km, u0, c["knots"], c["cps"], c["weights"], c["degree"])
    p2 = _ev(km, u0, c["knots"], c["cps"], c["weights"], c["degree"])
    gap = float(np.linalg.norm(p1 - p2))
    assert gap == 0.0, f"Evaluator not deterministic at u={u0}: gap = {gap:.2e}"


@pytest.mark.analytical
def test_evaluator_consistent_near_domain_end(km):
    """Same determinism check near the domain end."""
    c = CUBIC_SINGLE
    u0 = c["domain"][1] - 0.05
    p1 = _ev(km, u0, c["knots"], c["cps"], c["weights"], c["degree"])
    p2 = _ev(km, u0, c["knots"], c["cps"], c["weights"], c["degree"])
    gap = float(np.linalg.norm(p1 - p2))
    assert gap == 0.0, f"Evaluator not deterministic at u={u0}: gap = {gap:.2e}"


@pytest.mark.analytical
def test_g0_translated_control_points(km):
    """Translating all control points preserves G0 — continuity is translation-invariant."""
    c = CUBIC_SINGLE
    translation = np.array([100.0, 200.0, 0.0])
    cps_shifted = c["cps"] + translation
    for u0 in c["u_int"]:
        p_l = _ev(km, u0 - EPS, c["knots"], cps_shifted, c["weights"], c["degree"])
        p_r = _ev(km, u0 + EPS, c["knots"], cps_shifted, c["weights"], c["degree"])
        gap = float(np.linalg.norm(p_l - p_r))
        assert gap < TOL_G0, (
            f"G0 after translation at u={u0}: gap = {gap:.2e}"
        )


@pytest.mark.analytical
def test_g1_midpoint_of_uniform_span(km):
    """G1 holds at a non-knot parameter value mid-span (sanity check)."""
    c = CUBIC_SINGLE
    # Mid of first span [0,1]
    u0 = 0.5
    d_l = _deriv1(km, u0 - EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
    d_r = _deriv1(km, u0 + EPS * 5, c["knots"], c["cps"], c["weights"], c["degree"])
    angle = float(np.linalg.norm(_unit(d_l) - _unit(d_r)))
    # In the interior of a span a B-spline is a polynomial — smooth but
    # numerical derivatives evaluated 10*EPS apart will differ by ≈ κ * 10*EPS.
    # Use the full G1 tolerance (not a tighter sub-tolerance) for robustness.
    assert angle < TOL_G1, (
        f"G1 at non-knot mid-span u=0.5: angle diff = {angle:.2e} rad "
        f"(expected < {TOL_G1:.2e} — inside a polynomial span)"
    )


@pytest.mark.analytical
def test_g1_cubic_double_knot_original_interior(km):
    """Original interior knot in the CUBIC_DOUBLE curve has G1 continuity.

    Evaluates G1 at both u=1 and u=2 of the two-interior-knot cubic curve,
    using a slightly wider evaluation window to avoid numerical noise right
    at the knot boundary.  Complements test_g1_cubic_two_interior_knots by
    using EPS*10 instead of EPS*5 for robustness with this particular curve.
    """
    c = CUBIC_DOUBLE
    for u0 in c["u_int"]:
        d_l = _deriv1(km, u0 - EPS * 10, c["knots"], c["cps"], c["weights"], c["degree"])
        d_r = _deriv1(km, u0 + EPS * 10, c["knots"], c["cps"], c["weights"], c["degree"])
        angle = float(np.linalg.norm(_unit(d_l) - _unit(d_r)))
        assert angle < TOL_G1, (
            f"G1 (wide window) failure at u={u0}: angle diff = {angle:.2e} rad"
        )
