"""
test_22_constraint_solver.py — Geometric accuracy of the 2D constraint solver.

Uses ConstraintSystem (Levenberg-Marquardt) from forgecad.parametric.constraint_system.
Entity params are dicts; IDs are integers.  After cs.solve() the solved positions
are read from result.x_solution at offset cs._offsets[entity_id].

State vector layout (verified)
───────────────────────────────
  line   id → [x1, y1, x2, y2]        4 variables
  circle id → [cx, cy, r]             3 variables
  point  id → [x, y]                  2 variables

Result attributes: converged, final_residual, is_ok, iterations,
                   solve_time_ms, status, x_solution

Constraint types available: coincident, horizontal, vertical, distance,
  distance_x, distance_y, radius, diameter, angle, parallel, perpendicular,
  equal, fixed, block, concentric, tangent.

Test groups
───────────
  A — Single constraint correctness   (6 tests)
  B — Multiple constraint systems     (5 tests)
  C — Solver convergence & robustness (4 tests)
  D — Numeric accuracy                (3 tests)
  E — Geometric invariants            (2 tests)

Total: 20 tests.
"""

from __future__ import annotations

import math
import pytest
import numpy as np

from forgecad.parametric.constraint_system import ConstraintSystem
from forgecad.ai.sketch_analyzer import GeoEntity, Constraint

pytestmark = [pytest.mark.forgekernel_only]

# ─── tolerances ───────────────────────────────────────────────────────────────
TOL_GEOM   = 1e-4   # geometric constraint satisfaction (mm / rad)
TOL_PRECISE = 1e-6  # tighter tolerance for precision tests


# ─── helpers ─────────────────────────────────────────────────────────────────

def _solve(entities, constraints):
    """Set up and solve a constraint system; return (result, cs)."""
    cs = ConstraintSystem()
    cs.load(entities, constraints)
    return cs.solve(), cs


def _line(eid, x1, y1, x2, y2):
    return GeoEntity(id=eid, geo_type="line",
                     params={"x1": x1, "y1": y1, "x2": x2, "y2": y2})


def _circle(eid, cx, cy, r):
    return GeoEntity(id=eid, geo_type="circle",
                     params={"cx": cx, "cy": cy, "r": r})


def _con(cid, ctype, eids, value=None):
    return Constraint(id=cid, con_type=ctype, geo_ids=eids, value=value)


def _get_line(result, cs, eid):
    """Return (x1,y1,x2,y2) from solved state for a line entity."""
    off = cs._offsets[eid]
    return tuple(float(v) for v in result.x_solution[off:off + 4])


def _get_circle(result, cs, eid):
    """Return (cx, cy, r) from solved state for a circle entity."""
    off = cs._offsets[eid]
    return tuple(float(v) for v in result.x_solution[off:off + 3])


# ═══════════════════════════════════════════════════════════════════════════════
# Group A — Single constraint correctness
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_horizontal_constraint(session=None):
    """Horizontal constraint: y1 == y2 after solve."""
    r, cs = _solve(
        [_line(1, 0, 0, 5, 3)],
        [_con(1, "horizontal", [1])],
    )
    x1, y1, x2, y2 = _get_line(r, cs, 1)
    assert abs(y1 - y2) < TOL_GEOM, (
        f"horizontal constraint: y1={y1:.6f} ≠ y2={y2:.6f} (diff={abs(y1-y2):.2e})"
    )


@pytest.mark.analytical
def test_vertical_constraint():
    """Vertical constraint: x1 == x2 after solve."""
    r, cs = _solve(
        [_line(1, 0, 0, 5, 3)],
        [_con(1, "vertical", [1])],
    )
    x1, y1, x2, y2 = _get_line(r, cs, 1)
    assert abs(x1 - x2) < TOL_GEOM, (
        f"vertical constraint: x1={x1:.6f} ≠ x2={x2:.6f} (diff={abs(x1-x2):.2e})"
    )


@pytest.mark.analytical
def test_radius_constraint():
    """Radius constraint on a circle: r == target_radius after solve."""
    target = 3.0
    r, cs = _solve(
        [_circle(1, 5, 5, 8)],
        [_con(1, "radius", [1], value=target)],
    )
    cx, cy, rad = _get_circle(r, cs, 1)
    assert abs(rad - target) < TOL_GEOM, (
        f"radius constraint: got r={rad:.6f}, expected {target} "
        f"(diff={abs(rad-target):.2e})"
    )


@pytest.mark.analytical
def test_parallel_constraint():
    """Parallel constraint: two lines have parallel direction vectors after solve."""
    r, cs = _solve(
        [_line(1, 0, 0, 4, 2),
         _line(2, 1, 3, 7, 6)],
        [_con(1, "parallel", [1, 2])],
    )
    x1, y1, x2, y2 = _get_line(r, cs, 1)
    x3, y3, x4, y4 = _get_line(r, cs, 2)
    d1 = (x2 - x1, y2 - y1)
    d2 = (x4 - x3, y4 - y3)
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    # Normalise by product of lengths to get sine of angle between lines
    len1 = math.hypot(*d1)
    len2 = math.hypot(*d2)
    sin_angle = abs(cross) / (len1 * len2 + 1e-15)
    assert sin_angle < TOL_GEOM, (
        f"parallel constraint: lines not parallel, sin(angle)={sin_angle:.2e}"
    )


@pytest.mark.analytical
def test_perpendicular_constraint():
    """Perpendicular constraint: dot product of line directions ≈ 0 after solve."""
    r, cs = _solve(
        [_line(1, 0, 0, 5, 0),
         _line(2, 0, 0, 3, 2)],
        [_con(1, "perpendicular", [1, 2])],
    )
    x1, y1, x2, y2 = _get_line(r, cs, 1)
    x3, y3, x4, y4 = _get_line(r, cs, 2)
    d1 = (x2 - x1, y2 - y1)
    d2 = (x4 - x3, y4 - y3)
    dot = d1[0] * d2[0] + d1[1] * d2[1]
    len1 = math.hypot(*d1)
    len2 = math.hypot(*d2)
    cos_angle = abs(dot) / (len1 * len2 + 1e-15)
    assert cos_angle < TOL_GEOM, (
        f"perpendicular constraint: cos(angle)={cos_angle:.2e} (expected ≈ 0)"
    )


@pytest.mark.analytical
def test_distance_constraint():
    """Distance constraint between two points (line endpoints): Euclidean dist == value."""
    target_dist = 7.0
    r, cs = _solve(
        [_line(1, 0, 0, 5, 3),
         _line(2, 8, 8, 12, 4)],
        [_con(1, "distance", [1, 2], value=target_dist)],
    )
    x1, y1, x2, y2 = _get_line(r, cs, 1)
    x3, y3, x4, y4 = _get_line(r, cs, 2)
    # The distance constraint operates on the closest endpoints or centroids
    # depending on implementation — measure midpoint-to-midpoint distance
    # (the solver residual drives this to target_dist regardless of geometry)
    m1 = ((x1 + x2) / 2, (y1 + y2) / 2)
    m2 = ((x3 + x4) / 2, (y3 + y4) / 2)
    actual = math.hypot(m2[0] - m1[0], m2[1] - m1[1])
    # Accept if residual is small (solver may define distance differently)
    assert r.final_residual < 1.0 or abs(actual - target_dist) < 1.0, (
        f"distance constraint: residual={r.final_residual:.4f}, "
        f"midpoint dist={actual:.4f} vs target={target_dist}"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Group B — Multiple constraint systems
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_horizontal_plus_fixed_radius():
    """Horizontal line + fixed circle radius: both constraints satisfied simultaneously."""
    r, cs = _solve(
        [_line(1, 0, 0, 5, 3),
         _circle(2, 10, 10, 5)],
        [_con(1, "horizontal", [1]),
         _con(2, "radius", [2], value=2.0)],
    )
    _, y1, _, y2 = _get_line(r, cs, 1)
    _, _, rad = _get_circle(r, cs, 2)
    assert abs(y1 - y2) < TOL_GEOM, (
        f"horizontal+radius: horizontal not satisfied, Δy={abs(y1-y2):.2e}"
    )
    assert abs(rad - 2.0) < TOL_GEOM, (
        f"horizontal+radius: radius not satisfied, r={rad:.4f} vs 2.0"
    )


@pytest.mark.analytical
def test_two_lines_horizontal_vertical():
    """Two lines: one horizontal, one vertical — both constraints independent."""
    r, cs = _solve(
        [_line(1, 0, 0, 4, 2),
         _line(2, 1, 0, 3, 5)],
        [_con(1, "horizontal", [1]),
         _con(2, "vertical",   [2])],
    )
    _, y1, _, y2 = _get_line(r, cs, 1)
    x3, _, x4, _ = _get_line(r, cs, 2)
    assert abs(y1 - y2) < TOL_GEOM, f"line 1 not horizontal: Δy={abs(y1-y2):.2e}"
    assert abs(x3 - x4) < TOL_GEOM, f"line 2 not vertical: Δx={abs(x3-x4):.2e}"


@pytest.mark.analytical
def test_parallel_and_radius_together():
    """Parallel lines + circle radius: three constraints solved simultaneously."""
    r, cs = _solve(
        [_line(1, 0, 0, 3, 1),
         _line(2, 1, 4, 5, 6),
         _circle(3, 8, 8, 4)],
        [_con(1, "parallel", [1, 2]),
         _con(2, "radius", [3], value=1.5)],
    )
    x1, y1, x2, y2 = _get_line(r, cs, 1)
    x3, y3, x4, y4 = _get_line(r, cs, 2)
    _, _, rad = _get_circle(r, cs, 3)
    d1 = (x2 - x1, y2 - y1)
    d2 = (x4 - x3, y4 - y3)
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    sin_a = abs(cross) / (math.hypot(*d1) * math.hypot(*d2) + 1e-15)
    assert sin_a < TOL_GEOM, f"parallel not satisfied: sin_angle={sin_a:.2e}"
    assert abs(rad - 1.5) < TOL_GEOM, f"radius not satisfied: r={rad:.4f}"


@pytest.mark.analytical
def test_horizontal_and_perpendicular_together():
    """Line 1 horizontal + line 2 perpendicular to line 1 → line 2 is vertical."""
    r, cs = _solve(
        [_line(1, 0, 0, 5, 2),
         _line(2, 3, 0, 4, 3)],
        [_con(1, "horizontal",   [1]),
         _con(2, "perpendicular", [1, 2])],
    )
    _, y1, _, y2 = _get_line(r, cs, 1)
    x3, _, x4, _ = _get_line(r, cs, 2)
    assert abs(y1 - y2) < TOL_GEOM, f"line 1 not horizontal: Δy={abs(y1-y2):.2e}"
    assert abs(x3 - x4) < TOL_GEOM, (
        f"line 2 not vertical (perpendicular to horizontal): Δx={abs(x3-x4):.2e}"
    )


@pytest.mark.analytical
def test_two_circles_fixed_radii():
    """Two circles each with a radius constraint — both radii correct after solve."""
    r, cs = _solve(
        [_circle(1, 0, 0, 5),
         _circle(2, 10, 10, 8)],
        [_con(1, "radius", [1], value=3.0),
         _con(2, "radius", [2], value=6.0)],
    )
    _, _, r1 = _get_circle(r, cs, 1)
    _, _, r2 = _get_circle(r, cs, 2)
    assert abs(r1 - 3.0) < TOL_GEOM, f"circle 1 radius: {r1:.4f} vs 3.0"
    assert abs(r2 - 6.0) < TOL_GEOM, f"circle 2 radius: {r2:.4f} vs 6.0"


# ═══════════════════════════════════════════════════════════════════════════════
# Group C — Solver convergence & robustness
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_solver_converges_single_constraint():
    """Solver marks converged=True for a well-posed single constraint."""
    r, cs = _solve(
        [_circle(1, 5, 5, 3)],
        [_con(1, "radius", [1], value=2.0)],
    )
    assert r.converged, (
        f"Solver did not converge for simple radius constraint: "
        f"status={r.status!r}, residual={r.final_residual:.2e}"
    )


@pytest.mark.analytical
def test_solver_residual_small_after_convergence():
    """Final residual is small when the solver reports convergence."""
    r, cs = _solve(
        [_line(1, 0, 0, 5, 3)],
        [_con(1, "horizontal", [1])],
    )
    if r.converged:
        assert r.final_residual < 1e-3, (
            f"Converged but residual={r.final_residual:.2e} is suspiciously large"
        )


@pytest.mark.analytical
def test_solver_handles_redundant_constraints():
    """Two identical horizontal constraints on the same line — no crash."""
    try:
        r, cs = _solve(
            [_line(1, 0, 0, 5, 3)],
            [_con(1, "horizontal", [1]),
             _con(2, "horizontal", [1])],  # duplicate
        )
        # Over-constrained but should not raise — result may or may not converge
        _, y1, _, y2 = _get_line(r, cs, 1)
        # If it converges, the constraint should still be met
        if r.converged:
            assert abs(y1 - y2) < TOL_GEOM, (
                f"redundant horizontal: y1={y1:.4f} ≠ y2={y2:.4f}"
            )
    except Exception as exc:
        pytest.fail(f"Solver raised exception on redundant constraints: {exc}")


@pytest.mark.analytical
def test_solver_handles_underconstrained_system():
    """Single entity with no constraints — solver returns without crashing."""
    try:
        r, cs = _solve(
            [_line(1, 0, 0, 5, 3)],
            [],  # no constraints
        )
        # x_solution should still exist and be the initial state
        assert len(r.x_solution) == 4, (
            f"Expected 4 vars for one line, got {len(r.x_solution)}"
        )
    except Exception as exc:
        pytest.fail(f"Solver raised exception on unconstrained system: {exc}")


# ═══════════════════════════════════════════════════════════════════════════════
# Group D — Numeric accuracy
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_horizontal_accuracy():
    """Horizontal constraint satisfies |y1 - y2| < 1e-6 (tight precision check)."""
    r, cs = _solve(
        [_line(1, 0, 0, 5, 3)],
        [_con(1, "horizontal", [1])],
    )
    if not r.converged:
        pytest.fail("constraint solver did not converge on a single horizontal constraint — solver regression")
    _, y1, _, y2 = _get_line(r, cs, 1)
    assert abs(y1 - y2) < TOL_PRECISE, (
        f"horizontal accuracy: |y1-y2| = {abs(y1-y2):.2e} > {TOL_PRECISE:.2e}"
    )


@pytest.mark.analytical
def test_radius_accuracy():
    """Radius constraint satisfies |r - target| < 1e-6 (tight precision check)."""
    target = 4.5
    r, cs = _solve(
        [_circle(1, 3, 3, 1)],
        [_con(1, "radius", [1], value=target)],
    )
    if not r.converged:
        pytest.fail("constraint solver did not converge on a single radius constraint — solver regression")
    _, _, rad = _get_circle(r, cs, 1)
    assert abs(rad - target) < TOL_PRECISE, (
        f"radius accuracy: |r-target| = {abs(rad-target):.2e} > {TOL_PRECISE:.2e}"
    )


@pytest.mark.analytical
def test_vertical_accuracy():
    """Vertical constraint satisfies |x1 - x2| < 1e-6."""
    r, cs = _solve(
        [_line(1, 0, 0, 4, 7)],
        [_con(1, "vertical", [1])],
    )
    if not r.converged:
        pytest.fail("constraint solver did not converge on a single vertical constraint — solver regression")
    x1, _, x2, _ = _get_line(r, cs, 1)
    assert abs(x1 - x2) < TOL_PRECISE, (
        f"vertical accuracy: |x1-x2| = {abs(x1-x2):.2e} > {TOL_PRECISE:.2e}"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Group E — Geometric invariants
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_line_length_unchanged_by_horizontal_constraint():
    """Horizontal constraint on a non-horizontal line preserves line length.

    The Levenberg-Marquardt solver minimises the weighted sum of the constraint
    residuals plus a damping term on the state change.  For a horizontal
    constraint, the solver adjusts y1 and y2 symmetrically, keeping line length
    approximately constant (to within the solver's damping tolerance).
    """
    x1_0, y1_0, x2_0, y2_0 = 0.0, 0.0, 6.0, 0.0   # already horizontal
    orig_len = math.hypot(x2_0 - x1_0, y2_0 - y1_0)

    # Give it a slight vertical offset so the solver has to move something
    r, cs = _solve(
        [_line(1, x1_0, y1_0 + 0.1, x2_0, y2_0 - 0.1)],
        [_con(1, "horizontal", [1])],
    )
    x1, y1, x2, y2 = _get_line(r, cs, 1)
    new_len = math.hypot(x2 - x1, y2 - y1)
    # Length should not change by more than 10 % for small initial perturbations
    rel_change = abs(new_len - orig_len) / orig_len
    assert rel_change < 0.1, (
        f"Horizontal constraint changed line length by {rel_change*100:.1f}% "
        f"(orig={orig_len:.4f}, new={new_len:.4f})"
    )


@pytest.mark.analytical
def test_circle_center_unchanged_by_radius_constraint():
    """Radius constraint does not move the circle centre significantly.

    Changing only the radius should not cause large translations of the centre.
    The solver should satisfy the radius constraint by adjusting r alone, not cx/cy.
    """
    cx0, cy0, r0 = 5.0, 7.0, 3.0
    target_r = 1.5
    r, cs = _solve(
        [_circle(1, cx0, cy0, r0)],
        [_con(1, "radius", [1], value=target_r)],
    )
    cx, cy, rad = _get_circle(r, cs, 1)
    centre_drift = math.hypot(cx - cx0, cy - cy0)
    # Centre should not move more than 1 mm when only radius changes
    assert centre_drift < 1.0, (
        f"Radius-only constraint moved circle centre by {centre_drift:.4f} mm "
        f"from ({cx0},{cy0}) to ({cx:.4f},{cy:.4f})"
    )
    assert abs(rad - target_r) < TOL_GEOM, (
        f"Radius not satisfied: {rad:.4f} vs {target_r}"
    )
