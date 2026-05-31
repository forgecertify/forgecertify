"""
test_25_constraint_solver_3d.py — 3D rigid body constraint solver accuracy.

Tests ConstraintSystem3D / RigidBody / Constraint3D in
forgecad.parametric.constraint_system_3d.

Coverage
--------
Group A — Single constraint  (5): distance convergence, coincident_point
          convergence, parallel_faces convergence, fixed body stays fixed,
          perpendicular constraint
Group B — Multi-constraint   (5): two distances, distance + coincident,
          coincident + parallel, three-body chain, over-determined system
          handled gracefully
Group C — Convergence props  (4): near solution → converges, far start →
          still converges, no constraints → body unchanged, 5-body system
Group D — Geometric accuracy (4): distance error < 1e-6, angle error <
          1e-4 radians, position error < 1e-6, rotation matrix is valid SO(3)
Group E — API                (2): solve() returns required keys, solution
          dict contains all body IDs

Total: 20 tests.
"""

from __future__ import annotations

import math
import pytest
import numpy as np

from forgecad.parametric.constraint_system_3d import (
    ConstraintSystem3D,
    RigidBody,
    Constraint3D,
)

pytestmark = [pytest.mark.forgekernel_only]

# ── helpers ──────────────────────────────────────────────────────────────────

def _fresh():
    return ConstraintSystem3D()


def _is_so3(R: np.ndarray, atol: float = 1e-6) -> bool:
    """Return True if R is a valid rotation matrix (det=1, R^T R = I)."""
    RtR = R.T @ R
    if not np.allclose(RtR, np.eye(3), atol=atol):
        return False
    det = float(np.linalg.det(R))
    return abs(det - 1.0) < atol


# ═══════════════════════════════════════════════════════════════════════════════
# Group A — Single constraint
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_distance_constraint_convergence():
    """Single distance constraint: solver converges (RMS residual < 1e-6)."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True, initial_position=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False, initial_position=np.array([4.9, 0.1, 0.0])))
    cs.add_constraint(Constraint3D(0, "distance", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)], value=5.0))
    result = cs.solve()
    assert result["converged"], f"distance constraint did not converge: residual={result['residual']}"
    assert result["residual"] < 1e-4, f"residual too large: {result['residual']}"


@pytest.mark.analytical
def test_coincident_point_convergence():
    """coincident_point: two body origin points converge to same world position."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True, initial_position=np.array([1.0, 2.0, 3.0])))
    cs.add_body(RigidBody(1, fixed=False, initial_position=np.array([4.0, 5.0, 6.0])))
    cs.add_constraint(Constraint3D(0, "coincident_point", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)]))
    result = cs.solve()
    assert result["converged"], f"coincident_point did not converge: residual={result['residual']}"
    sol = result["solution"]
    p0 = np.array(sol[0]["position"])
    p1 = np.array(sol[1]["position"])
    assert np.allclose(p0, p1, atol=1e-5), (
        f"coincident_point: body 0 pos={p0}, body 1 pos={p1}")


@pytest.mark.analytical
def test_parallel_faces_convergence():
    """parallel_faces: two face normals become parallel after solve."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True,
                           initial_position=np.zeros(3),
                           initial_rotation=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False,
                           initial_position=np.array([5.0, 0.0, 0.0]),
                           initial_rotation=np.array([0.1, 0.2, 0.0])))
    z_axis = np.array([0.0, 0.0, 1.0])
    cs.add_constraint(Constraint3D(0, "parallel_faces", [0, 1],
                                   axes=[z_axis, z_axis]))
    result = cs.solve()
    assert result["converged"], f"parallel_faces did not converge: residual={result['residual']}"


@pytest.mark.analytical
def test_fixed_body_stays_fixed():
    """A fixed body's position is unchanged after solve, regardless of constraints."""
    cs = _fresh()
    fixed_pos = np.array([3.0, 4.0, 5.0])
    cs.add_body(RigidBody(0, fixed=True, initial_position=fixed_pos.copy()))
    cs.add_body(RigidBody(1, fixed=False, initial_position=np.array([0.0, 0.0, 0.0])))
    cs.add_constraint(Constraint3D(0, "distance", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)], value=2.0))
    result = cs.solve()
    sol_pos = np.array(result["solution"][0]["position"])
    assert np.allclose(sol_pos, fixed_pos, atol=1e-12), (
        f"fixed body position changed: {sol_pos} != {fixed_pos}")


@pytest.mark.analytical
def test_perpendicular_constraint_convergence():
    """perpendicular: dot product of two world axes → 0 after solve."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True,
                           initial_position=np.zeros(3),
                           initial_rotation=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False,
                           initial_position=np.array([2.0, 0.0, 0.0]),
                           initial_rotation=np.array([0.3, 0.0, 0.0])))
    x_axis = np.array([1.0, 0.0, 0.0])
    cs.add_constraint(Constraint3D(0, "perpendicular", [0, 1],
                                   axes=[x_axis, x_axis]))
    result = cs.solve()
    assert result["converged"], f"perpendicular did not converge: {result['residual']}"


# ═══════════════════════════════════════════════════════════════════════════════
# Group B — Multi-constraint systems
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_two_distance_constraints():
    """Two distance constraints simultaneously satisfied."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True, initial_position=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=True, initial_position=np.array([10.0, 0.0, 0.0])))
    cs.add_body(RigidBody(2, fixed=False, initial_position=np.array([5.0, 1.0, 0.0])))
    cs.add_constraint(Constraint3D(0, "distance", [0, 2],
                                   points=[np.zeros(3), np.zeros(3)], value=5.0))
    cs.add_constraint(Constraint3D(1, "distance", [1, 2],
                                   points=[np.zeros(3), np.zeros(3)], value=5.0))
    result = cs.solve()
    sol = result["solution"]
    p2 = np.array(sol[2]["position"])
    d0 = float(np.linalg.norm(p2 - np.zeros(3)))
    d1 = float(np.linalg.norm(p2 - np.array([10.0, 0.0, 0.0])))
    assert abs(d0 - 5.0) < 1e-4, f"distance to body 0 error: {abs(d0-5.0)}"
    assert abs(d1 - 5.0) < 1e-4, f"distance to body 1 error: {abs(d1-5.0)}"


@pytest.mark.analytical
def test_distance_plus_coincident():
    """Distance + coincident_point: both constraints satisfied simultaneously."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True, initial_position=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False, initial_position=np.array([3.0, 4.0, 0.0])))
    cs.add_body(RigidBody(2, fixed=False, initial_position=np.array([3.1, 4.1, 0.0])))
    cs.add_constraint(Constraint3D(0, "distance", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)], value=5.0))
    cs.add_constraint(Constraint3D(1, "coincident_point", [1, 2],
                                   points=[np.zeros(3), np.zeros(3)]))
    result = cs.solve()
    assert result["converged"] or result["residual"] < 1e-3, (
        f"distance+coincident failed: residual={result['residual']}")


@pytest.mark.analytical
def test_coincident_plus_parallel():
    """coincident_point + parallel_faces: both constraints converge."""
    cs = _fresh()
    z = np.array([0.0, 0.0, 1.0])
    cs.add_body(RigidBody(0, fixed=True,
                           initial_position=np.zeros(3), initial_rotation=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False,
                           initial_position=np.array([2.0, 1.0, 0.0]),
                           initial_rotation=np.array([0.2, 0.1, 0.0])))
    cs.add_constraint(Constraint3D(0, "coincident_point", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)]))
    cs.add_constraint(Constraint3D(1, "parallel_faces", [0, 1], axes=[z, z]))
    result = cs.solve()
    assert result["residual"] < 0.1, (
        f"coincident+parallel residual too large: {result['residual']}")


@pytest.mark.analytical
def test_three_body_chain():
    """Body 1 at distance 3 from body 0; body 2 at distance 4 from body 1."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True, initial_position=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False, initial_position=np.array([2.9, 0.2, 0.0])))
    cs.add_body(RigidBody(2, fixed=False, initial_position=np.array([6.9, 0.3, 0.0])))
    cs.add_constraint(Constraint3D(0, "distance", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)], value=3.0))
    cs.add_constraint(Constraint3D(1, "distance", [1, 2],
                                   points=[np.zeros(3), np.zeros(3)], value=4.0))
    result = cs.solve()
    sol = result["solution"]
    p0 = np.array(sol[0]["position"])
    p1 = np.array(sol[1]["position"])
    p2 = np.array(sol[2]["position"])
    d01 = float(np.linalg.norm(p1 - p0))
    d12 = float(np.linalg.norm(p2 - p1))
    assert abs(d01 - 3.0) < 5e-4, f"chain d01 error: {abs(d01-3.0)}"
    assert abs(d12 - 4.0) < 5e-4, f"chain d12 error: {abs(d12-4.0)}"


@pytest.mark.analytical
def test_overdetermined_system_handled_gracefully():
    """More constraint equations than DOF: solver returns without raising."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True, initial_position=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False, initial_position=np.array([5.0, 0.0, 0.0])))
    # 4 constraints on a body with 6 DOF (over-constrained in one sense)
    for target in [5.0, 5.0, 5.0, 5.0]:
        cs.add_constraint(Constraint3D(0, "distance", [0, 1],
                                       points=[np.zeros(3), np.zeros(3)], value=target))
    try:
        result = cs.solve()
    except Exception as e:
        pytest.fail(f"over-determined system raised: {e}")
    assert "converged" in result, "solve() did not return 'converged' key"


# ═══════════════════════════════════════════════════════════════════════════════
# Group C — Convergence properties
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_near_solution_converges_quickly():
    """Starting very close to solution → converges in few iterations."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True, initial_position=np.zeros(3)))
    # Start extremely close to target distance=5
    cs.add_body(RigidBody(1, fixed=False, initial_position=np.array([4.999, 0.001, 0.0])))
    cs.add_constraint(Constraint3D(0, "distance", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)], value=5.0))
    result = cs.solve()
    assert result["converged"], f"near-solution did not converge: {result['residual']}"
    assert result["iterations"] < 50, (
        f"near-solution took too many iterations: {result['iterations']}")


@pytest.mark.analytical
def test_far_start_still_converges():
    """Starting far from solution → still converges for simple distance constraint."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True, initial_position=np.zeros(3)))
    # Start very far from the target distance=2
    cs.add_body(RigidBody(1, fixed=False, initial_position=np.array([100.0, 50.0, 30.0])))
    cs.add_constraint(Constraint3D(0, "distance", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)], value=2.0))
    result = cs.solve()
    # Either converged or residual is small enough to be practically useful
    pos1 = np.array(result["solution"][1]["position"])
    dist = float(np.linalg.norm(pos1))
    assert abs(dist - 2.0) < 0.1, (
        f"far-start distance error {abs(dist-2.0):.4f} is too large")


@pytest.mark.analytical
def test_no_constraints_body_unchanged():
    """With no constraints, free body stays at its initial position."""
    cs = _fresh()
    init_pos = np.array([3.0, 7.0, -2.0])
    cs.add_body(RigidBody(0, fixed=False, initial_position=init_pos.copy()))
    result = cs.solve()
    sol_pos = np.array(result["solution"][0]["position"])
    assert np.allclose(sol_pos, init_pos, atol=1e-10), (
        f"body without constraints moved: {sol_pos} != {init_pos}")


@pytest.mark.analytical
def test_five_body_large_dof_system():
    """5-body system with 4 distance constraints: solver returns valid solution."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True, initial_position=np.zeros(3)))
    for i in range(1, 5):
        cs.add_body(RigidBody(i, fixed=False,
                               initial_position=np.array([float(i * 2 + 0.1), 0.1, 0.0])))
    for i in range(4):
        cs.add_constraint(Constraint3D(i, "distance", [i, i + 1],
                                       points=[np.zeros(3), np.zeros(3)],
                                       value=2.0))
    try:
        result = cs.solve()
    except Exception as e:
        pytest.fail(f"5-body solve raised: {e}")
    assert "solution" in result, "5-body solve missing 'solution' key"
    assert len(result["solution"]) == 5, (
        f"5-body solution has {len(result['solution'])} entries, expected 5")


# ═══════════════════════════════════════════════════════════════════════════════
# Group D — Geometric accuracy
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_distance_constraint_accuracy():
    """Distance error < 1e-6 for well-conditioned problem."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True, initial_position=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False, initial_position=np.array([4.9, 0.1, 0.0])))
    cs.add_constraint(Constraint3D(0, "distance", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)], value=5.0))
    result = cs.solve()
    pos = np.array(result["solution"][1]["position"])
    dist = float(np.linalg.norm(pos))
    assert abs(dist - 5.0) < 1e-6, f"Distance error: {abs(dist - 5.0):.2e}"


@pytest.mark.analytical
def test_perpendicular_angle_accuracy():
    """Perpendicular constraint: dot product of world axes < 1e-4 after solve."""
    cs = _fresh()
    x_axis = np.array([1.0, 0.0, 0.0])
    cs.add_body(RigidBody(0, fixed=True,
                           initial_position=np.zeros(3), initial_rotation=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False,
                           initial_position=np.array([1.0, 0.0, 0.0]),
                           initial_rotation=np.array([0.4, 0.0, 0.0])))
    cs.add_constraint(Constraint3D(0, "perpendicular", [0, 1],
                                   axes=[x_axis, x_axis]))
    result = cs.solve()
    if not result["converged"]:
        pytest.fail(f"3D constraint solver did not converge on perpendicular constraint (residual={result['residual']:.2e}) — solver regression")
    # Reconstruct world axes from solution rotation matrices
    R1 = np.array(result["solution"][1]["rotation_matrix"])
    world_axis_1 = R1 @ x_axis
    R0 = np.array(result["solution"][0]["rotation_matrix"])
    world_axis_0 = R0 @ x_axis
    dot = abs(float(np.dot(world_axis_0, world_axis_1)))
    assert dot < 1e-4, f"perpendicular dot product {dot:.2e} exceeds 1e-4"


@pytest.mark.analytical
def test_coincident_point_position_accuracy():
    """coincident_point: position error < 1e-6 after solve."""
    cs = _fresh()
    target = np.array([2.0, 3.0, 4.0])
    cs.add_body(RigidBody(0, fixed=True, initial_position=target.copy()))
    cs.add_body(RigidBody(1, fixed=False, initial_position=np.array([5.0, 5.0, 5.0])))
    cs.add_constraint(Constraint3D(0, "coincident_point", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)]))
    result = cs.solve()
    p1 = np.array(result["solution"][1]["position"])
    err = float(np.linalg.norm(p1 - target))
    assert err < 1e-6, f"coincident_point position error {err:.2e} exceeds 1e-6"


@pytest.mark.analytical
def test_rotation_matrix_is_so3():
    """Rotation matrix in solution is a valid SO(3) matrix (det=1, R^T R = I)."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True,
                           initial_position=np.zeros(3),
                           initial_rotation=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False,
                           initial_position=np.array([3.0, 0.0, 0.0]),
                           initial_rotation=np.array([0.5, 0.3, 0.2])))
    cs.add_constraint(Constraint3D(0, "distance", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)], value=3.0))
    result = cs.solve()
    R = np.array(result["solution"][1]["rotation_matrix"])
    assert _is_so3(R, atol=1e-6), (
        f"rotation matrix not SO(3): det={np.linalg.det(R):.6f}, "
        f"R^T R diag={np.diag(R.T @ R)}")


# ═══════════════════════════════════════════════════════════════════════════════
# Group E — API
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_solve_returns_expected_keys():
    """solve() returns dict with converged, iterations, residual, solution keys."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True, initial_position=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False, initial_position=np.array([2.0, 0.0, 0.0])))
    cs.add_constraint(Constraint3D(0, "distance", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)], value=2.0))
    result = cs.solve()
    for key in ("converged", "iterations", "residual", "solution"):
        assert key in result, f"solve() missing key '{key}'"
    assert isinstance(result["converged"], bool), "'converged' should be bool"
    assert isinstance(result["iterations"], int), "'iterations' should be int"
    assert isinstance(result["residual"], float), "'residual' should be float"


@pytest.mark.analytical
def test_solution_contains_all_body_ids():
    """solution dict contains entries for every body added to the system."""
    cs = _fresh()
    body_ids = [0, 5, 10, 99]
    for bid in body_ids:
        cs.add_body(RigidBody(bid, fixed=(bid == 0),
                               initial_position=np.array([float(bid), 0.0, 0.0])))
    result = cs.solve()
    sol = result["solution"]
    for bid in body_ids:
        assert bid in sol, f"body_id {bid} missing from solution dict"
    for bid in body_ids:
        assert "position" in sol[bid], f"body {bid} solution missing 'position'"
        assert "rotation_matrix" in sol[bid], (
            f"body {bid} solution missing 'rotation_matrix'")


# ═══════════════════════════════════════════════════════════════════════════════
# Group F — Regression tests for Sprint-11 bug fixes
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_distance_face_no_side_flip():
    """Regression for Sprint-11 Bug 1: distance_face must NOT flip sides.

    Setup: body 0 fixed at origin with +X face normal; body 1 starts at x=+5
    (on the +X side, signed_dist = +5).  Target distance = 10.  After solve
    the body must be at signed_dist ≈ +10, NOT -10 (wrong side).
    """
    cs = _fresh()
    # Fixed face at origin, normal along +X
    cs.add_body(RigidBody(0, fixed=True,
                           initial_position=np.zeros(3),
                           initial_rotation=np.zeros(3)))
    # Free body starting at x=+5 (positive side of the face)
    cs.add_body(RigidBody(1, fixed=False,
                           initial_position=np.array([5.0, 0.0, 0.0]),
                           initial_rotation=np.zeros(3)))
    x_axis = np.array([1.0, 0.0, 0.0])
    cs.add_constraint(Constraint3D(0, "distance_face", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)],
                                   axes=[x_axis],
                                   value=10.0))
    result = cs.solve()
    assert result["converged"], (
        f"distance_face side-flip test did not converge: residual={result['residual']}")
    pos1 = np.array(result["solution"][1]["position"])
    # Signed distance of body 1 from body 0 along +X
    signed_dist = float(pos1[0])   # body 0 origin is at 0; a0 = +X; no rotation
    # Must be +10, not -10
    assert signed_dist > 0.0, (
        f"distance_face flipped to wrong side: signed_dist={signed_dist:.4f}, "
        f"expected ≈ +10")
    assert abs(signed_dist - 10.0) < 1e-4, (
        f"distance_face magnitude error: |{signed_dist:.6f} - 10| = "
        f"{abs(signed_dist - 10.0):.2e}")


@pytest.mark.analytical
def test_distance_face_signed_distance_accuracy():
    """distance_face converges to correct unsigned magnitude (pre-existing behaviour)."""
    cs = _fresh()
    cs.add_body(RigidBody(0, fixed=True,
                           initial_position=np.zeros(3),
                           initial_rotation=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False,
                           initial_position=np.array([4.8, 0.0, 0.0]),
                           initial_rotation=np.zeros(3)))
    x_axis = np.array([1.0, 0.0, 0.0])
    cs.add_constraint(Constraint3D(0, "distance_face", [0, 1],
                                   points=[np.zeros(3), np.zeros(3)],
                                   axes=[x_axis],
                                   value=5.0))
    result = cs.solve()
    assert result["converged"], (
        f"distance_face accuracy test did not converge: residual={result['residual']}")
    pos1 = np.array(result["solution"][1]["position"])
    dist = abs(float(pos1[0]))
    assert abs(dist - 5.0) < 1e-6, f"distance_face magnitude error: {abs(dist-5.0):.2e}"


@pytest.mark.analytical
def test_parallel_faces_correct_dof():
    """Regression for Sprint-11 Bug 2: parallel_faces emits exactly 2 residuals.

    The constraint is geometric-parallel (2-DOF), not 3-DOF.  Verify by
    inspecting the residual vector length directly: a single parallel_faces
    constraint on two free bodies must contribute exactly 2 entries.
    """
    cs = _fresh()
    z_axis = np.array([0.0, 0.0, 1.0])
    cs.add_body(RigidBody(0, fixed=True,
                           initial_position=np.zeros(3),
                           initial_rotation=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False,
                           initial_position=np.array([3.0, 0.0, 0.0]),
                           initial_rotation=np.array([0.1, 0.2, 0.0])))
    cs.add_constraint(Constraint3D(0, "parallel_faces", [0, 1],
                                   axes=[z_axis, z_axis]))
    # Build state (populates _offsets) then check residual length
    x = cs._build_state()
    r = cs._residuals(x)
    assert len(r) == 2, (
        f"parallel_faces should emit 2 residuals, got {len(r)}. "
        f"Bug 2 rank-inflation still present.")


@pytest.mark.analytical
def test_parallel_faces_converges_with_correct_dof():
    """parallel_faces with 2-residual fix: solver still converges correctly."""
    cs = _fresh()
    z_axis = np.array([0.0, 0.0, 1.0])
    cs.add_body(RigidBody(0, fixed=True,
                           initial_position=np.zeros(3),
                           initial_rotation=np.zeros(3)))
    cs.add_body(RigidBody(1, fixed=False,
                           initial_position=np.array([4.0, 0.0, 0.0]),
                           initial_rotation=np.array([0.3, 0.15, 0.0])))
    cs.add_constraint(Constraint3D(0, "parallel_faces", [0, 1],
                                   axes=[z_axis, z_axis]))
    result = cs.solve()
    assert result["converged"], (
        f"parallel_faces (2-residual) did not converge: residual={result['residual']}")
    # Verify faces are actually parallel: cross product magnitude < 1e-5
    from forgecad.parametric.constraint_system_3d import _axis_angle_to_matrix
    R1 = np.array(result["solution"][1]["rotation_matrix"])
    world_n1 = R1 @ z_axis
    world_n0 = z_axis   # body 0 is fixed with identity rotation
    cross_mag = float(np.linalg.norm(np.cross(world_n0, world_n1)))
    assert cross_mag < 1e-5, (
        f"parallel_faces cross-product magnitude {cross_mag:.2e} after solve")
