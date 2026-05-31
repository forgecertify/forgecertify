"""
test_73_assembly_mates.py — Sprint 46 tests for AssemblyEngine.add_mate()
and AssemblyEngine.solve() (assembly.add_mate / assembly.solve_mates).

Coverage
--------
  A — add_mate basics:       required keys, mate_type echoed, dof report (5 tests)
  B — constraint_status:     underconstrained/fully_constrained/overconstrained (4 tests)
  C — solve basics:          ok=True, converged key, dof_report, parts key (4 tests)
  D — overconstrained solve: ok=True (not a hard error), warning="overconstrained",
                              suppressed_constraints list (3 tests)
  E — underconstrained solve: ok=True, warning="underconstrained" (2 tests)
  F — PenaltyConstraintSolver: build_constraint_residuals real path / legacy (3 tests)
  G — RedundantConstraintSuppressor: QR rank, find_redundant (3 tests)
  H — error handling:        invalid part IDs, unsupported mate type (3 tests)
  I — multi-mate assembly:   3-part chain, solve converged (3 tests)
"""

from __future__ import annotations

import pytest
import numpy as np

from forgecad.assembly.assembly4 import (
    AssemblyEngine,
    MateType,
    PenaltyConstraintSolver,
    RedundantConstraintSuppressor,
    Pose,
    CoincidentMate,
    DistanceMate,
    AngleMate,
    MateDefinition,
)

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _engine_with_parts(n: int = 2, ground_first: bool = True) -> tuple:
    """Return (engine, [part_id, ...]) with n parts, first optionally grounded."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    ids = []
    for i in range(n):
        grounded = ground_first and (i == 0)
        r = eng.add_part({"name": f"Part{i}", "is_grounded": grounded})
        ids.append(r["part_id"])
    return eng, ids


def _fully_constrain_two(eng: AssemblyEngine, pa: str, pb: str):
    """Add mates to fully-constrain Part B relative to grounded Part A."""
    # CoincidentMate removes 3 DOF; two mates → 6 DOF removed = fully constrained
    eng.add_mate({"mate_type": "coincident",  "part_a_id": pa, "part_b_id": pb})
    eng.add_mate({"mate_type": "perpendicular","part_a_id": pa, "part_b_id": pb})


# ──────────────────────────────────────────────────────────────────────────────
# Group A — add_mate basics
# ──────────────────────────────────────────────────────────────────────────────

def test_A1_add_mate_ok():
    """add_mate returns ok=True."""
    eng, (pa, pb) = _engine_with_parts()
    r = eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    assert r["ok"] is True


def test_A2_add_mate_required_keys():
    """add_mate result contains mate_id, mate_type, constraint_status, remaining_dof, dof_report."""
    eng, (pa, pb) = _engine_with_parts()
    r = eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    for key in ("ok", "mate_id", "mate_type", "constraint_status", "remaining_dof", "dof_report"):
        assert key in r, f"Missing key: {key}"


def test_A3_add_mate_type_echoed():
    """mate_type is echoed correctly."""
    eng, (pa, pb) = _engine_with_parts()
    r = eng.add_mate({"mate_type": "distance", "part_a_id": pa, "part_b_id": pb,
                      "params": {"distance": 10.0}})
    assert r["mate_type"] == "distance"


def test_A4_add_mate_id_is_string():
    """mate_id is a non-empty string."""
    eng, (pa, pb) = _engine_with_parts()
    r = eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    assert isinstance(r["mate_id"], str) and r["mate_id"]


def test_A5_dof_report_in_add_mate():
    """dof_report inside add_mate result has required sub-keys."""
    eng, (pa, pb) = _engine_with_parts()
    r = eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    dr = r["dof_report"]
    for key in ("total_dof_available", "total_dof_removed", "remaining_dof"):
        assert key in dr, f"Missing dof_report key: {key}"


# ──────────────────────────────────────────────────────────────────────────────
# Group B — constraint_status transitions
# ──────────────────────────────────────────────────────────────────────────────

def test_B1_first_mate_underconstrained():
    """After one coincident mate, Part B still has 3 free DOF → underconstrained."""
    eng, (pa, pb) = _engine_with_parts()
    r = eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    assert r["constraint_status"] == "underconstrained"
    assert r["remaining_dof"] > 0


def test_B2_fully_constrained_status():
    """Two coincident mates remove 6 DOF from 1 free part → fully_constrained."""
    eng, (pa, pb) = _engine_with_parts()
    # CoincidentMate removes 3 DOF; two of them remove all 6 DOF of the free part
    eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    r = eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    assert r["constraint_status"] in ("fully_constrained", "overconstrained")


def test_B3_overconstrained_status():
    """Adding many coincident mates clearly overconstrain the assembly."""
    eng, (pa, pb) = _engine_with_parts()
    for _ in range(5):
        r = eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    assert r["constraint_status"] == "overconstrained"
    assert r["remaining_dof"] < 0


def test_B4_remaining_dof_decreases():
    """remaining_dof decreases as mates are added."""
    eng, (pa, pb) = _engine_with_parts()
    r1 = eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    r2 = eng.add_mate({"mate_type": "perpendicular", "part_a_id": pa, "part_b_id": pb})
    assert r2["remaining_dof"] <= r1["remaining_dof"]


# ──────────────────────────────────────────────────────────────────────────────
# Group C — solve basics
# ──────────────────────────────────────────────────────────────────────────────

def test_C1_solve_returns_ok():
    """solve() always returns ok=True (never a hard rejection)."""
    eng, (pa, pb) = _engine_with_parts()
    eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    r = eng.solve({})
    assert r["ok"] is True


def test_C2_solve_has_converged_key():
    """solve() result has converged key."""
    eng, (pa, pb) = _engine_with_parts()
    eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    r = eng.solve({})
    assert "converged" in r


def test_C3_solve_has_dof_report():
    """solve() result includes dof_report."""
    eng, (pa, pb) = _engine_with_parts()
    r = eng.solve({})
    assert "dof_report" in r


def test_C4_solve_has_parts():
    """solve() result includes parts dict."""
    eng, (pa, pb) = _engine_with_parts()
    eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    r = eng.solve({})
    assert "parts" in r
    assert isinstance(r["parts"], (dict, list))


# ──────────────────────────────────────────────────────────────────────────────
# Group D — overconstrained solve (no hard reject)
# ──────────────────────────────────────────────────────────────────────────────

def _overconstrained_engine():
    eng, (pa, pb) = _engine_with_parts()
    for _ in range(5):
        eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    return eng


def test_D1_overconstrained_solve_ok_true():
    """Overconstrained assembly solve returns ok=True — not a hard error."""
    eng = _overconstrained_engine()
    r = eng.solve({})
    assert r["ok"] is True, f"Expected ok=True, got: {r}"


def test_D2_overconstrained_warning():
    """Overconstrained assembly solve carries warning='overconstrained'."""
    eng = _overconstrained_engine()
    r = eng.solve({})
    assert r.get("warning") == "overconstrained"


def test_D3_overconstrained_suppressed_list():
    """Overconstrained solve includes suppressed_constraints list."""
    eng = _overconstrained_engine()
    r = eng.solve({})
    assert "suppressed_constraints" in r
    assert isinstance(r["suppressed_constraints"], list)
    assert len(r["suppressed_constraints"]) > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group E — underconstrained solve
# ──────────────────────────────────────────────────────────────────────────────

def test_E1_underconstrained_solve_ok():
    """Under-constrained assembly solves without error."""
    eng, (pa, pb) = _engine_with_parts()
    eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    r = eng.solve({})
    assert r["ok"] is True


def test_E2_underconstrained_warning():
    """Under-constrained assembly solve carries warning='underconstrained'."""
    eng, (pa, pb) = _engine_with_parts()
    eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    r = eng.solve({})
    assert r.get("warning") == "underconstrained"


# ──────────────────────────────────────────────────────────────────────────────
# Group F — PenaltyConstraintSolver
# ──────────────────────────────────────────────────────────────────────────────

def test_F1_penalty_build_residuals_real_path():
    """build_constraint_residuals with real MateConstraint + parts returns arrays."""
    pcs = PenaltyConstraintSolver()

    # Build a minimal AssemblyEngine to get real parts + constraints
    eng, (pa, pb) = _engine_with_parts()
    eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})

    constraints = list(eng.constraints.values())
    q = np.zeros(7)   # minimal state vector
    r_vec, J_matrix = pcs.build_constraint_residuals(q, constraints, parts=eng.parts)
    assert isinstance(r_vec, np.ndarray)
    assert isinstance(J_matrix, np.ndarray)


def test_F2_penalty_build_residuals_legacy_path():
    """build_constraint_residuals with dict constraints (legacy path) returns arrays."""
    pcs = PenaltyConstraintSolver()
    q = np.zeros(4)
    constraints = [{"type": "distance", "value": 5.0}, {"type": "angle", "value": 0.0}]
    r_vec, J_matrix = pcs.build_constraint_residuals(q, constraints, parts=None)
    assert len(r_vec) == 2
    assert J_matrix.shape[0] == 2


def test_F3_penalty_solve_with_penalty_runs():
    """solve_with_penalty completes without exception."""
    pcs = PenaltyConstraintSolver(alpha_init=10.0, alpha_max=100.0, n_ramp=2)
    q_init = np.zeros(4)
    constraints = [{"type": "distance", "value": 0.0}]
    result = pcs.solve_with_penalty(q_init, constraints)
    assert "converged" in result
    assert "q_solution" in result
    assert len(result["q_solution"]) == 4


# ──────────────────────────────────────────────────────────────────────────────
# Group G — RedundantConstraintSuppressor
# ──────────────────────────────────────────────────────────────────────────────

def test_G1_qr_rank_full_rank():
    """qr_rank on a full-rank matrix returns rank == n."""
    rcs = RedundantConstraintSuppressor()
    J = np.eye(4)
    info = rcs.qr_rank(J)
    assert info["rank"] == 4
    assert info["null_space_dim"] == 0


def test_G2_qr_rank_rank_deficient():
    """qr_rank on a rank-deficient matrix detects the deficiency."""
    rcs = RedundantConstraintSuppressor()
    # Two identical rows → rank 1 instead of 2
    J = np.array([[1.0, 0.0, 0.0],
                  [1.0, 0.0, 0.0]])
    info = rcs.qr_rank(J)
    assert info["rank"] == 1


def test_G3_find_redundant_returns_indices():
    """find_redundant returns redundant_indices and independent_indices."""
    rcs = RedundantConstraintSuppressor()
    J = np.array([[1, 0, 0, 0, 0, 0],
                  [0, 1, 0, 0, 0, 0],
                  [1, 0, 0, 0, 0, 0],   # duplicate of row 0 — redundant
                  [0, 0, 1, 0, 0, 0]])
    info = rcs.find_redundant(J)
    assert "redundant_indices" in info
    assert "independent_indices" in info
    assert len(info["redundant_indices"]) >= 1


# ──────────────────────────────────────────────────────────────────────────────
# Group H — Error handling
# ──────────────────────────────────────────────────────────────────────────────

def test_H1_add_mate_invalid_part():
    """add_mate with a nonexistent part ID returns ok=False."""
    eng, (pa, _) = _engine_with_parts()
    r = eng.add_mate({"mate_type": "coincident", "part_a_id": pa,
                      "part_b_id": "nonexistent_id"})
    assert r["ok"] is False
    assert "error" in r


def test_H2_add_mate_unsupported_type():
    """add_mate with an unknown mate_type raises or returns ok=False."""
    eng, (pa, pb) = _engine_with_parts()
    try:
        r = eng.add_mate({"mate_type": "warp_drive", "part_a_id": pa, "part_b_id": pb})
        assert r.get("ok") is False
    except (ValueError, KeyError):
        pass  # raised is also acceptable


def test_H3_solve_empty_assembly():
    """solve() on an assembly with no parts returns ok=True."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    r = eng.solve({})
    assert r["ok"] is True


# ──────────────────────────────────────────────────────────────────────────────
# Group I — Multi-part chain
# ──────────────────────────────────────────────────────────────────────────────

def test_I1_three_part_chain_solve():
    """A 3-part chain solves without error."""
    eng, (pa, pb, pc) = _engine_with_parts(n=3)
    eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    eng.add_mate({"mate_type": "coincident", "part_a_id": pb, "part_b_id": pc})
    r = eng.solve({})
    assert r["ok"] is True


def test_I2_three_part_chain_ok_true():
    """3-part chain solve completes and returns required keys."""
    eng, (pa, pb, pc) = _engine_with_parts(n=3)
    eng.add_mate({"mate_type": "distance", "part_a_id": pa, "part_b_id": pb,
                  "params": {"distance": 5.0}})
    eng.add_mate({"mate_type": "distance", "part_a_id": pb, "part_b_id": pc,
                  "params": {"distance": 5.0}})
    r = eng.solve({})
    for key in ("ok", "converged", "iterations", "dof_report", "parts"):
        assert key in r, f"Missing key: {key}"


def test_I3_remove_mate_reduces_dof_count():
    """Removing a mate increases remaining_dof."""
    eng, (pa, pb) = _engine_with_parts()
    r_add = eng.add_mate({"mate_type": "coincident", "part_a_id": pa, "part_b_id": pb})
    mate_id = r_add["mate_id"]
    dof_after_add = r_add["remaining_dof"]
    eng.remove_mate({"mate_id": mate_id})
    dof_report = eng.analyze_dof({})["dof_report"]
    assert dof_report["remaining_dof"] > dof_after_add
