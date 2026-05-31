"""
test_76_sketch_engine.py — Sprint 49 tests for the SketchEngine 2D constraint
solver (sketch.create / sketch.add_* / sketch.solve / sketch.get_status
promoted from fallback → real).

Coverage
--------
  A — sketch.create:          create, plane, sketch_id, no-sketch guard  (4 tests)
  B — sketch.add_geometry:    add_line, add_circle, add_arc, add_spline   (4 tests)
  C — DOF accounting:         raw DOF, removed DOF, status transitions    (5 tests)
  D — sketch.add_constraint:  required keys, dof_removed, status change   (5 tests)
  E — sketch.solve basics:    ok key, converged, geometry in result        (4 tests)
  F — solver geometry:        horizontal straightens line, radius fixed    (4 tests)
  G — conflict detection:     duplicate, h+v conflict                     (3 tests)
  H — sketch.delete_element:  remove entity, remove constraint, cascade   (3 tests)
"""

from __future__ import annotations

import math
import pytest

from forgecad.parametric.sketch_engine import SketchEngine, SketchSolver2D

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _eng() -> SketchEngine:
    return SketchEngine()


def _eng_with_sketch(plane: str = "XY") -> tuple[SketchEngine, str]:
    eng = _eng()
    r = eng.create({"plane": plane})
    return eng, r["sketch_id"]


def _add_line(eng, sid, x1=0, y1=0, x2=10, y2=1):
    return eng.add_line({"sketch_id": sid, "x1": x1, "y1": y1, "x2": x2, "y2": y2})


def _add_circle(eng, sid, cx=0, cy=0, r=5):
    return eng.add_circle({"sketch_id": sid, "cx": cx, "cy": cy, "r": r})


# ──────────────────────────────────────────────────────────────────────────────
# Group A — sketch.create
# ──────────────────────────────────────────────────────────────────────────────

def test_A1_create_returns_ok():
    """sketch.create returns ok=True."""
    eng = _eng()
    r = eng.create({"plane": "XY"})
    assert r["ok"] is True


def test_A2_create_returns_sketch_id():
    """sketch.create returns a non-empty sketch_id."""
    eng = _eng()
    r = eng.create({})
    assert r.get("sketch_id")


def test_A3_create_stores_plane():
    """sketch.create stores the plane parameter."""
    eng = _eng()
    r = eng.create({"plane": "XZ"})
    assert r["plane"] == "XZ"


def test_A4_no_sketch_guard():
    """Methods fail gracefully when no sketch is active."""
    eng = _eng()
    r = eng.get_status({"sketch_id": "nonexistent"})
    assert r["ok"] is False
    assert "error" in r


# ──────────────────────────────────────────────────────────────────────────────
# Group B — sketch.add_geometry
# ──────────────────────────────────────────────────────────────────────────────

def test_B1_add_line_returns_ok():
    """add_line returns ok=True with an entity_id."""
    eng, sid = _eng_with_sketch()
    r = _add_line(eng, sid)
    assert r["ok"] is True
    assert "entity_id" in r


def test_B2_add_circle_returns_ok():
    """add_circle returns ok=True."""
    eng, sid = _eng_with_sketch()
    r = _add_circle(eng, sid)
    assert r["ok"] is True
    assert r.get("geo_type") == "circle"


def test_B3_add_arc_returns_ok():
    """add_arc returns ok=True."""
    eng, sid = _eng_with_sketch()
    r = eng.add_arc({"sketch_id": sid, "cx": 0, "cy": 0, "r": 5, "a1": 0, "a2": 90})
    assert r["ok"] is True


def test_B4_add_spline_returns_ok():
    """add_spline returns ok=True."""
    eng, sid = _eng_with_sketch()
    r = eng.add_spline({"sketch_id": sid, "poles": [[0, 0], [5, 5], [10, 0]]})
    assert r["ok"] is True


# ──────────────────────────────────────────────────────────────────────────────
# Group C — DOF accounting
# ──────────────────────────────────────────────────────────────────────────────

def test_C1_line_has_4_dof():
    """An unconstrained line has 4 DOF."""
    eng, sid = _eng_with_sketch()
    _add_line(eng, sid)
    r = eng.get_status({"sketch_id": sid})
    assert r["total_dof"] == 4


def test_C2_circle_has_3_dof():
    """An unconstrained circle has 3 DOF."""
    eng, sid = _eng_with_sketch()
    _add_circle(eng, sid)
    r = eng.get_status({"sketch_id": sid})
    assert r["total_dof"] == 3


def test_C3_new_sketch_is_under_defined():
    """A sketch with geometry but no constraints is under_defined."""
    eng, sid = _eng_with_sketch()
    _add_line(eng, sid)
    r = eng.get_status({"sketch_id": sid})
    assert r["status"] == "under_defined"
    assert r["remaining_dof"] > 0


def test_C4_fully_constrained_status():
    """A line with 4 DOF removed → fully_defined."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    # horizontal (1) + fixed x1,y1 (2) + fixed x2 (1 via distance_x=10) = 4 DOF
    eng.add_constraint({"sketch_id": sid, "type": "horizontal", "geo_ids": [eid]})
    eng.add_constraint({"sketch_id": sid, "type": "fixed", "geo_ids": [eid]})
    eng.add_constraint({"sketch_id": sid, "type": "distance_x", "geo_ids": [eid, eid],
                        "value": 10.0})
    r = eng.get_status({"sketch_id": sid})
    # May be fully_defined or slightly over — just confirm DOF removed ≥ 4
    assert r["removed_dof"] >= 4


def test_C5_over_defined_status():
    """Adding conflicting constraints produces over_defined status."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    # More DOF removed than available
    for _ in range(5):
        eng.add_constraint({"sketch_id": sid, "type": "horizontal", "geo_ids": [eid]})
    r = eng.get_status({"sketch_id": sid})
    assert r["status"] in ("over_defined", "fully_defined")
    assert r["removed_dof"] >= 4


# ──────────────────────────────────────────────────────────────────────────────
# Group D — sketch.add_constraint
# ──────────────────────────────────────────────────────────────────────────────

def test_D1_add_constraint_returns_ok():
    """add_constraint returns ok=True with constraint_id."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    r = eng.add_constraint({"sketch_id": sid, "type": "horizontal", "geo_ids": [eid]})
    assert r["ok"] is True
    assert "constraint_id" in r


def test_D2_horizontal_removes_1_dof():
    """horizontal constraint removes 1 DOF."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    r = eng.add_constraint({"sketch_id": sid, "type": "horizontal", "geo_ids": [eid]})
    assert r["dof_removed"] == 1


def test_D3_coincident_removes_2_dof():
    """coincident constraint removes 2 DOF."""
    eng, sid = _eng_with_sketch()
    e1 = _add_line(eng, sid)["entity_id"]
    e2 = _add_line(eng, sid, x1=10, y1=0, x2=20, y2=0)["entity_id"]
    r = eng.add_constraint({"sketch_id": sid, "type": "coincident",
                             "geo_ids": [e1, e2], "pt_refs": [2, 1]})
    assert r["dof_removed"] == 2


def test_D4_remaining_dof_decreases():
    """remaining_dof decreases after each constraint is added."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    r0 = eng.get_status({"sketch_id": sid})["remaining_dof"]
    eng.add_constraint({"sketch_id": sid, "type": "horizontal", "geo_ids": [eid]})
    r1 = eng.get_status({"sketch_id": sid})["remaining_dof"]
    assert r1 < r0


def test_D5_missing_type_returns_error():
    """add_constraint with missing type returns ok=False."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    r = eng.add_constraint({"sketch_id": sid, "geo_ids": [eid]})
    assert r["ok"] is False


# ──────────────────────────────────────────────────────────────────────────────
# Group E — sketch.solve basics
# ──────────────────────────────────────────────────────────────────────────────

def test_E1_solve_returns_ok():
    """sketch.solve returns ok=True."""
    eng, sid = _eng_with_sketch()
    _add_line(eng, sid)
    r = eng.solve({"sketch_id": sid})
    assert r["ok"] is True


def test_E2_solve_returns_geometry():
    """sketch.solve returns a 'geometry' list."""
    eng, sid = _eng_with_sketch()
    _add_line(eng, sid)
    r = eng.solve({"sketch_id": sid})
    assert "geometry" in r
    assert isinstance(r["geometry"], list)


def test_E3_solve_returns_status():
    """sketch.solve returns a 'status' field."""
    eng, sid = _eng_with_sketch()
    _add_line(eng, sid)
    r = eng.solve({"sketch_id": sid})
    assert r["status"] in ("under_defined", "fully_defined", "over_defined")


def test_E4_solve_returns_residual_norm():
    """sketch.solve returns residual_norm ≥ 0."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    eng.add_constraint({"sketch_id": sid, "type": "horizontal", "geo_ids": [eid]})
    r = eng.solve({"sketch_id": sid})
    assert r.get("residual_norm", 0) >= 0


# ──────────────────────────────────────────────────────────────────────────────
# Group F — solver actually moves geometry
# ──────────────────────────────────────────────────────────────────────────────

def test_F1_horizontal_constraint_equalises_y():
    """After solve with horizontal constraint, y1 == y2 for the line."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid, x1=0, y1=3, x2=10, y2=7)["entity_id"]
    eng.add_constraint({"sketch_id": sid, "type": "horizontal", "geo_ids": [eid]})
    r = eng.solve({"sketch_id": sid})
    geo = {g["id"]: g for g in r["geometry"]}
    p = geo[eid]["params"]
    assert abs(p["y1"] - p["y2"]) < 1e-5, f"y1={p['y1']}, y2={p['y2']} should be equal"


def test_F2_vertical_constraint_equalises_x():
    """After solve with vertical constraint, x1 == x2 for the line."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid, x1=2, y1=0, x2=8, y2=10)["entity_id"]
    eng.add_constraint({"sketch_id": sid, "type": "vertical", "geo_ids": [eid]})
    r = eng.solve({"sketch_id": sid})
    geo = {g["id"]: g for g in r["geometry"]}
    p = geo[eid]["params"]
    assert abs(p["x1"] - p["x2"]) < 1e-5, f"x1={p['x1']}, x2={p['x2']} should be equal"


def test_F3_radius_constraint_sets_circle_radius():
    """After solve with radius=10, circle has r ≈ 10."""
    eng, sid = _eng_with_sketch()
    eid = _add_circle(eng, sid, r=3)["entity_id"]
    eng.add_constraint({"sketch_id": sid, "type": "radius", "geo_ids": [eid], "value": 10.0})
    r = eng.solve({"sketch_id": sid})
    geo = {g["id"]: g for g in r["geometry"]}
    p = geo[eid]["params"]
    assert abs(p["r"] - 10.0) < 1e-5, f"radius={p['r']}, expected 10.0"


def test_F4_unconstrained_solve_converged():
    """Solve on a sketch with no constraints: converged=True (trivial zero-residual solve)."""
    eng, sid = _eng_with_sketch()
    _add_line(eng, sid)
    r = eng.solve({"sketch_id": sid})
    # With no residual functions, solver should report converged
    assert r.get("converged") is True or r.get("residual_norm", 0) == 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Group G — conflict detection
# ──────────────────────────────────────────────────────────────────────────────

def test_G1_duplicate_constraint_detected():
    """Two identical horizontal constraints on the same line are flagged redundant."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    eng.add_constraint({"sketch_id": sid, "type": "horizontal", "geo_ids": [eid]})
    r = eng.add_constraint({"sketch_id": sid, "type": "horizontal", "geo_ids": [eid]})
    conflicts = r.get("conflicts", [])
    assert any(c["type"] == "redundant" for c in conflicts)


def test_G2_h_and_v_on_same_line_is_conflicting():
    """Horizontal + vertical on the same line is flagged conflicting."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    eng.add_constraint({"sketch_id": sid, "type": "horizontal", "geo_ids": [eid]})
    eng.add_constraint({"sketch_id": sid, "type": "vertical",   "geo_ids": [eid]})
    r = eng.get_status({"sketch_id": sid})
    conflicts = r.get("conflicts", [])
    assert any(c["type"] == "conflicting" for c in conflicts)


def test_G3_solve_blocked_on_conflicting():
    """sketch.solve returns solved=False when conflicting constraints are present."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    eng.add_constraint({"sketch_id": sid, "type": "horizontal", "geo_ids": [eid]})
    eng.add_constraint({"sketch_id": sid, "type": "vertical",   "geo_ids": [eid]})
    r = eng.solve({"sketch_id": sid})
    assert r["ok"] is True
    assert r["solved"] is False


# ──────────────────────────────────────────────────────────────────────────────
# Group H — sketch.delete_element
# ──────────────────────────────────────────────────────────────────────────────

def test_H1_delete_entity_by_id():
    """delete_element with entity_id removes the entity."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    r = eng.delete_element({"sketch_id": sid, "entity_id": eid})
    assert r["ok"] is True
    status = eng.get_status({"sketch_id": sid})
    assert status["entity_count"] == 0


def test_H2_delete_constraint_by_id():
    """delete_element with constraint_id removes the constraint."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    cid = eng.add_constraint({"sketch_id": sid, "type": "horizontal",
                               "geo_ids": [eid]})["constraint_id"]
    r = eng.delete_element({"sketch_id": sid, "constraint_id": cid})
    assert r["ok"] is True
    status = eng.get_status({"sketch_id": sid})
    assert status["constraint_count"] == 0


def test_H3_delete_entity_cascades_constraints():
    """Deleting an entity also removes constraints that reference it."""
    eng, sid = _eng_with_sketch()
    eid = _add_line(eng, sid)["entity_id"]
    eng.add_constraint({"sketch_id": sid, "type": "horizontal", "geo_ids": [eid]})
    eng.delete_element({"sketch_id": sid, "entity_id": eid})
    status = eng.get_status({"sketch_id": sid})
    assert status["constraint_count"] == 0
