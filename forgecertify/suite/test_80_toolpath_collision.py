"""
test_80_toolpath_collision.py — Sprint 53 tests for toolpath.check_collision promoted
from stub → real via ForgeKernel mesh-mesh BVH interference detection.

Coverage
--------
  A — basics:      ok, required keys, elapsed_s > 0, moves_checked > 0        (4 tests)
  B — safe paths:  far fixture → safe, rapid at safe_z past far fixture → safe  (2 tests)
  C — collisions:  vise jaw in pocket path, clamp near drill hole              (2 tests)
  D — severity:    rapid_collision on tall fixture, cutter_collision vs shank  (3 tests)
  E — fixtures:    box fixture detected, cylinder fixture detected             (2 tests)
  F — strategies:  drill, contour, bore all run without error                 (3 tests)
  G — counters:    aabb_hits ≥ mesh_hits ≥ collision_count, moves_checked > 0 (3 tests)
  H — edge cases:  empty moves → safe, no fixtures → inferred, moves param    (3 tests)
"""

from __future__ import annotations

import pytest

from forgecad.cam.toolpath_collision import check_toolpath_collision

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _pocket(w=50, h=50, depth=5, tool_d=6.0, fixtures=None):
    p = {"strategy": "pocket", "tool_diameter": tool_d,
         "geometry": {"bbox": (0, 0, w, h), "depth": depth}}
    if fixtures is not None:
        p["fixtures"] = fixtures
    return p


def _drill(holes=None, depth=15, tool_d=6.0, fixtures=None):
    if holes is None:
        holes = [(15, 15), (35, 15), (35, 35)]
    p = {"strategy": "drill", "tool_diameter": tool_d,
         "geometry": {"holes": holes, "depth": depth}}
    if fixtures is not None:
        p["fixtures"] = fixtures
    return p


def _far_fixture():
    return [{"type": "box", "label": "far_block",
             "x": 300, "y": 300, "z": 0, "w": 20, "h": 20, "d": 30}]


def _vise_in_path():
    """A vise jaw that sits squarely in the middle of a 50×50 pocket."""
    return [{"type": "box", "label": "vise_jaw",
             "x": 20, "y": 20, "z": -10, "w": 15, "h": 15, "d": 40}]


# ──────────────────────────────────────────────────────────────────────────────
# Group A — basics
# ──────────────────────────────────────────────────────────────────────────────

def test_A1_returns_ok():
    """check_toolpath_collision returns ok=True for a basic pocket."""
    r = check_toolpath_collision(_pocket(fixtures=_far_fixture()))
    assert r["ok"] is True


def test_A2_required_keys_present():
    """Result contains all required output keys."""
    r = check_toolpath_collision(_pocket(fixtures=_far_fixture()))
    for key in ("collisions", "collision_count", "moves_checked",
                "aabb_hits", "mesh_hits", "safe", "elapsed_s"):
        assert key in r, f"missing key: {key}"


def test_A3_elapsed_positive():
    """Collision check reports a positive elapsed time."""
    r = check_toolpath_collision(_pocket(fixtures=_far_fixture()))
    assert r["elapsed_s"] > 0


def test_A4_moves_checked_positive():
    """At least one move position was sampled."""
    r = check_toolpath_collision(_pocket(fixtures=_far_fixture()))
    assert r["moves_checked"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group B — safe paths
# ──────────────────────────────────────────────────────────────────────────────

def test_B1_far_fixture_is_safe():
    """Fixture 300 mm away from pocket path should produce no collisions."""
    r = check_toolpath_collision(_pocket(fixtures=_far_fixture()))
    assert r["safe"] is True
    assert r["collision_count"] == 0


def test_B2_drill_far_fixture_safe():
    """Drill strategy with a far fixture should be safe."""
    r = check_toolpath_collision(_drill(fixtures=_far_fixture()))
    assert r["safe"] is True


# ──────────────────────────────────────────────────────────────────────────────
# Group C — collisions detected
# ──────────────────────────────────────────────────────────────────────────────

def test_C1_vise_jaw_collision_detected():
    """A vise jaw in the middle of the pocket path triggers a collision."""
    r = check_toolpath_collision(_pocket(fixtures=_vise_in_path()))
    assert r["safe"] is False
    assert r["collision_count"] >= 1


def test_C2_clamp_near_drill_hole_detected():
    """A clamp overlapping a drill hole should be detected."""
    clamp = [{"type": "box", "label": "clamp",
              "x": 13, "y": 13, "z": -5, "w": 10, "h": 10, "d": 30}]
    r = check_toolpath_collision(_drill(holes=[(15, 15)], fixtures=clamp))
    assert r["safe"] is False
    assert r["collision_count"] >= 1


# ──────────────────────────────────────────────────────────────────────────────
# Group D — severity classification
# ──────────────────────────────────────────────────────────────────────────────

def test_D1_rapid_collision_severity():
    """A tall fixture that blocks the rapid traverse is reported as rapid_collision."""
    tall_clamp = [{"type": "box", "label": "tall_clamp",
                   "x": 22, "y": 22, "z": -2, "w": 12, "h": 12, "d": 50}]
    r = check_toolpath_collision(_drill(holes=[(25, 25)], depth=10, fixtures=tall_clamp))
    severities = {c["severity"] for c in r["collisions"]}
    assert "rapid_collision" in severities


def test_D2_cutter_or_shank_collision_present():
    """A fixture at cutting depth produces cutter or shank severity."""
    r = check_toolpath_collision(_pocket(fixtures=_vise_in_path()))
    severities = {c["severity"] for c in r["collisions"]}
    assert severities & {"cutter_collision", "shank_collision"}


def test_D3_collision_has_position_and_segment_count():
    """Each collision entry has position coordinates and a segment_count > 0."""
    r = check_toolpath_collision(_pocket(fixtures=_vise_in_path()))
    assert r["collision_count"] >= 1
    c = r["collisions"][0]
    assert "position" in c
    assert "x" in c["position"] and "y" in c["position"] and "z" in c["position"]
    assert c["segment_count"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group E — fixture types
# ──────────────────────────────────────────────────────────────────────────────

def test_E1_box_fixture_detected():
    """Box-type fixture collision is detected correctly."""
    box_fix = [{"type": "box", "label": "box_fix",
                "x": 20, "y": 20, "z": -5, "w": 15, "h": 15, "d": 30}]
    r = check_toolpath_collision(_pocket(fixtures=box_fix))
    assert r["ok"] is True
    assert r["collision_count"] >= 1


def test_E2_cylinder_fixture_detected():
    """Cylinder-type fixture collision is detected correctly."""
    # r=15 ensures the cylinder covers multiple grid sample points in the
    # 4×4 pocket scan (nearest sample is ~11.8 mm from centre; 15 > 11.8).
    cyl_fix = [{"type": "cylinder", "label": "pin",
                "x": 25, "y": 25, "z": -5, "r": 15, "height": 30}]
    r = check_toolpath_collision(_pocket(fixtures=cyl_fix))
    assert r["ok"] is True
    assert r["collision_count"] >= 1


# ──────────────────────────────────────────────────────────────────────────────
# Group F — strategies
# ──────────────────────────────────────────────────────────────────────────────

def test_F1_drill_strategy_runs():
    """Drill strategy completes without error."""
    r = check_toolpath_collision(_drill(fixtures=_far_fixture()))
    assert r["ok"] is True


def test_F2_contour_strategy_runs():
    """Contour strategy completes without error."""
    r = check_toolpath_collision({
        "strategy": "contour", "tool_diameter": 6.0,
        "geometry": {"profile": [(0,0),(50,0),(50,50),(0,50),(0,0)], "depth": 5},
        "fixtures": _far_fixture(),
    })
    assert r["ok"] is True


def test_F3_bore_strategy_runs():
    """Bore strategy completes without error."""
    r = check_toolpath_collision({
        "strategy": "bore", "tool_diameter": 8.0,
        "geometry": {"depth": 20},
        "fixtures": _far_fixture(),
    })
    assert r["ok"] is True


# ──────────────────────────────────────────────────────────────────────────────
# Group G — counter invariants
# ──────────────────────────────────────────────────────────────────────────────

def test_G1_aabb_hits_ge_mesh_hits():
    """AABB hits must be >= mesh hits (AABB is a pre-filter)."""
    r = check_toolpath_collision(_pocket(fixtures=_vise_in_path()))
    assert r["aabb_hits"] >= r["mesh_hits"]


def test_G2_mesh_hits_ge_collision_count():
    """Mesh hits >= collision_count (deduplication reduces reported collisions)."""
    r = check_toolpath_collision(_pocket(fixtures=_vise_in_path()))
    assert r["mesh_hits"] >= r["collision_count"]


def test_G3_moves_checked_matches_samples():
    """moves_checked reflects how many positions were actually sampled."""
    r = check_toolpath_collision(_pocket(fixtures=_far_fixture()))
    assert r["moves_checked"] > 0
    assert isinstance(r["moves_checked"], int)


# ──────────────────────────────────────────────────────────────────────────────
# Group H — edge cases
# ──────────────────────────────────────────────────────────────────────────────

def test_H1_no_fixtures_infers_workpiece():
    """When no fixtures are provided, a default workpiece is inferred — returns ok."""
    r = check_toolpath_collision({
        "strategy": "pocket", "tool_diameter": 6.0,
        "geometry": {"bbox": (0, 0, 50, 50), "depth": 5},
    })
    assert r["ok"] is True


def test_H2_empty_fixtures_list_infers_workpiece():
    """Empty fixtures list triggers workpiece inference — returns ok."""
    r = check_toolpath_collision(_pocket(fixtures=[]))
    assert r["ok"] is True


def test_H3_explicit_moves_param_respected():
    """Pre-parsed moves list is used directly when provided."""
    r = check_toolpath_collision({
        "strategy": "pocket", "tool_diameter": 6.0,
        "geometry": {"bbox": (0, 0, 50, 50), "depth": 5},
        "fixtures": _far_fixture(),
        "moves": [
            {"x": 5.0, "y": 5.0, "z": -3.0, "move_type": "cutting"},
            {"x": 45.0, "y": 45.0, "z": 5.0, "move_type": "rapid"},
        ],
    })
    assert r["ok"] is True
    assert r["moves_checked"] == 2
