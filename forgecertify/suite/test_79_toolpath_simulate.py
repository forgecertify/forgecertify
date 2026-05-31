"""
test_79_toolpath_simulate.py — Sprint 52 tests for toolpath.simulate promoted
from stub → real via ForgeKernel mesh boolean material removal.

Coverage
--------
  A — basics:     ok, required keys present, elapsed_s > 0, tool_passes > 0  (4 tests)
  B — strategies: pocket, drill, face, contour, bore all return ok            (5 tests)
  C — volumes:    remaining < stock, removed > 0, removal_percent > 0        (3 tests)
  D — physics:    larger bbox removes more, deeper cut removes more, more holes removes more (3 tests)
  E — mesh:       remaining_triangles > 0 after pocket, drill produces mesh   (2 tests)
  F — stock:      explicit stock dims respected, stock_volume_mm3 matches     (2 tests)
  G — edge cases: empty holes list, unknown strategy falls back gracefully    (2 tests)
"""

from __future__ import annotations

import math
import pytest

from forgecad.cam.toolpath_sim import simulate_toolpath

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _pocket(w=50, h=50, depth=10, tool_d=6.0):
    return {"strategy": "pocket", "tool_diameter": tool_d,
            "geometry": {"bbox": (0, 0, w, h), "depth": depth}}

def _drill(holes=None, depth=15, tool_d=6.0):
    if holes is None:
        holes = [(15, 15), (35, 15), (35, 35)]
    return {"strategy": "drill", "tool_diameter": tool_d,
            "geometry": {"holes": holes, "depth": depth}}

def _face(w=60, h=60, z=1.0):
    return {"strategy": "face", "tool_diameter": 10.0,
            "geometry": {"bbox": (0, 0, w, h), "z": z}}

def _contour():
    return {"strategy": "contour", "tool_diameter": 6.0,
            "geometry": {"profile": [(0,0),(50,0),(50,50),(0,50),(0,0)], "depth": 8}}

def _bore(depth=20, tool_d=8.0):
    return {"strategy": "bore", "tool_diameter": tool_d,
            "geometry": {"depth": depth}}


# ──────────────────────────────────────────────────────────────────────────────
# Group A — basics
# ──────────────────────────────────────────────────────────────────────────────

def test_A1_returns_ok():
    """simulate_toolpath returns ok=True for a pocket."""
    assert simulate_toolpath(_pocket())["ok"] is True


def test_A2_required_keys_present():
    """Result contains all required output keys."""
    r = simulate_toolpath(_pocket())
    for key in ("stock_volume_mm3", "remaining_volume_mm3",
                "material_removed_mm3", "removal_percent",
                "remaining_triangles", "tool_passes"):
        assert key in r, f"missing key: {key}"


def test_A3_elapsed_positive():
    """Simulation reports a positive elapsed time."""
    r = simulate_toolpath(_pocket())
    assert r["elapsed_s"] > 0


def test_A4_tool_passes_positive():
    """At least one boolean pass was performed."""
    r = simulate_toolpath(_pocket())
    assert r["tool_passes"] >= 1


# ──────────────────────────────────────────────────────────────────────────────
# Group B — strategies
# ──────────────────────────────────────────────────────────────────────────────

def test_B1_pocket_ok():
    assert simulate_toolpath(_pocket())["ok"] is True

def test_B2_drill_ok():
    assert simulate_toolpath(_drill())["ok"] is True

def test_B3_face_ok():
    assert simulate_toolpath(_face())["ok"] is True

def test_B4_contour_ok():
    assert simulate_toolpath(_contour())["ok"] is True

def test_B5_bore_ok():
    assert simulate_toolpath(_bore())["ok"] is True


# ──────────────────────────────────────────────────────────────────────────────
# Group C — volumes
# ──────────────────────────────────────────────────────────────────────────────

def test_C1_remaining_less_than_stock():
    """Remaining volume must be less than original stock."""
    r = simulate_toolpath(_pocket())
    assert r["remaining_volume_mm3"] < r["stock_volume_mm3"]


def test_C2_removed_positive():
    """Material removed must be positive."""
    r = simulate_toolpath(_pocket())
    assert r["material_removed_mm3"] > 0


def test_C3_removal_percent_positive():
    """Removal percentage must be > 0."""
    r = simulate_toolpath(_pocket())
    assert r["removal_percent"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group D — physics
# ──────────────────────────────────────────────────────────────────────────────

def test_D1_larger_pocket_removes_more():
    """A wider pocket should remove more material than a narrow one."""
    r_small = simulate_toolpath(_pocket(w=20, h=20, depth=5))
    r_large = simulate_toolpath(_pocket(w=50, h=50, depth=5))
    assert r_large["material_removed_mm3"] > r_small["material_removed_mm3"]


def test_D2_deeper_pocket_removes_more():
    """A deeper pocket should remove more material than a shallow one."""
    r_shallow = simulate_toolpath(_pocket(depth=5))
    r_deep    = simulate_toolpath(_pocket(depth=15))
    assert r_deep["material_removed_mm3"] > r_shallow["material_removed_mm3"]


def test_D3_more_drill_holes_removes_more():
    """Three holes should remove more material than one hole."""
    r1 = simulate_toolpath(_drill(holes=[(20, 20)]))
    r3 = simulate_toolpath(_drill(holes=[(10,10),(30,10),(30,30)]))
    assert r3["material_removed_mm3"] > r1["material_removed_mm3"]


# ──────────────────────────────────────────────────────────────────────────────
# Group E — mesh
# ──────────────────────────────────────────────────────────────────────────────

def test_E1_pocket_produces_mesh():
    """Pocket simulation should produce a non-trivial mesh."""
    r = simulate_toolpath(_pocket())
    assert r["remaining_triangles"] > 0


def test_E2_drill_produces_more_triangles_than_pocket():
    """Drill holes create curved surfaces — more triangles than a box pocket."""
    r_drill  = simulate_toolpath(_drill())
    r_pocket = simulate_toolpath(_pocket())
    assert r_drill["remaining_triangles"] > r_pocket["remaining_triangles"]


# ──────────────────────────────────────────────────────────────────────────────
# Group F — stock override
# ──────────────────────────────────────────────────────────────────────────────

def test_F1_explicit_stock_dims_used():
    """When stock dims are provided explicitly, stock_volume_mm3 matches."""
    r = simulate_toolpath({**_pocket(), "stock": {"x": 100, "y": 100, "z": 40}})
    assert r["ok"] is True
    expected = 100 * 100 * 40
    assert abs(r["stock_volume_mm3"] - expected) < 1.0, (
        f"Expected stock vol ~{expected}, got {r['stock_volume_mm3']}")


def test_F2_larger_stock_same_cut_lower_percent():
    """The same pocket on a larger stock block should give a lower removal %."""
    r_small = simulate_toolpath({**_pocket(), "stock": {"x":  60, "y":  60, "z": 20}})
    r_large = simulate_toolpath({**_pocket(), "stock": {"x": 150, "y": 150, "z": 50}})
    assert r_large["removal_percent"] < r_small["removal_percent"]


# ──────────────────────────────────────────────────────────────────────────────
# Group G — edge cases
# ──────────────────────────────────────────────────────────────────────────────

def test_G1_empty_drill_holes_ok():
    """Drill with empty holes list returns ok without crashing."""
    r = simulate_toolpath(_drill(holes=[]))
    assert r["ok"] is True
    # Nothing removed — remaining equals stock
    assert r["material_removed_mm3"] == 0.0


def test_G2_unknown_strategy_falls_back():
    """Unknown strategy falls back to pocket approximation and returns ok."""
    r = simulate_toolpath({"strategy": "laser_cut", "tool_diameter": 0.5,
                           "geometry": {"bbox": (0,0,30,30), "depth": 3}})
    assert r["ok"] is True
    assert len(r["sim_warnings"]) > 0
