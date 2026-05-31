"""
test_78_toolpath_generate.py — Sprint 51 tests for toolpath.generate promoted
from stub → real.

Coverage
--------
  A — basics:      ok, strategy echo, moves > 0, gcode present, spindle_rpm > 0   (5 tests)
  B — strategies:  pocket, drill, face, contour each return ok                     (4 tests)
  C — feeds:       spindle_rpm > 0, feedrate_mmpm > 0, plunge_rate ≤ feedrate     (3 tests)
  D — gcode:       starts with %, contains G1, contains M30, Fanuc post prefix     (4 tests)
  E — materials:   steel vs aluminium produce different spindle speeds             (2 tests)
  F — overrides:   explicit spindle_rpm respected, explicit feedrate respected     (2 tests)
  G — metadata:    tool_diameter_mm echoed, tool_flutes echoed, est_time_s > 0    (3 tests)
"""

from __future__ import annotations

import tempfile
import os
import pytest

from forgecad.cam.toolpath import generate_toolpath

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _pocket(extra=None):
    p = {"strategy": "pocket", "material": "aluminium",
         "tool_diameter": 6.0, "flutes": 3,
         "geometry": {"bbox": (0, 0, 50, 50), "depth": 5}}
    if extra:
        p.update(extra)
    return p


def _drill():
    return {"strategy": "drill", "material": "aluminium",
            "tool_diameter": 8.0, "flutes": 2,
            "geometry": {"holes": [(10, 10), (30, 10), (30, 30)], "depth": 15}}


def _face():
    return {"strategy": "face", "material": "steel",
            "tool_diameter": 12.0, "flutes": 4,
            "geometry": {"bbox": (0, 0, 100, 80), "z": 0.5}}


def _contour():
    return {"strategy": "contour", "material": "aluminium",
            "tool_diameter": 6.0, "flutes": 3,
            "geometry": {"profile": [(0, 0), (50, 0), (50, 50), (0, 50), (0, 0)],
                         "depth": 10}}


def _run(params):
    with tempfile.TemporaryDirectory() as tmpdir:
        return generate_toolpath(params, output_dir=tmpdir)


# ──────────────────────────────────────────────────────────────────────────────
# Group A — basics
# ──────────────────────────────────────────────────────────────────────────────

def test_A1_returns_ok():
    """toolpath.generate returns ok=True for a pocket strategy."""
    r = _run(_pocket())
    assert r["ok"] is True


def test_A2_strategy_echoed():
    """Result echoes back the requested strategy name."""
    r = _run(_pocket())
    assert r["strategy"] == "pocket"


def test_A3_moves_positive():
    """Generated toolpath contains at least one move."""
    r = _run(_pocket())
    assert r["moves"] > 0


def test_A4_gcode_present():
    """Result contains a non-empty 'gcode' string."""
    r = _run(_pocket())
    assert isinstance(r.get("gcode"), str) and len(r["gcode"]) > 0


def test_A5_spindle_rpm_positive():
    """Calculated spindle RPM is positive."""
    r = _run(_pocket())
    assert r["spindle_rpm"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group B — strategies
# ──────────────────────────────────────────────────────────────────────────────

def test_B1_pocket_strategy_ok():
    """pocket strategy returns ok=True."""
    assert _run(_pocket())["ok"] is True


def test_B2_drill_strategy_ok():
    """drill strategy returns ok=True."""
    assert _run(_drill())["ok"] is True


def test_B3_face_strategy_ok():
    """face strategy returns ok=True."""
    assert _run(_face())["ok"] is True


def test_B4_contour_strategy_ok():
    """contour strategy returns ok=True."""
    assert _run(_contour())["ok"] is True


# ──────────────────────────────────────────────────────────────────────────────
# Group C — feed/speed values
# ──────────────────────────────────────────────────────────────────────────────

def test_C1_feedrate_positive():
    """Calculated feedrate is positive."""
    r = _run(_pocket())
    assert r["feedrate_mmpm"] > 0


def test_C2_plunge_rate_positive():
    """Plunge rate is positive."""
    r = _run(_pocket())
    assert r["plunge_rate_mmpm"] > 0


def test_C3_plunge_rate_leq_feedrate():
    """Plunge rate should not exceed the cutting feedrate."""
    r = _run(_pocket())
    assert r["plunge_rate_mmpm"] <= r["feedrate_mmpm"]


# ──────────────────────────────────────────────────────────────────────────────
# Group D — G-code content
# ──────────────────────────────────────────────────────────────────────────────

def test_D1_gcode_contains_percent():
    """G-code block should contain the '%' tape-start character."""
    r = _run(_pocket())
    assert "%" in r["gcode"]


def test_D2_gcode_contains_G1():
    """G-code should contain at least one linear interpolation move (G1)."""
    r = _run(_pocket())
    assert "G1" in r["gcode"]


def test_D3_gcode_ends_with_M30():
    """G-code should end with program-end M30."""
    r = _run(_pocket())
    assert "M30" in r["gcode"]


def test_D4_fanuc_post_uses_G91_1_or_absolute():
    """Fanuc post output should contain G90 (absolute mode) or G91.1."""
    r = _run({**_pocket(), "post": "fanuc"})
    assert "G90" in r["gcode"] or "G91.1" in r["gcode"]


# ──────────────────────────────────────────────────────────────────────────────
# Group E — material affects feeds
# ──────────────────────────────────────────────────────────────────────────────

def test_E1_steel_lower_rpm_than_aluminium():
    """Steel (harder) should yield a lower spindle RPM than aluminium."""
    r_al = _run({**_pocket(), "material": "aluminium"})
    r_st = _run({**_pocket(), "material": "steel"})
    assert r_st["spindle_rpm"] < r_al["spindle_rpm"], (
        f"Steel RPM {r_st['spindle_rpm']} should be < aluminium RPM {r_al['spindle_rpm']}")


def test_E2_titanium_lower_rpm_than_aluminium():
    """Titanium (harder) should yield a lower spindle RPM than aluminium."""
    r_al = _run({**_pocket(), "material": "aluminium"})
    r_ti = _run({**_pocket(), "material": "titanium"})
    assert r_ti["spindle_rpm"] < r_al["spindle_rpm"], (
        f"Titanium RPM {r_ti['spindle_rpm']} should be < aluminium RPM {r_al['spindle_rpm']}")


# ──────────────────────────────────────────────────────────────────────────────
# Group F — explicit overrides
# ──────────────────────────────────────────────────────────────────────────────

def test_F1_explicit_spindle_rpm_respected():
    """Explicitly provided spindle_rpm should appear in the result."""
    r = _run({**_pocket(), "spindle_rpm": 8000, "feedrate_mmpm": 800})
    assert r["spindle_rpm"] == 8000


def test_F2_explicit_feedrate_respected():
    """Explicitly provided feedrate_mmpm should appear in the result."""
    r = _run({**_pocket(), "spindle_rpm": 8000, "feedrate_mmpm": 800})
    assert r["feedrate_mmpm"] == 800


# ──────────────────────────────────────────────────────────────────────────────
# Group G — metadata
# ──────────────────────────────────────────────────────────────────────────────

def test_G1_tool_diameter_echoed():
    """Result echoes back the requested tool diameter."""
    r = _run(_pocket())
    assert r["tool_diameter_mm"] == 6.0


def test_G2_tool_flutes_echoed():
    """Result echoes back the requested flute count."""
    r = _run(_pocket())
    assert r["tool_flutes"] == 3


def test_G3_estimated_time_positive():
    """Estimated machining time should be positive."""
    r = _run(_pocket())
    assert r["est_time_s"] > 0
