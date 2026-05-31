"""
test_69_surface_intersect.py — Sprint 42 tests for
ConvergentModelingEngine.surface_surface_intersect()

surface_surface_intersect() computes the intersection curves between two
triangle meshes using the Möller 1997 triangle-triangle intersection test,
extended to return the intersection segment.  Segments are chained into
polyline loops.

Coverage:
  A — intersecting meshes: two overlapping boxes produce segments (4 tests)
  B — non-intersecting:    separated meshes produce no segments (3 tests)
  C — result shape:        segments are [pt_a, pt_b]; loops are polylines (4 tests)
  D — schema:              required keys, types (4 tests)
  E — input types:         MeshBody, dict (2 tests)
  F — error handling:      empty meshes, bad input (3 tests)
"""

from __future__ import annotations

import math
import pytest
import numpy as np

from forgecad.kernel.forge_kernel_convergent import (
    ConvergentModelingEngine,
    MeshBody,
)

pytestmark = [pytest.mark.forgekernel_only]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _box_dict(ox=0.0, oy=0.0, oz=0.0, sx=2.0, sy=2.0, sz=2.0):
    v = [
        [ox,   oy,   oz],   [ox+sx, oy,   oz],
        [ox+sx, oy+sy, oz],  [ox,   oy+sy, oz],
        [ox,   oy,   oz+sz], [ox+sx, oy,   oz+sz],
        [ox+sx, oy+sy, oz+sz],[ox,  oy+sy, oz+sz],
    ]
    t = [
        [0,2,1],[0,3,2],[4,5,6],[4,6,7],
        [0,1,5],[0,5,4],[2,3,7],[2,7,6],
        [0,4,7],[0,7,3],[1,2,6],[1,6,5],
    ]
    return {"vertices": v, "triangles": t}


# ---------------------------------------------------------------------------
# Group A — Intersecting meshes
# ---------------------------------------------------------------------------

def test_A1_intersecting_boxes_ok():
    """Two overlapping boxes → ok=True."""
    eng = ConvergentModelingEngine()
    a = _box_dict(ox=0.0)
    b = _box_dict(ox=1.0)   # offset by 1 — 50 % overlap
    result = eng.surface_surface_intersect(a, b)
    assert result["ok"] is True, result.get("error")


def test_A2_intersecting_boxes_have_segments():
    """Overlapping boxes produce at least 1 intersection segment."""
    eng = ConvergentModelingEngine()
    a = _box_dict(ox=0.0)
    b = _box_dict(ox=1.0)
    result = eng.surface_surface_intersect(a, b)
    assert result["ok"]
    assert result["segment_count"] >= 1


def test_A3_segments_are_pairs():
    """Each segment is a list of two 3-element points."""
    eng = ConvergentModelingEngine()
    a = _box_dict(ox=0.0)
    b = _box_dict(ox=1.0)
    result = eng.surface_surface_intersect(a, b)
    assert result["ok"]
    for seg in result["segments"][:5]:
        assert len(seg) == 2
        assert len(seg[0]) == 3
        assert len(seg[1]) == 3


def test_A4_loops_are_polylines():
    """Loops (if any) are lists of 3-element points with ≥ 2 points."""
    eng = ConvergentModelingEngine()
    a = _box_dict(ox=0.0)
    b = _box_dict(ox=1.0)
    result = eng.surface_surface_intersect(a, b, return_loops=True)
    assert result["ok"]
    for loop in result["loops"]:
        assert len(loop) >= 2
        for pt in loop[:3]:
            assert len(pt) == 3


# ---------------------------------------------------------------------------
# Group B — Non-intersecting meshes
# ---------------------------------------------------------------------------

def test_B1_separated_boxes_zero_segments():
    """Completely separate boxes → segment_count = 0."""
    eng = ConvergentModelingEngine()
    a = _box_dict(ox=0.0, sx=1.0, sy=1.0, sz=1.0)
    b = _box_dict(ox=5.0, sx=1.0, sy=1.0, sz=1.0)
    result = eng.surface_surface_intersect(a, b)
    assert result["ok"]
    assert result["segment_count"] == 0


def test_B2_separated_zero_loops():
    """Completely separate boxes → loop_count = 0."""
    eng = ConvergentModelingEngine()
    a = _box_dict(ox=0.0)
    b = _box_dict(ox=10.0)
    result = eng.surface_surface_intersect(a, b)
    assert result["ok"]
    assert result["loop_count"] == 0


def test_B3_no_loops_returns_empty_list():
    """segments and loops keys are lists even when empty."""
    eng = ConvergentModelingEngine()
    a = _box_dict(ox=0.0)
    b = _box_dict(ox=10.0)
    result = eng.surface_surface_intersect(a, b)
    assert isinstance(result["segments"], list)
    assert isinstance(result["loops"], list)


# ---------------------------------------------------------------------------
# Group C — Result shape
# ---------------------------------------------------------------------------

def test_C1_segment_count_consistent():
    """segment_count == len(segments)."""
    eng = ConvergentModelingEngine()
    a = _box_dict(ox=0.0)
    b = _box_dict(ox=1.0)
    result = eng.surface_surface_intersect(a, b)
    assert result["ok"]
    assert result["segment_count"] == len(result["segments"])


def test_C2_loop_count_consistent():
    """loop_count == len(loops)."""
    eng = ConvergentModelingEngine()
    a = _box_dict(ox=0.0)
    b = _box_dict(ox=1.0)
    result = eng.surface_surface_intersect(a, b, return_loops=True)
    assert result["ok"]
    assert result["loop_count"] == len(result["loops"])


def test_C3_return_loops_false_gives_empty_loops():
    """With return_loops=False, loops list is empty."""
    eng = ConvergentModelingEngine()
    a = _box_dict(ox=0.0)
    b = _box_dict(ox=1.0)
    result = eng.surface_surface_intersect(a, b, return_loops=False)
    assert result["ok"]
    assert result["loops"] == []


def test_C4_segments_are_float_coords():
    """Segment endpoints are floating-point coordinates."""
    eng = ConvergentModelingEngine()
    a = _box_dict(ox=0.0)
    b = _box_dict(ox=1.0)
    result = eng.surface_surface_intersect(a, b)
    assert result["ok"]
    if result["segments"]:
        seg = result["segments"][0]
        assert all(isinstance(c, float) for c in seg[0])


# ---------------------------------------------------------------------------
# Group D — Schema
# ---------------------------------------------------------------------------

def test_D1_required_keys():
    """Result contains all required keys."""
    eng = ConvergentModelingEngine()
    result = eng.surface_surface_intersect(_box_dict(), _box_dict(ox=1.0))
    for key in ("ok", "segments", "loops", "segment_count",
                "loop_count", "kernel"):
        assert key in result, f"Missing key: {key}"


def test_D2_kernel_field():
    """kernel field is 'forge_python'."""
    eng = ConvergentModelingEngine()
    result = eng.surface_surface_intersect(_box_dict(), _box_dict(ox=1.0))
    assert result.get("kernel") == "forge_python"


def test_D3_ok_is_bool():
    """ok field is a bool."""
    eng = ConvergentModelingEngine()
    result = eng.surface_surface_intersect(_box_dict(), _box_dict(ox=1.0))
    assert isinstance(result["ok"], bool)


def test_D4_segment_count_non_negative():
    """segment_count is non-negative."""
    eng = ConvergentModelingEngine()
    result = eng.surface_surface_intersect(_box_dict(), _box_dict(ox=1.0))
    assert result["ok"]
    assert result["segment_count"] >= 0


# ---------------------------------------------------------------------------
# Group E — Input types
# ---------------------------------------------------------------------------

def test_E1_meshbody_input():
    """surface_surface_intersect accepts MeshBody instances."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    mb = MeshBody(d["vertices"], d["triangles"])
    result = eng.surface_surface_intersect(mb, _box_dict(ox=1.0))
    assert result["ok"] is True


def test_E2_dict_input():
    """surface_surface_intersect accepts plain dicts."""
    eng = ConvergentModelingEngine()
    result = eng.surface_surface_intersect(_box_dict(), _box_dict(ox=1.0))
    assert result["ok"] is True


# ---------------------------------------------------------------------------
# Group F — Error handling
# ---------------------------------------------------------------------------

def test_F1_empty_mesh_a_zero_segments():
    """Empty first mesh returns ok=True with zero segments."""
    eng = ConvergentModelingEngine()
    result = eng.surface_surface_intersect(
        {"vertices": [[0,0,0],[1,0,0],[0,1,0]], "triangles": []},
        _box_dict(),
    )
    assert result["ok"] is True
    assert result["segment_count"] == 0


def test_F2_empty_mesh_b_zero_segments():
    """Empty second mesh returns ok=True with zero segments."""
    eng = ConvergentModelingEngine()
    result = eng.surface_surface_intersect(
        _box_dict(),
        {"vertices": [[0,0,0],[1,0,0],[0,1,0]], "triangles": []},
    )
    assert result["ok"] is True
    assert result["segment_count"] == 0


def test_F3_identical_meshes_no_crash():
    """Identical meshes (coincident) do not raise — returns ok."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    result = eng.surface_surface_intersect(d, d)
    assert "ok" in result
