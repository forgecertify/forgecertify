"""
test_68_heal_geometry.py — Sprint 41 tests for ConvergentModelingEngine.heal_geometry()

heal_geometry() repairs a triangle mesh through a pipeline:
  1. Remove degenerate (zero-area / repeated-index) triangles
  2. Snap near-coincident vertices
  3. Enforce consistent outward winding (flood-fill)
  4. Close small boundary gaps
  5. Remove self-intersecting triangle pairs

Coverage:
  A — basic:   ok=True; output has vertices/triangles; schema keys present (5 tests)
  B — degenerate removal: zero-area tris are removed (3 tests)
  C — winding: flip count reported; winding report is dict (3 tests)
  D — schema:  required keys, counts consistent, kernel field (4 tests)
  E — input types: MeshBody, dict, nested mesh dict (3 tests)
  F — error handling: empty mesh, bad dimensions (3 tests)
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

def _box_dict(sx=1.0, sy=1.0, sz=1.0):
    v = [
        [0,0,0],[sx,0,0],[sx,sy,0],[0,sy,0],
        [0,0,sz],[sx,0,sz],[sx,sy,sz],[0,sy,sz],
    ]
    t = [
        [0,2,1],[0,3,2],[4,5,6],[4,6,7],
        [0,1,5],[0,5,4],[2,3,7],[2,7,6],
        [0,4,7],[0,7,3],[1,2,6],[1,6,5],
    ]
    return {"vertices": v, "triangles": t}


def _box_with_degenerate_dict():
    """Box mesh with extra zero-area and repeated-index triangles injected."""
    d = _box_dict()
    v = d["vertices"]
    t = list(d["triangles"])
    # Zero-area: all three vertices identical
    t.append([0, 0, 0])
    # Repeated-index: v0==v1
    t.append([1, 1, 2])
    # Collinear (zero cross product)
    t.append([0, 1, 0])
    return {"vertices": v, "triangles": t}


def _sphere_dict(n=12):
    verts, tris = [], []
    for i in range(n + 1):
        lat = math.pi * (-0.5 + i / n)
        for j in range(n):
            lon = 2 * math.pi * j / n
            verts.append([math.cos(lat)*math.cos(lon),
                          math.cos(lat)*math.sin(lon),
                          math.sin(lat)])
    for i in range(n):
        for j in range(n):
            a=i*n+j; b=i*n+(j+1)%n; c=(i+1)*n+j; d=(i+1)*n+(j+1)%n
            tris.extend([[a,b,d],[a,d,c]])
    return {"vertices": verts, "triangles": tris}


# ---------------------------------------------------------------------------
# Group A — Basic
# ---------------------------------------------------------------------------

def test_A1_heal_box_ok():
    """heal_geometry on a clean box returns ok=True."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict())
    assert result["ok"] is True, result.get("error")


def test_A2_heal_box_has_vertices():
    """Output has non-empty vertices list."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict())
    assert result["ok"]
    assert len(result["vertices"]) > 0


def test_A3_heal_box_has_triangles():
    """Output has non-empty triangles list."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict())
    assert result["ok"]
    assert len(result["triangles"]) > 0


def test_A4_heal_sphere_ok():
    """heal_geometry on a sphere mesh returns ok=True."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_sphere_dict(n=10))
    assert result["ok"] is True, result.get("error")


def test_A5_report_key_present():
    """Result contains 'report' key."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict())
    assert result["ok"]
    assert "report" in result


# ---------------------------------------------------------------------------
# Group B — Degenerate removal
# ---------------------------------------------------------------------------

def test_B1_degenerate_tris_removed():
    """Box + 3 degenerate triangles: degenerate_removed > 0."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_with_degenerate_dict())
    assert result["ok"]
    assert result["report"]["degenerate_removed"] >= 1


def test_B2_face_count_less_than_input():
    """After removing degenerates, face_count < original triangle count."""
    eng = ConvergentModelingEngine()
    d = _box_with_degenerate_dict()
    result = eng.heal_geometry(d)
    assert result["ok"]
    assert result["face_count"] < len(d["triangles"])


def test_B3_clean_mesh_zero_degenerates():
    """Clean box mesh should report degenerate_removed=0."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict())
    assert result["ok"]
    assert result["report"]["degenerate_removed"] == 0


# ---------------------------------------------------------------------------
# Group C — Winding
# ---------------------------------------------------------------------------

def test_C1_winding_flipped_is_int():
    """report.winding_flipped is a non-negative integer."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict(), fix_winding=True)
    assert result["ok"]
    assert isinstance(result["report"]["winding_flipped"], int)
    assert result["report"]["winding_flipped"] >= 0


def test_C2_fix_winding_false_still_ok():
    """heal_geometry with fix_winding=False still returns ok=True."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict(), fix_winding=False)
    assert result["ok"] is True


def test_C3_report_is_dict():
    """report value is a dict with expected sub-keys."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict())
    assert result["ok"]
    rpt = result["report"]
    for key in ("degenerate_removed", "vertices_snapped", "winding_flipped",
                "gaps_closed", "si_pairs_removed", "open_edges_remaining",
                "is_watertight"):
        assert key in rpt, f"Missing report key: {key}"


# ---------------------------------------------------------------------------
# Group D — Schema
# ---------------------------------------------------------------------------

def test_D1_required_keys():
    """Result contains all required top-level keys."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict())
    for key in ("ok", "vertices", "triangles", "vertex_count",
                "face_count", "report", "kernel"):
        assert key in result, f"Missing key: {key}"


def test_D2_vertex_count_consistent():
    """vertex_count == len(vertices)."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict())
    assert result["ok"]
    assert result["vertex_count"] == len(result["vertices"])


def test_D3_face_count_consistent():
    """face_count == len(triangles)."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict())
    assert result["ok"]
    assert result["face_count"] == len(result["triangles"])


def test_D4_kernel_field():
    """kernel field is 'forge_python'."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict())
    assert result.get("kernel") == "forge_python"


# ---------------------------------------------------------------------------
# Group E — Input types
# ---------------------------------------------------------------------------

def test_E1_meshbody_input():
    """heal_geometry accepts a MeshBody instance."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    mb = MeshBody(d["vertices"], d["triangles"])
    result = eng.heal_geometry(mb)
    assert result["ok"] is True


def test_E2_dict_input():
    """heal_geometry accepts a plain dict with vertices/triangles."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict())
    assert result["ok"] is True


def test_E3_nested_mesh_dict():
    """heal_geometry accepts a dict with a nested 'mesh' key."""
    eng = ConvergentModelingEngine()
    wrapper = {"mesh": _box_dict()}
    result = eng.heal_geometry(wrapper)
    assert result["ok"] is True


# ---------------------------------------------------------------------------
# Group F — Error handling
# ---------------------------------------------------------------------------

def test_F1_empty_mesh_returns_not_ok():
    """Empty mesh returns ok=False with error key."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry({"vertices": [], "triangles": []})
    assert result["ok"] is False
    assert "error" in result


def test_F2_no_crash_single_triangle():
    """Single-triangle mesh does not crash."""
    eng = ConvergentModelingEngine()
    d = {"vertices": [[0,0,0],[1,0,0],[0,1,0]], "triangles": [[0,1,2]]}
    result = eng.heal_geometry(d)
    assert "ok" in result


def test_F3_flags_respected():
    """close_boundary_gaps=False and remove_si=False still return ok=True."""
    eng = ConvergentModelingEngine()
    result = eng.heal_geometry(_box_dict(),
                                close_boundary_gaps=False,
                                remove_si=False)
    assert result["ok"] is True
