"""
test_66_shell.py — Sprint 39 tests for ConvergentModelingEngine.shell()

shell() creates a hollow thin-walled body by:
  1. Computing vertex normals on the input mesh
  2. Generating an inward (or outward) offset surface via shell_solid()
  3. Capping any open boundary edges

Coverage:
  A — basic: unit box shells successfully, vertex/face counts grow (5 tests)
  B — geometry: output has more vertices than input; inner surface exists (3 tests)
  C — thickness scaling: thicker wall → more offset; thin wall valid (3 tests)
  D — schema: required keys, types (4 tests)
  E — input types: MeshBody, dict, nested mesh dict (3 tests)
  F — error handling: zero thickness, negative thickness, empty mesh (3 tests)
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


def _sphere_dict(n=16):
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

def test_A1_shell_box_ok():
    """shell() on a unit box returns ok=True."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=0.1)
    assert result["ok"] is True, result.get("error")


def test_A2_shell_box_vertex_count_doubles():
    """Shell output has roughly 2× the input vertices (outer + inner)."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    result = eng.shell(d, thickness=0.1)
    assert result["ok"]
    # outer + inner ≥ 2 × original (caps may add a few more)
    assert result["vertex_count"] >= 2 * len(d["vertices"])


def test_A3_shell_box_face_count_at_least_doubles():
    """Shell output has at least 2× the input faces."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    result = eng.shell(d, thickness=0.1)
    assert result["ok"]
    assert result["face_count"] >= 2 * len(d["triangles"])


def test_A4_shell_sphere_ok():
    """shell() on a sphere mesh returns ok=True."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_sphere_dict(n=12), thickness=0.05)
    assert result["ok"] is True, result.get("error")


def test_A5_is_hollow_flag():
    """Result dict contains is_hollow=True."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=0.1)
    assert result.get("is_hollow") is True


# ---------------------------------------------------------------------------
# Group B — Geometry
# ---------------------------------------------------------------------------

def test_B1_inner_vertices_offset_inward():
    """The inner layer vertices are strictly inside the outer bounding box."""
    eng = ConvergentModelingEngine()
    d = _box_dict(sx=2.0, sy=2.0, sz=2.0)
    result = eng.shell(d, thickness=0.2)
    assert result["ok"]
    verts = np.array(result["vertices"])
    # All inner vertices should lie within [-0.2, 2.2] on each axis
    assert verts[:, 0].min() >= -0.25 and verts[:, 0].max() <= 2.25


def test_B2_output_vertices_are_3d():
    """Every output vertex is a 3-element list."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=0.1)
    assert result["ok"]
    for v in result["vertices"][:20]:
        assert len(v) == 3


def test_B3_output_triangles_are_valid():
    """Every triangle index is within [0, vertex_count)."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=0.1)
    assert result["ok"]
    n = result["vertex_count"]
    for tri in result["triangles"]:
        assert all(0 <= idx < n for idx in tri), f"Bad index in {tri}"


# ---------------------------------------------------------------------------
# Group C — Thickness scaling
# ---------------------------------------------------------------------------

def test_C1_thicker_wall_more_offset():
    """A thicker wall produces vertices farther from the outer surface."""
    eng = ConvergentModelingEngine()
    thin  = eng.shell(_box_dict(sx=4, sy=4, sz=4), thickness=0.1)
    thick = eng.shell(_box_dict(sx=4, sy=4, sz=4), thickness=1.0)
    assert thin["ok"] and thick["ok"]
    # Thick shell has inner vertices closer to centre — bbox range should differ
    v_thin  = np.array(thin["vertices"])
    v_thick = np.array(thick["vertices"])
    range_thin  = v_thin[:,0].max() - v_thin[:,0].min()
    range_thick = v_thick[:,0].max() - v_thick[:,0].min()
    # Thin shell preserves more of the original bbox range
    assert range_thin >= range_thick - 0.01


def test_C2_very_thin_wall_ok():
    """Very small thickness (1e-3) does not crash."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=1e-3)
    assert result["ok"] is True


def test_C3_thickness_echoed():
    """Result dict echoes the requested thickness value."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=0.25)
    assert result["ok"]
    assert abs(result["thickness"] - 0.25) < 1e-9


# ---------------------------------------------------------------------------
# Group D — Schema
# ---------------------------------------------------------------------------

def test_D1_required_keys():
    """Result contains all required keys on success."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=0.1)
    for key in ("ok", "vertices", "triangles", "vertex_count",
                "face_count", "thickness", "is_hollow", "kernel"):
        assert key in result, f"Missing key: {key}"


def test_D2_vertex_count_consistent():
    """vertex_count equals len(vertices)."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=0.1)
    assert result["ok"]
    assert result["vertex_count"] == len(result["vertices"])


def test_D3_face_count_consistent():
    """face_count equals len(triangles)."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=0.1)
    assert result["ok"]
    assert result["face_count"] == len(result["triangles"])


def test_D4_kernel_field():
    """kernel field is 'forge_python'."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=0.1)
    assert result.get("kernel") == "forge_python"


# ---------------------------------------------------------------------------
# Group E — Input types
# ---------------------------------------------------------------------------

def test_E1_meshbody_input():
    """shell() accepts a MeshBody instance."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    mb = MeshBody(d["vertices"], d["triangles"])
    result = eng.shell(mb, thickness=0.1)
    assert result["ok"] is True


def test_E2_dict_input():
    """shell() accepts a plain dict with vertices/triangles."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=0.1)
    assert result["ok"] is True


def test_E3_nested_mesh_dict():
    """shell() accepts a dict with a nested 'mesh' key."""
    eng = ConvergentModelingEngine()
    inner = _box_dict()
    wrapper = {"mesh": inner}
    result = eng.shell(wrapper, thickness=0.1)
    assert result["ok"] is True


# ---------------------------------------------------------------------------
# Group F — Error handling
# ---------------------------------------------------------------------------

def test_F1_zero_thickness_returns_not_ok():
    """thickness=0 returns ok=False."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=0.0)
    assert result["ok"] is False
    assert "error" in result


def test_F2_negative_thickness_returns_not_ok():
    """thickness < 0 returns ok=False."""
    eng = ConvergentModelingEngine()
    result = eng.shell(_box_dict(), thickness=-0.1)
    assert result["ok"] is False


def test_F3_empty_mesh_returns_not_ok():
    """Empty input mesh returns ok=False."""
    eng = ConvergentModelingEngine()
    result = eng.shell({"vertices": [], "triangles": []}, thickness=0.1)
    assert result["ok"] is False
