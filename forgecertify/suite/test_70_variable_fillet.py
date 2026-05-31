"""
test_70_variable_fillet.py — Sprint 43 tests for
ConvergentModelingEngine.variable_radius_fillet()

variable_radius_fillet() detects sharp edges (by dihedral angle) and
appends arc-profile fillet ribbons to the mesh.

Coverage:
  A — basic:       box filleted → more vertices/faces; ok=True (5 tests)
  B — no features: box with large threshold or no sharp edges (3 tests)
  C — radius:      larger radius → more geometry; non-positive radius → error (3 tests)
  D — schema:      required keys, counts consistent, kernel field (4 tests)
  E — input types: MeshBody, dict (2 tests)
  F — error handling: empty mesh, bad radius (3 tests)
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

def _box_dict(sx=2.0, sy=2.0, sz=2.0):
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


# ---------------------------------------------------------------------------
# Group A — Basic
# ---------------------------------------------------------------------------

def test_A1_fillet_box_ok():
    """variable_radius_fillet on a box returns ok=True."""
    eng = ConvergentModelingEngine()
    # Box corner edges have 90° dihedral between outward normals.
    # threshold=30° means "fillet edges where dihedral > 30°" → all 90° box
    # corner edges qualify.
    result = eng.variable_radius_fillet(_box_dict(), radius_start=0.1,
                                        sharp_angle_deg=30.0)
    assert result["ok"] is True, result.get("error")


def test_A2_fillet_adds_vertices():
    """Filleted box has more vertices than the original."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    result = eng.variable_radius_fillet(d, radius_start=0.1, sharp_angle_deg=30.0)
    assert result["ok"]
    # If any edges were filleted we get extra vertices
    if result["edges_filleted"] > 0:
        assert result["vertex_count"] > len(d["vertices"])


def test_A3_fillet_adds_faces():
    """Filleted box has at least as many faces as the original."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    result = eng.variable_radius_fillet(d, radius_start=0.1, sharp_angle_deg=30.0)
    assert result["ok"]
    assert result["face_count"] >= len(d["triangles"])


def test_A4_edges_filleted_non_negative():
    """edges_filleted is always non-negative."""
    eng = ConvergentModelingEngine()
    result = eng.variable_radius_fillet(_box_dict(), radius_start=0.2)
    assert result["ok"]
    assert result["edges_filleted"] >= 0


def test_A5_radii_range_echoed():
    """radii_range is echoed correctly in the result."""
    eng = ConvergentModelingEngine()
    result = eng.variable_radius_fillet(_box_dict(),
                                        radius_start=0.1, radius_end=0.3)
    assert result["ok"]
    assert abs(result["radii_range"][0] - 0.1) < 1e-9
    assert abs(result["radii_range"][1] - 0.3) < 1e-9


# ---------------------------------------------------------------------------
# Group B — No features / high threshold
# ---------------------------------------------------------------------------

def test_B1_high_threshold_zero_fillets():
    """sharp_angle_deg=170° matches nothing (box edges are 90°) — edges_filleted == 0."""
    eng = ConvergentModelingEngine()
    # Box corner edges have 90° dihedral between normals.
    # Threshold 170° means "only fillet edges > 170°" → box edges don't qualify.
    result = eng.variable_radius_fillet(_box_dict(), radius_start=0.1,
                                        sharp_angle_deg=170.0)
    assert result["ok"]
    assert result["edges_filleted"] == 0


def test_B2_no_edges_geometry_unchanged():
    """When edges_filleted == 0, face count equals input face count."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    result = eng.variable_radius_fillet(d, radius_start=0.1,
                                        sharp_angle_deg=170.0)
    assert result["ok"]
    assert result["face_count"] == len(d["triangles"])


def test_B3_chains_found_non_negative():
    """chains_found is always ≥ 0."""
    eng = ConvergentModelingEngine()
    result = eng.variable_radius_fillet(_box_dict(), radius_start=0.1)
    assert result["ok"]
    assert result["chains_found"] >= 0


# ---------------------------------------------------------------------------
# Group C — Radius effects
# ---------------------------------------------------------------------------

def test_C1_larger_radius_more_geometry():
    """Larger radius generates at least as many vertices as smaller radius."""
    eng = ConvergentModelingEngine()
    small = eng.variable_radius_fillet(_box_dict(), radius_start=0.05,
                                       sharp_angle_deg=30.0)
    large = eng.variable_radius_fillet(_box_dict(), radius_start=0.3,
                                       sharp_angle_deg=30.0)
    assert small["ok"] and large["ok"]
    assert large["vertex_count"] >= small["vertex_count"]


def test_C2_non_positive_radius_error():
    """radius_start <= 0 returns ok=False."""
    eng = ConvergentModelingEngine()
    result = eng.variable_radius_fillet(_box_dict(), radius_start=0.0)
    assert result["ok"] is False
    assert "error" in result


def test_C3_negative_radius_error():
    """Negative radius returns ok=False."""
    eng = ConvergentModelingEngine()
    result = eng.variable_radius_fillet(_box_dict(), radius_start=-0.1)
    assert result["ok"] is False


# ---------------------------------------------------------------------------
# Group D — Schema
# ---------------------------------------------------------------------------

def test_D1_required_keys():
    """Result contains all required keys."""
    eng = ConvergentModelingEngine()
    result = eng.variable_radius_fillet(_box_dict(), radius_start=0.1)
    for key in ("ok", "vertices", "triangles", "vertex_count",
                "face_count", "edges_filleted", "radii_range",
                "chains_found", "kernel"):
        assert key in result, f"Missing key: {key}"


def test_D2_vertex_count_consistent():
    """vertex_count == len(vertices)."""
    eng = ConvergentModelingEngine()
    result = eng.variable_radius_fillet(_box_dict(), radius_start=0.1)
    assert result["ok"]
    assert result["vertex_count"] == len(result["vertices"])


def test_D3_face_count_consistent():
    """face_count == len(triangles)."""
    eng = ConvergentModelingEngine()
    result = eng.variable_radius_fillet(_box_dict(), radius_start=0.1)
    assert result["ok"]
    assert result["face_count"] == len(result["triangles"])


def test_D4_kernel_field():
    """kernel field is 'forge_python'."""
    eng = ConvergentModelingEngine()
    result = eng.variable_radius_fillet(_box_dict(), radius_start=0.1)
    assert result.get("kernel") == "forge_python"


# ---------------------------------------------------------------------------
# Group E — Input types
# ---------------------------------------------------------------------------

def test_E1_meshbody_input():
    """variable_radius_fillet accepts MeshBody instance."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    mb = MeshBody(d["vertices"], d["triangles"])
    result = eng.variable_radius_fillet(mb, radius_start=0.1)
    assert result["ok"] is True


def test_E2_dict_input():
    """variable_radius_fillet accepts plain dict."""
    eng = ConvergentModelingEngine()
    result = eng.variable_radius_fillet(_box_dict(), radius_start=0.1)
    assert result["ok"] is True


# ---------------------------------------------------------------------------
# Group F — Error handling
# ---------------------------------------------------------------------------

def test_F1_empty_mesh_error():
    """Empty mesh returns ok=False."""
    eng = ConvergentModelingEngine()
    result = eng.variable_radius_fillet(
        {"vertices": [], "triangles": []}, radius_start=0.1)
    assert result["ok"] is False
    assert "error" in result


def test_F2_single_triangle_no_crash():
    """Single triangle does not raise."""
    eng = ConvergentModelingEngine()
    d = {"vertices": [[0,0,0],[1,0,0],[0,1,0]], "triangles": [[0,1,2]]}
    result = eng.variable_radius_fillet(d, radius_start=0.1)
    assert "ok" in result


def test_F3_invalid_angle_error():
    """sharp_angle_deg=0 returns ok=False."""
    eng = ConvergentModelingEngine()
    result = eng.variable_radius_fillet(_box_dict(), radius_start=0.1,
                                        sharp_angle_deg=0.0)
    assert result["ok"] is False
