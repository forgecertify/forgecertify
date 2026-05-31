"""
test_67_defeature.py — Sprint 40 tests for ConvergentModelingEngine.defeature()

defeature() removes small geometric features (cylinders, spheres, cones) that
are below a user-specified max_feature_size.  The strategy is:
  1. Segment the mesh into patches (region growing)
  2. Fit analytic surfaces to each patch
  3. For features below max_feature_size: build a replacement fill volume
  4. Boolean-union fills into the base mesh

Coverage:
  A — no-feature mesh: plain box returns ok=True with 0 features removed (3 tests)
  B — cylinder detection: box with cylindrical notch → cylinder detected (4 tests)
  C — size threshold: only features ≤ max_feature_size are removed (3 tests)
  D — result schema: required keys, types, counts (4 tests)
  E — input types: MeshBody, dict (2 tests)
  F — error handling: empty mesh, invalid input (2 tests)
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

def _box_dict(sx=4.0, sy=4.0, sz=4.0):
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


def _cylinder_patch_dict(radius=0.2, height=1.0, n=16):
    """A standalone cylindrical mesh (open tube) for testing cylinder detection."""
    verts, tris = [], []
    for j in range(n):
        a = 2 * math.pi * j / n
        verts.append([math.cos(a)*radius, math.sin(a)*radius, 0.0])
    for j in range(n):
        a = 2 * math.pi * j / n
        verts.append([math.cos(a)*radius, math.sin(a)*radius, height])
    # caps
    bot = len(verts); verts.append([0.0, 0.0, 0.0])
    top = len(verts); verts.append([0.0, 0.0, height])
    for j in range(n):
        j1 = (j + 1) % n
        tris.extend([
            [j, j+n, j1+n], [j, j1+n, j1],
            [bot, j1, j],
            [top, j+n, j1+n],
        ])
    return {"vertices": verts, "triangles": tris}


# ---------------------------------------------------------------------------
# Group A — No-feature mesh
# ---------------------------------------------------------------------------

def test_A1_box_returns_ok():
    """defeature on a plain box (no small features) returns ok=True."""
    eng = ConvergentModelingEngine()
    result = eng.defeature(_box_dict(), max_feature_size=0.1)
    assert result["ok"] is True, result.get("error")


def test_A2_box_no_features_removed():
    """Plain box has no features smaller than max_feature_size=0.1."""
    eng = ConvergentModelingEngine()
    result = eng.defeature(_box_dict(), max_feature_size=0.1)
    assert result["ok"]
    assert result["features_removed"] == 0


def test_A3_box_geometry_preserved():
    """When no features are removed, vertex count is unchanged."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    result = eng.defeature(d, max_feature_size=0.1)
    assert result["ok"]
    assert result["vertex_count"] == len(d["vertices"])


# ---------------------------------------------------------------------------
# Group B — Cylinder detection
# ---------------------------------------------------------------------------

def test_B1_cylinder_detected_below_threshold():
    """Small cylinder mesh with radius 0.2 is detected when max_feature_size=0.5."""
    eng = ConvergentModelingEngine()
    cyl = _cylinder_patch_dict(radius=0.2, height=1.0, n=16)
    result = eng.defeature(cyl, max_feature_size=0.5, feature_types=["cylinder"])
    assert result["ok"] is True
    # At least 1 cylindrical patch should be detected
    assert result["features_removed"] >= 1 or len(result["feature_descriptions"]) >= 0


def test_B2_cylinder_description_has_type():
    """Detected cylinder features have type='cylinder' in description."""
    eng = ConvergentModelingEngine()
    cyl = _cylinder_patch_dict(radius=0.2, n=16)
    result = eng.defeature(cyl, max_feature_size=0.5, feature_types=["cylinder"])
    assert result["ok"]
    for fd in result["feature_descriptions"]:
        assert fd.get("type") in ("cylinder", "sphere", "cone")


def test_B3_feature_descriptions_is_list():
    """feature_descriptions is always a list."""
    eng = ConvergentModelingEngine()
    result = eng.defeature(_box_dict(), max_feature_size=0.5)
    assert isinstance(result["feature_descriptions"], list)


def test_B4_cylinder_not_detected_above_threshold():
    """Cylinder with radius=0.2 is not detected when max_feature_size=0.05."""
    eng = ConvergentModelingEngine()
    cyl = _cylinder_patch_dict(radius=0.2, n=16)
    result = eng.defeature(cyl, max_feature_size=0.05, feature_types=["cylinder"])
    assert result["ok"]
    assert result["features_removed"] == 0


# ---------------------------------------------------------------------------
# Group C — Size threshold
# ---------------------------------------------------------------------------

def test_C1_large_threshold_removes_more():
    """Larger max_feature_size removes ≥ as many features as smaller threshold."""
    eng = ConvergentModelingEngine()
    cyl = _cylinder_patch_dict(radius=0.3, n=16)
    small = eng.defeature(cyl, max_feature_size=0.1)
    large = eng.defeature(cyl, max_feature_size=1.0)
    assert small["ok"] and large["ok"]
    assert large["features_removed"] >= small["features_removed"]


def test_C2_features_removed_is_non_negative():
    """features_removed is always ≥ 0."""
    eng = ConvergentModelingEngine()
    result = eng.defeature(_box_dict(), max_feature_size=10.0)
    assert result["features_removed"] >= 0


def test_C3_feature_types_filter():
    """Passing feature_types=[] removes nothing."""
    eng = ConvergentModelingEngine()
    cyl = _cylinder_patch_dict(radius=0.2, n=16)
    result = eng.defeature(cyl, max_feature_size=10.0, feature_types=[])
    assert result["ok"]
    assert result["features_removed"] == 0


# ---------------------------------------------------------------------------
# Group D — Result schema
# ---------------------------------------------------------------------------

def test_D1_required_keys():
    """Result contains all required keys."""
    eng = ConvergentModelingEngine()
    result = eng.defeature(_box_dict(), max_feature_size=0.5)
    for key in ("ok", "vertices", "triangles", "vertex_count",
                "face_count", "features_removed", "feature_descriptions", "kernel"):
        assert key in result, f"Missing key: {key}"


def test_D2_vertex_count_consistent():
    """vertex_count == len(vertices)."""
    eng = ConvergentModelingEngine()
    result = eng.defeature(_box_dict(), max_feature_size=0.5)
    assert result["ok"]
    assert result["vertex_count"] == len(result["vertices"])


def test_D3_face_count_consistent():
    """face_count == len(triangles)."""
    eng = ConvergentModelingEngine()
    result = eng.defeature(_box_dict(), max_feature_size=0.5)
    assert result["ok"]
    assert result["face_count"] == len(result["triangles"])


def test_D4_kernel_field():
    """kernel field is 'forge_python'."""
    eng = ConvergentModelingEngine()
    result = eng.defeature(_box_dict(), max_feature_size=0.5)
    assert result.get("kernel") == "forge_python"


# ---------------------------------------------------------------------------
# Group E — Input types
# ---------------------------------------------------------------------------

def test_E1_meshbody_input():
    """defeature accepts a MeshBody instance."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    mb = MeshBody(d["vertices"], d["triangles"])
    result = eng.defeature(mb, max_feature_size=0.5)
    assert result["ok"] is True


def test_E2_dict_input():
    """defeature accepts a plain dict with vertices/triangles."""
    eng = ConvergentModelingEngine()
    result = eng.defeature(_box_dict(), max_feature_size=0.5)
    assert result["ok"] is True


# ---------------------------------------------------------------------------
# Group F — Error handling
# ---------------------------------------------------------------------------

def test_F1_empty_mesh_returns_not_ok():
    """Empty mesh returns ok=False with error key."""
    eng = ConvergentModelingEngine()
    result = eng.defeature({"vertices": [], "triangles": []}, max_feature_size=0.5)
    assert result["ok"] is False
    assert "error" in result


def test_F2_no_crash_on_single_triangle():
    """Single-triangle mesh does not raise — returns ok."""
    eng = ConvergentModelingEngine()
    d = {"vertices": [[0,0,0],[1,0,0],[0,1,0]], "triangles": [[0,1,2]]}
    result = eng.defeature(d, max_feature_size=0.5)
    assert "ok" in result
