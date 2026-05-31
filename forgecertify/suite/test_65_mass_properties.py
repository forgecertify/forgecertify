"""
test_65_mass_properties.py — Sprint 38b tests for the mass_properties
method implemented on ConvergentModelingEngine.

Volume uses the divergence theorem; surface area sums triangle areas;
centroid is area-weighted average of triangle centroids.  No OCC required.

Coverage:
  A — unit box: known volume (1.0), surface area (6.0), centroid (0.5,0.5,0.5) (5 tests)
  B — scaled box: volume and area scale correctly (3 tests)
  C — sphere approximation: volume and area within 5 % of analytic (3 tests)
  D — centroid accuracy: symmetric meshes have centroid at geometric centre (2 tests)
  E — watertightness flag: closed mesh True, open mesh False (2 tests)
  F — input types: MeshBody, dict, error handling (3 tests)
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
# Mesh fixtures
# ---------------------------------------------------------------------------

def _box_mesh(ox=0.0, oy=0.0, oz=0.0, sx=1.0, sy=1.0, sz=1.0):
    v = np.array([
        [ox,    oy,    oz   ], [ox+sx, oy,    oz   ],
        [ox+sx, oy+sy, oz   ], [ox,    oy+sy, oz   ],
        [ox,    oy,    oz+sz], [ox+sx, oy,    oz+sz],
        [ox+sx, oy+sy, oz+sz], [ox,    oy+sy, oz+sz],
    ], dtype=np.float64)
    t = np.array([
        [0,2,1],[0,3,2], [4,5,6],[4,6,7],
        [0,1,5],[0,5,4], [2,3,7],[2,7,6],
        [0,4,7],[0,7,3], [1,2,6],[1,6,5],
    ], dtype=np.int32)
    return {"vertices": v.tolist(), "triangles": t.tolist()}


def _sphere_mesh(n: int = 32):
    """UV sphere, radius 1."""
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
            a = i*n+j; b = i*n+(j+1)%n; c = (i+1)*n+j; d = (i+1)*n+(j+1)%n
            tris.extend([[a, b, d], [a, d, c]])
    return {"vertices": verts, "triangles": tris}


# ---------------------------------------------------------------------------
# Group A — Unit box
# ---------------------------------------------------------------------------

def test_A1_unit_box_ok():
    """mass_properties on a unit box returns ok=True."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_box_mesh())
    assert result["ok"] is True, result.get("error")


def test_A2_unit_box_volume():
    """Unit box volume is 1.0 (±1 %)."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_box_mesh())
    assert abs(result["volume"] - 1.0) < 0.01, f"volume={result['volume']}"


def test_A3_unit_box_surface_area():
    """Unit box surface area is 6.0 (±1 %)."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_box_mesh())
    assert abs(result["surface_area"] - 6.0) < 0.06, \
        f"surface_area={result['surface_area']}"


def test_A4_unit_box_centroid():
    """Unit box centroid is near (0.5, 0.5, 0.5)."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_box_mesh())
    c = result["centroid"]
    assert len(c) == 3
    assert all(abs(ci - 0.5) < 0.01 for ci in c), f"centroid={c}"


def test_A5_result_schema():
    """Result contains all required keys."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_box_mesh())
    for key in ("ok", "volume", "surface_area", "centroid", "is_watertight", "kernel"):
        assert key in result, f"Missing key: {key}"


# ---------------------------------------------------------------------------
# Group B — Scaled box
# ---------------------------------------------------------------------------

def test_B1_volume_scales_cubically():
    """2×2×2 box has volume 8.0."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_box_mesh(sx=2, sy=2, sz=2))
    assert abs(result["volume"] - 8.0) < 0.08, f"volume={result['volume']}"


def test_B2_surface_area_scales_quadratically():
    """2×2×2 box has surface area 24.0."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_box_mesh(sx=2, sy=2, sz=2))
    assert abs(result["surface_area"] - 24.0) < 0.24, \
        f"surface_area={result['surface_area']}"


def test_B3_offset_centroid():
    """Box at (3,4,5) has centroid near (3.5, 4.5, 5.5)."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_box_mesh(ox=3, oy=4, oz=5))
    c = result["centroid"]
    assert abs(c[0] - 3.5) < 0.01 and abs(c[1] - 4.5) < 0.01 and abs(c[2] - 5.5) < 0.01, \
        f"centroid={c}"


# ---------------------------------------------------------------------------
# Group C — Sphere approximation
# ---------------------------------------------------------------------------

def test_C1_sphere_volume_approx():
    """n=32 sphere volume ≈ (4/3)π r³ within 5 %."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_sphere_mesh(n=32))
    expected = (4 / 3) * math.pi
    assert abs(result["volume"] - expected) / expected < 0.05, \
        f"volume={result['volume']:.4f}, expected≈{expected:.4f}"


def test_C2_sphere_surface_area_approx():
    """n=32 sphere surface area ≈ 4π r² within 5 %."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_sphere_mesh(n=32))
    expected = 4 * math.pi
    assert abs(result["surface_area"] - expected) / expected < 0.05, \
        f"surface_area={result['surface_area']:.4f}, expected≈{expected:.4f}"


def test_C3_sphere_centroid_at_origin():
    """Sphere centred at origin has centroid near (0,0,0)."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_sphere_mesh(n=32))
    c = result["centroid"]
    assert all(abs(ci) < 0.05 for ci in c), f"centroid={c}"


# ---------------------------------------------------------------------------
# Group D — Centroid accuracy
# ---------------------------------------------------------------------------

def test_D1_symmetric_box_centroid():
    """Box from (-1,-1,-1) to (1,1,1) has centroid at origin."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_box_mesh(ox=-1, oy=-1, oz=-1, sx=2, sy=2, sz=2))
    c = result["centroid"]
    assert all(abs(ci) < 0.01 for ci in c), f"centroid={c}"


def test_D2_centroid_is_list_of_three():
    """centroid is a list of exactly 3 floats."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_box_mesh())
    c = result["centroid"]
    assert isinstance(c, list) and len(c) == 3
    assert all(isinstance(x, float) for x in c)


# ---------------------------------------------------------------------------
# Group E — Watertightness
# ---------------------------------------------------------------------------

def test_E1_closed_box_is_watertight():
    """Unit box (closed mesh) is flagged as watertight."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_box_mesh())
    assert result["is_watertight"] is True


def test_E2_open_mesh_not_watertight():
    """Mesh with a missing face is not watertight."""
    eng = ConvergentModelingEngine()
    d = _box_mesh()
    d["triangles"] = d["triangles"][:-2]   # remove last face (2 triangles)
    result = eng.mass_properties(d)
    assert result["is_watertight"] is False


# ---------------------------------------------------------------------------
# Group F — Input types and error handling
# ---------------------------------------------------------------------------

def test_F1_accepts_meshbody():
    """mass_properties accepts a MeshBody instance."""
    eng = ConvergentModelingEngine()
    d = _box_mesh()
    mb = MeshBody(d["vertices"], d["triangles"])
    result = eng.mass_properties(mb)
    assert result["ok"] is True
    assert abs(result["volume"] - 1.0) < 0.01


def test_F2_empty_mesh_returns_not_ok():
    """Empty mesh returns ok=False with error key."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties({"vertices": [], "triangles": []})
    assert result["ok"] is False
    assert "error" in result


def test_F3_kernel_field_is_forge_python():
    """kernel field is 'forge_python'."""
    eng = ConvergentModelingEngine()
    result = eng.mass_properties(_box_mesh())
    assert result["kernel"] == "forge_python"
