"""
test_61_convergent.py — Sprint 34 tests for forge_kernel_convergent.py

Coverage:
  A — MeshBody construction and basic attributes (5 tests)
  B — MeshBody normal computation (3 tests)
  C — MeshBody bounding box (3 tests)
  D — MeshBody.transform (4 tests)
  E — MeshBody.to_dict serialisation (3 tests)
  F — ConvergentModelingEngine construction (3 tests)
  G — mesh_from_scan_points convex_hull path (4 tests)
  H — brep_boolean_with_mesh deferred — structured ok=False (3 tests)
  I — mesh_to_brep deferred — structured ok=False (3 tests)

Sprint 34 remediation note (parity matrix):
  brep_boolean_with_mesh and mesh_to_brep are formally deferred: both return
  structured {"ok": False, "error": "<human-readable>"} dictionaries rather
  than silently passing or raising. The working mesh path (MeshBody, convex
  hull reconstruction, normal computation) is fully functional and tested here.
"""

from __future__ import annotations

import math
import pytest

from forgecad.kernel.forge_kernel_convergent import (
    MeshBody,
    ConvergentModelingEngine,
)

pytestmark = [pytest.mark.forgekernel_only]


# ---------------------------------------------------------------------------
# Shared fixtures — minimal valid meshes
# ---------------------------------------------------------------------------

def _unit_tet():
    """Minimal tetrahedron (4 vertices, 4 triangles)."""
    vertices = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    triangles = [
        [0, 1, 2],
        [0, 1, 3],
        [0, 2, 3],
        [1, 2, 3],
    ]
    return MeshBody(vertices, triangles)


def _unit_cube_flat():
    """Box mesh: 8 verts, 12 triangles (2 per face)."""
    v = [
        [0,0,0],[1,0,0],[1,1,0],[0,1,0],
        [0,0,1],[1,0,1],[1,1,1],[0,1,1],
    ]
    t = [
        [0,1,2],[0,2,3],  # bottom
        [4,6,5],[4,7,6],  # top
        [0,1,5],[0,5,4],  # front
        [2,3,7],[2,7,6],  # back
        [0,3,7],[0,7,4],  # left
        [1,2,6],[1,6,5],  # right
    ]
    return MeshBody(v, t)


# ---------------------------------------------------------------------------
# Group A — MeshBody construction
# ---------------------------------------------------------------------------

def test_A1_meshbody_constructs():
    """MeshBody constructs from vertices and triangles."""
    m = _unit_tet()
    assert m is not None


def test_A2_meshbody_vertex_count():
    """MeshBody stores the correct number of vertices."""
    m = _unit_tet()
    assert len(m.vertices) == 4


def test_A3_meshbody_triangle_count():
    """MeshBody stores the correct number of triangles."""
    m = _unit_tet()
    assert len(m.triangles) == 4


def test_A4_meshbody_body_type():
    """MeshBody.body_type is 'mesh'."""
    m = _unit_tet()
    assert m.body_type == "mesh"


def test_A5_meshbody_normals_computed():
    """MeshBody automatically computes normals when none are provided."""
    m = _unit_tet()
    assert m.normals is not None
    assert len(m.normals) == len(m.vertices)


# ---------------------------------------------------------------------------
# Group B — Normal computation
# ---------------------------------------------------------------------------

def test_B1_normals_are_unit_length():
    """Every per-vertex normal has length ≈ 1."""
    m = _unit_cube_flat()
    for n in m.normals:
        length = math.sqrt(n[0]**2 + n[1]**2 + n[2]**2)
        assert abs(length - 1.0) < 1e-6, f"Normal {n} has length {length}"


def test_B2_normals_count_matches_vertices():
    """Normal array length equals vertex count."""
    m = _unit_cube_flat()
    assert len(m.normals) == len(m.vertices)


def test_B3_normals_explicit_override():
    """Explicitly supplied normals are stored as-is."""
    verts = [[0,0,0],[1,0,0],[0,1,0]]
    tris  = [[0,1,2]]
    normals = [[0,0,1],[0,0,1],[0,0,1]]
    m = MeshBody(verts, tris, normals)
    assert m.normals == normals


# ---------------------------------------------------------------------------
# Group C — Bounding box
# ---------------------------------------------------------------------------

def test_C1_bbox_is_six_tuple():
    """MeshBody.bbox is a 6-element tuple (xmin,ymin,zmin,xmax,ymax,zmax)."""
    m = _unit_tet()
    assert len(m.bbox) == 6


def test_C2_bbox_correct_extents_tet():
    """Tetrahedron bbox spans [0,1] on each axis."""
    m = _unit_tet()
    xmin, ymin, zmin, xmax, ymax, zmax = m.bbox
    assert xmin == pytest.approx(0.0)
    assert ymin == pytest.approx(0.0)
    assert zmin == pytest.approx(0.0)
    assert xmax == pytest.approx(1.0)
    assert ymax == pytest.approx(1.0)
    assert zmax == pytest.approx(1.0)


def test_C3_bbox_correct_extents_cube():
    """Unit cube bbox spans [0,1]³."""
    m = _unit_cube_flat()
    xmin, ymin, zmin, xmax, ymax, zmax = m.bbox
    assert xmax - xmin == pytest.approx(1.0)
    assert ymax - ymin == pytest.approx(1.0)
    assert zmax - zmin == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Group D — MeshBody.transform
# ---------------------------------------------------------------------------

def _identity_4x4():
    return [
        [1,0,0,0],
        [0,1,0,0],
        [0,0,1,0],
        [0,0,0,1],
    ]


def _translate_4x4(tx, ty, tz):
    return [
        [1,0,0,tx],
        [0,1,0,ty],
        [0,0,1,tz],
        [0,0,0,1],
    ]


def test_D1_identity_transform_preserves_vertices():
    """Identity 4×4 matrix leaves all vertices unchanged."""
    m = _unit_tet()
    m2 = m.transform(_identity_4x4())
    for orig, new in zip(m.vertices, m2.vertices):
        assert new == pytest.approx(orig, abs=1e-10)


def test_D2_translation_shifts_vertices():
    """Translation by (2,3,4) shifts all vertices by that offset."""
    m = _unit_tet()
    m2 = m.transform(_translate_4x4(2.0, 3.0, 4.0))
    for orig, new in zip(m.vertices, m2.vertices):
        assert new[0] == pytest.approx(orig[0] + 2.0)
        assert new[1] == pytest.approx(orig[1] + 3.0)
        assert new[2] == pytest.approx(orig[2] + 4.0)


def test_D3_transform_returns_new_meshbody():
    """transform() returns a new MeshBody, not a mutated original."""
    m = _unit_tet()
    m2 = m.transform(_translate_4x4(1.0, 0.0, 0.0))
    assert m2 is not m


def test_D4_transform_preserves_triangle_topology():
    """transform() does not change the triangle index array."""
    m = _unit_tet()
    m2 = m.transform(_translate_4x4(5.0, 5.0, 5.0))
    assert m2.triangles == m.triangles


# ---------------------------------------------------------------------------
# Group E — MeshBody.to_dict
# ---------------------------------------------------------------------------

def test_E1_to_dict_returns_dict():
    """to_dict() returns a dict."""
    m = _unit_tet()
    d = m.to_dict()
    assert isinstance(d, dict)


def test_E2_to_dict_required_keys():
    """to_dict() has vertices, triangles, normals, bbox, body_type."""
    m = _unit_tet()
    d = m.to_dict()
    for key in ("vertices", "triangles", "normals", "bbox", "body_type"):
        assert key in d, f"Missing key '{key}'"


def test_E3_to_dict_body_type_value():
    """to_dict()['body_type'] == 'mesh'."""
    m = _unit_tet()
    assert m.to_dict()["body_type"] == "mesh"


# ---------------------------------------------------------------------------
# Group F — ConvergentModelingEngine construction
# ---------------------------------------------------------------------------

def test_F1_engine_constructs():
    """ConvergentModelingEngine() constructs without error."""
    eng = ConvergentModelingEngine()
    assert eng is not None


def test_F2_engine_occ_flag_is_bool():
    """_occ_available is a bool."""
    eng = ConvergentModelingEngine()
    assert isinstance(eng._occ_available, bool)


def test_F3_engine_has_required_methods():
    """Engine exposes the documented public API."""
    eng = ConvergentModelingEngine()
    for method in (
        "mesh_from_stl",
        "mesh_from_scan_points",
        "brep_boolean_with_mesh",
        "mesh_to_brep",
    ):
        assert hasattr(eng, method), f"Missing method: {method}"


# ---------------------------------------------------------------------------
# Group G — mesh_from_scan_points convex_hull
# ---------------------------------------------------------------------------

def _cloud_cube():
    """8 corner points of a unit cube — well-defined convex hull."""
    return [
        [0.0,0.0,0.0],[1.0,0.0,0.0],[0.0,1.0,0.0],[1.0,1.0,0.0],
        [0.0,0.0,1.0],[1.0,0.0,1.0],[0.0,1.0,1.0],[1.0,1.0,1.0],
    ]


def test_G1_scan_points_convex_hull_ok():
    """mesh_from_scan_points with convex_hull returns ok=True."""
    eng = ConvergentModelingEngine()
    result = eng.mesh_from_scan_points(_cloud_cube(), method="convex_hull")
    assert result.get("ok") is True, f"Expected ok=True, got: {result}"


def test_G2_scan_points_convex_hull_has_mesh():
    """Result contains 'mesh' dict."""
    eng = ConvergentModelingEngine()
    result = eng.mesh_from_scan_points(_cloud_cube(), method="convex_hull")
    assert "mesh" in result


def test_G3_scan_points_convex_hull_vertex_count():
    """Reconstructed mesh retains all 8 input points as vertices."""
    eng = ConvergentModelingEngine()
    result = eng.mesh_from_scan_points(_cloud_cube(), method="convex_hull")
    assert result["vertex_count"] == 8


def test_G4_scan_points_empty_returns_not_ok():
    """Empty point cloud returns ok=False."""
    eng = ConvergentModelingEngine()
    result = eng.mesh_from_scan_points([])
    assert result.get("ok") is False


# ---------------------------------------------------------------------------
# Group H — brep_boolean_with_mesh (formally deferred)
# ---------------------------------------------------------------------------

def _engine_no_occ() -> ConvergentModelingEngine:
    eng = ConvergentModelingEngine()
    eng._occ_available = False
    return eng


def test_H1_brep_boolean_no_occ_returns_not_ok():
    """brep_boolean_with_mesh without OCC returns ok=False."""
    eng = _engine_no_occ()
    result = eng.brep_boolean_with_mesh(None, {})
    assert result.get("ok") is False


def test_H2_brep_boolean_deferred_returns_error_key():
    """brep_boolean_with_mesh (deferred) result contains 'error' key."""
    eng = _engine_no_occ()
    result = eng.brep_boolean_with_mesh(None, {}, operation="subtract")
    # Whether OCC absent or deferred path: must have an error description
    assert "error" in result


def test_H3_brep_boolean_never_raises():
    """brep_boolean_with_mesh does not raise on any input."""
    eng = _engine_no_occ()
    try:
        eng.brep_boolean_with_mesh(object(), {"junk": True}, operation="union")
    except Exception as exc:
        pytest.fail(f"brep_boolean_with_mesh raised: {exc}")


# ---------------------------------------------------------------------------
# Group I — mesh_to_brep (formally deferred)
# ---------------------------------------------------------------------------

def test_I1_mesh_to_brep_no_occ_returns_not_ok():
    """mesh_to_brep without OCC returns ok=False."""
    eng = _engine_no_occ()
    result = eng.mesh_to_brep({"vertices": [], "triangles": []})
    assert result.get("ok") is False


def test_I2_mesh_to_brep_has_error_key():
    """mesh_to_brep result contains 'error' key."""
    eng = _engine_no_occ()
    result = eng.mesh_to_brep({})
    assert "error" in result


def test_I3_mesh_to_brep_never_raises():
    """mesh_to_brep does not raise on any input."""
    eng = _engine_no_occ()
    try:
        eng.mesh_to_brep(None)
    except Exception as exc:
        pytest.fail(f"mesh_to_brep raised: {exc}")
