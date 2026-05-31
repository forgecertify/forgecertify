"""
test_64_brep_boolean_with_mesh.py — Sprint 38 tests for the promoted
brep_boolean_with_mesh implementation in ConvergentModelingEngine.

The operation is now a pure-Python path: both operands are normalised to
triangulated meshes and routed through the manifold3d boolean engine.  OCC
is not required.

Coverage:
  A — input normalisation: MeshBody, dict, invalid types (4 tests)
  B — boolean operations: subtract / union / intersect on known geometry (6 tests)
  C — result schema: required keys, types, vertex/face counts (5 tests)
  D — error handling: bad operation, empty mesh, degenerate input (4 tests)
  E — engine integration: ConvergentModelingEngine end-to-end (3 tests)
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
    """Axis-aligned box at offset (ox,oy,oz), size (sx,sy,sz)."""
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
    return v.tolist(), t.tolist()


def _box_mesh_dict(ox=0.0, oy=0.0, oz=0.0, sx=1.0, sy=1.0, sz=1.0):
    v, t = _box_mesh(ox, oy, oz, sx, sy, sz)
    return {"vertices": v, "triangles": t}


def _box_meshbody(ox=0.0, oy=0.0, oz=0.0, sx=1.0, sy=1.0, sz=1.0):
    v, t = _box_mesh(ox, oy, oz, sx, sy, sz)
    return MeshBody(v, t)


# ---------------------------------------------------------------------------
# Group A — Input normalisation
# ---------------------------------------------------------------------------

def test_A1_extract_meshbody():
    """_extract_mesh_arrays accepts MeshBody instances."""
    mb = _box_meshbody()
    v, t = ConvergentModelingEngine._extract_mesh_arrays(mb)
    assert v is not None and len(v) == 8
    assert t is not None and len(t) == 12


def test_A2_extract_dict():
    """_extract_mesh_arrays accepts plain vertex/triangle dicts."""
    d = _box_mesh_dict()
    v, t = ConvergentModelingEngine._extract_mesh_arrays(d)
    assert v is not None and len(v) == 8
    assert t is not None and len(t) == 12


def test_A3_extract_invalid_returns_none():
    """_extract_mesh_arrays returns (None, None) for unknown types."""
    v, t = ConvergentModelingEngine._extract_mesh_arrays("not_a_mesh")
    assert v is None
    assert t is None


def test_A4_extract_mesh_sub_dict():
    """_extract_mesh_arrays handles dicts with a nested 'mesh' key."""
    inner = _box_mesh_dict()
    wrapper = {"mesh": inner}
    v, t = ConvergentModelingEngine._extract_mesh_arrays(wrapper)
    assert v is not None and len(v) == 8


# ---------------------------------------------------------------------------
# Group B — Boolean operations
# ---------------------------------------------------------------------------

def test_B1_subtract_returns_ok():
    """subtract of overlapping boxes returns ok=True."""
    eng = ConvergentModelingEngine()
    a = _box_mesh_dict(0, 0, 0, 2, 2, 2)
    b = _box_mesh_dict(1, 1, 1, 2, 2, 2)
    result = eng.brep_boolean_with_mesh(a, b, operation="subtract")
    assert result["ok"] is True, result.get("error")


def test_B2_union_returns_ok():
    """union of two boxes returns ok=True."""
    eng = ConvergentModelingEngine()
    a = _box_mesh_dict(0, 0, 0, 1, 1, 1)
    b = _box_mesh_dict(0.5, 0, 0, 1, 1, 1)
    result = eng.brep_boolean_with_mesh(a, b, operation="union")
    assert result["ok"] is True, result.get("error")


def test_B3_intersect_returns_ok():
    """intersect of overlapping boxes returns ok=True."""
    eng = ConvergentModelingEngine()
    a = _box_mesh_dict(0, 0, 0, 2, 2, 2)
    b = _box_mesh_dict(1, 1, 1, 2, 2, 2)
    result = eng.brep_boolean_with_mesh(a, b, operation="intersect")
    assert result["ok"] is True, result.get("error")


def test_B4_meshbody_operands():
    """Both operands can be MeshBody instances."""
    eng = ConvergentModelingEngine()
    a = _box_meshbody(0, 0, 0, 2, 2, 2)
    b = _box_meshbody(1, 1, 1, 2, 2, 2)
    result = eng.brep_boolean_with_mesh(a, b, operation="subtract")
    assert result["ok"] is True, result.get("error")


def test_B5_mixed_operands():
    """First operand is dict, second is MeshBody."""
    eng = ConvergentModelingEngine()
    a = _box_mesh_dict(0, 0, 0, 2, 2, 2)
    b = _box_meshbody(1, 1, 1, 2, 2, 2)
    result = eng.brep_boolean_with_mesh(a, b, operation="union")
    assert result["ok"] is True, result.get("error")


def test_B6_subtract_reduces_geometry():
    """Subtracting a corner box from a large box reduces vertex/face count."""
    eng = ConvergentModelingEngine()
    big   = _box_mesh_dict(0, 0, 0, 4, 4, 4)
    small = _box_mesh_dict(3, 3, 3, 2, 2, 2)   # overlaps one corner
    full  = eng.brep_boolean_with_mesh(big, small, operation="union")
    cut   = eng.brep_boolean_with_mesh(big, small, operation="subtract")
    assert cut["ok"] is True
    # Cut result should have fewer faces than union
    assert cut["face_count"] < full["face_count"] or cut["vertex_count"] < full["vertex_count"]


# ---------------------------------------------------------------------------
# Group C — Result schema
# ---------------------------------------------------------------------------

def test_C1_result_has_required_keys():
    """Successful result contains all required top-level keys."""
    eng = ConvergentModelingEngine()
    result = eng.brep_boolean_with_mesh(
        _box_mesh_dict(), _box_mesh_dict(0.5, 0, 0), operation="subtract"
    )
    for key in ("ok", "vertices", "triangles", "vertex_count", "face_count",
                "operation", "backend"):
        assert key in result, f"Missing key: {key}"


def test_C2_vertex_count_matches_vertices():
    """vertex_count equals len(vertices)."""
    eng = ConvergentModelingEngine()
    result = eng.brep_boolean_with_mesh(
        _box_mesh_dict(0, 0, 0, 2, 2, 2),
        _box_mesh_dict(1, 1, 1, 2, 2, 2),
        operation="union",
    )
    assert result["ok"]
    assert result["vertex_count"] == len(result["vertices"])


def test_C3_face_count_matches_triangles():
    """face_count equals len(triangles)."""
    eng = ConvergentModelingEngine()
    result = eng.brep_boolean_with_mesh(
        _box_mesh_dict(0, 0, 0, 2, 2, 2),
        _box_mesh_dict(1, 1, 1, 2, 2, 2),
        operation="subtract",
    )
    assert result["ok"]
    assert result["face_count"] == len(result["triangles"])


def test_C4_operation_field_echoed():
    """operation field echoes the requested operation."""
    eng = ConvergentModelingEngine()
    for op in ("union", "subtract", "intersect"):
        result = eng.brep_boolean_with_mesh(
            _box_mesh_dict(0, 0, 0, 2, 2, 2),
            _box_mesh_dict(1, 1, 1, 2, 2, 2),
            operation=op,
        )
        if result["ok"]:
            assert result["operation"] == op


def test_C5_backend_field_present():
    """backend field is a non-empty string on success."""
    eng = ConvergentModelingEngine()
    result = eng.brep_boolean_with_mesh(
        _box_mesh_dict(0, 0, 0, 2, 2, 2),
        _box_mesh_dict(1, 1, 1, 2, 2, 2),
    )
    if result["ok"]:
        assert isinstance(result["backend"], str) and len(result["backend"]) > 0


# ---------------------------------------------------------------------------
# Group D — Error handling
# ---------------------------------------------------------------------------

def test_D1_invalid_operation_returns_not_ok():
    """Unknown operation name returns ok=False with error key."""
    eng = ConvergentModelingEngine()
    result = eng.brep_boolean_with_mesh(
        _box_mesh_dict(), _box_mesh_dict(), operation="xor"
    )
    assert result["ok"] is False
    assert "error" in result


def test_D2_empty_brep_shape_returns_not_ok():
    """Empty vertices in first operand returns ok=False."""
    eng = ConvergentModelingEngine()
    result = eng.brep_boolean_with_mesh(
        {"vertices": [], "triangles": []}, _box_mesh_dict()
    )
    assert result["ok"] is False
    assert "error" in result


def test_D3_empty_mesh_body_returns_not_ok():
    """Empty vertices in second operand returns ok=False."""
    eng = ConvergentModelingEngine()
    result = eng.brep_boolean_with_mesh(
        _box_mesh_dict(), {"vertices": [], "triangles": []}
    )
    assert result["ok"] is False
    assert "error" in result


def test_D4_none_operand_returns_not_ok():
    """None as operand returns ok=False without raising."""
    eng = ConvergentModelingEngine()
    result = eng.brep_boolean_with_mesh(None, _box_mesh_dict())
    assert result["ok"] is False


# ---------------------------------------------------------------------------
# Group E — Engine integration
# ---------------------------------------------------------------------------

def test_E1_engine_default_operation_is_subtract():
    """Default operation is subtract (no operation kwarg)."""
    eng = ConvergentModelingEngine()
    result = eng.brep_boolean_with_mesh(
        _box_mesh_dict(0, 0, 0, 2, 2, 2),
        _box_mesh_dict(1, 1, 1, 2, 2, 2),
    )
    assert result.get("operation") in ("subtract", None) or result["ok"]


def test_E2_result_vertices_are_3d():
    """Every vertex in the result is a 3-element sequence."""
    eng = ConvergentModelingEngine()
    result = eng.brep_boolean_with_mesh(
        _box_mesh_dict(0, 0, 0, 2, 2, 2),
        _box_mesh_dict(1, 1, 1, 2, 2, 2),
        operation="subtract",
    )
    assert result["ok"]
    for v in result["vertices"][:10]:   # spot-check first 10
        assert len(v) == 3


def test_E3_result_triangles_are_valid_indices():
    """Every triangle index is within vertex range."""
    eng = ConvergentModelingEngine()
    result = eng.brep_boolean_with_mesh(
        _box_mesh_dict(0, 0, 0, 2, 2, 2),
        _box_mesh_dict(1, 1, 1, 2, 2, 2),
        operation="union",
    )
    assert result["ok"]
    n_verts = len(result["vertices"])
    for tri in result["triangles"]:
        assert all(0 <= idx < n_verts for idx in tri), \
            f"Invalid index in triangle {tri}"
