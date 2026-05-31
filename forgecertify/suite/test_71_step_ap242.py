"""
test_71_step_ap242.py — Sprint 44 tests for
ConvergentModelingEngine.export_step_ap242()

export_step_ap242() writes a triangle mesh as a STEP AP242 file
containing a TESSELLATED_SOLID entity.

Coverage:
  A — basic:    ok=True; file is created; file starts with ISO-10303-21 (5 tests)
  B — content:  file ends correctly; contains part name; entity count > 0 (4 tests)
  C — schema:   required result keys; counts consistent (4 tests)
  D — options:  custom part_name; custom filename; default filename (3 tests)
  E — input types: MeshBody, dict (2 tests)
  F — error handling: empty mesh, bad dimensions (2 tests)
"""

from __future__ import annotations

import os
import tempfile
import pytest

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


def _tmp_step(suffix=".step"):
    """Return a temporary file path (caller must delete)."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    return path


# ---------------------------------------------------------------------------
# Group A — Basic
# ---------------------------------------------------------------------------

def test_A1_export_box_ok():
    """export_step_ap242 on a box returns ok=True."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        assert result["ok"] is True, result.get("error")
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_A2_file_is_created():
    """The output file actually exists on disk after the call."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        assert result["ok"]
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_A3_file_starts_with_iso_header():
    """STEP file starts with 'ISO-10303-21;'."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        assert result["ok"]
        with open(path) as f:
            first_line = f.readline().strip()
        assert first_line == "ISO-10303-21;"
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_A4_file_ends_with_footer():
    """STEP file ends with 'END-ISO-10303-21;'."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        assert result["ok"]
        with open(path) as f:
            content = f.read()
        assert "END-ISO-10303-21;" in content
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_A5_file_contains_data_section():
    """STEP file contains 'DATA;' section marker."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        assert result["ok"]
        with open(path) as f:
            content = f.read()
        assert "DATA;" in content
    finally:
        if os.path.exists(path):
            os.unlink(path)


# ---------------------------------------------------------------------------
# Group B — Content
# ---------------------------------------------------------------------------

def test_B1_file_contains_tessellated_solid():
    """STEP file contains TESSELLATED_SOLID entity."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        assert result["ok"]
        with open(path) as f:
            content = f.read()
        assert "TESSELLATED_SOLID" in content
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_B2_file_contains_part_name():
    """STEP file contains the user-supplied part name."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    part = "MyTestPart"
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path,
                                       part_name=part)
        assert result["ok"]
        with open(path) as f:
            content = f.read()
        assert part in content
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_B3_entity_count_positive():
    """entity_count in result is a positive integer."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        assert result["ok"]
        assert isinstance(result["entity_count"], int)
        assert result["entity_count"] > 0
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_B4_file_contains_coordinates():
    """STEP file contains COORDINATES_LIST entity."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        assert result["ok"]
        with open(path) as f:
            content = f.read()
        assert "COORDINATES_LIST" in content
    finally:
        if os.path.exists(path):
            os.unlink(path)


# ---------------------------------------------------------------------------
# Group C — Schema
# ---------------------------------------------------------------------------

def test_C1_required_keys():
    """Result contains all required keys."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        for key in ("ok", "filename", "entity_count", "vertex_count",
                    "face_count", "format", "schema", "kernel"):
            assert key in result, f"Missing key: {key}"
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_C2_vertex_count_consistent():
    """vertex_count in result == vertices in input."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    d = _box_dict()
    try:
        result = eng.export_step_ap242(d, filename=path)
        assert result["ok"]
        assert result["vertex_count"] == len(d["vertices"])
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_C3_face_count_consistent():
    """face_count in result == triangles in input."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    d = _box_dict()
    try:
        result = eng.export_step_ap242(d, filename=path)
        assert result["ok"]
        assert result["face_count"] == len(d["triangles"])
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_C4_kernel_field():
    """kernel field is 'forge_python'."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        assert result.get("kernel") == "forge_python"
    finally:
        if os.path.exists(path):
            os.unlink(path)


# ---------------------------------------------------------------------------
# Group D — Options
# ---------------------------------------------------------------------------

def test_D1_custom_part_name_in_result():
    """Custom part_name is echoed through the file and result."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path,
                                       part_name="Sprocket_A")
        assert result["ok"]
        with open(path) as f:
            content = f.read()
        assert "Sprocket_A" in content
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_D2_custom_filename_used():
    """filename in result matches the path passed in."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        assert result["ok"]
        assert result["filename"] == path
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_D3_format_is_tessellated_solid():
    """format field in result is 'TESSELLATED_SOLID'."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        assert result["ok"]
        assert result["format"] == "TESSELLATED_SOLID"
    finally:
        if os.path.exists(path):
            os.unlink(path)


# ---------------------------------------------------------------------------
# Group E — Input types
# ---------------------------------------------------------------------------

def test_E1_meshbody_input():
    """export_step_ap242 accepts a MeshBody instance."""
    eng = ConvergentModelingEngine()
    d = _box_dict()
    mb = MeshBody(d["vertices"], d["triangles"])
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(mb, filename=path)
        assert result["ok"] is True
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_E2_dict_input():
    """export_step_ap242 accepts a plain dict."""
    eng = ConvergentModelingEngine()
    path = _tmp_step()
    try:
        result = eng.export_step_ap242(_box_dict(), filename=path)
        assert result["ok"] is True
    finally:
        if os.path.exists(path):
            os.unlink(path)


# ---------------------------------------------------------------------------
# Group F — Error handling
# ---------------------------------------------------------------------------

def test_F1_empty_mesh_error():
    """Empty mesh returns ok=False."""
    eng = ConvergentModelingEngine()
    result = eng.export_step_ap242({"vertices": [], "triangles": []})
    assert result["ok"] is False
    assert "error" in result


def test_F2_bad_vertex_shape_error():
    """2D vertex list (wrong shape) returns ok=False."""
    eng = ConvergentModelingEngine()
    result = eng.export_step_ap242(
        {"vertices": [[0, 0], [1, 0], [0, 1]],
         "triangles": [[0, 1, 2]]})
    assert result["ok"] is False
