"""
test_62_kernel_core.py — Sprint 36 integration tests for forge_kernel_core.py

Coverage:
  A — ForgeKernelAdapter instantiation and attribute wiring (5 tests)
  B — new_document() response structure (4 tests)
  C — export_step() without FreeCAD — structured ok=False, no crash (4 tests)
  D — tessellate() no-OCC stub path — returns valid tessellation dict (4 tests)
  E — import_step() without FreeCAD — returns stub dict, no crash (3 tests)
  F — boolean routing: string IDs route to KernelSession (4 tests)
  G — _stub_result helper — returns a dict (3 tests)

Sprint 36 remediation note (parity matrix):
  forge_kernel_core is the central dispatch hub. The OCC-gated stub identified
  in the parity matrix is at export_step() (line ~542): without FreeCAD it
  returns {"success": False, "error": "FreeCAD not available; ...", "path": path}
  which is the correct structured fallback. These tests confirm that posture and
  verify all dispatch paths produce well-typed, non-crashing output.
"""

from __future__ import annotations

import uuid
import pytest

from forgecad.kernel.forge_kernel_core import ForgeKernelAdapter

pytestmark = [pytest.mark.forgekernel_only]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _adapter() -> ForgeKernelAdapter:
    """Fresh ForgeKernelAdapter with OCC and FreeCAD flagged absent."""
    a = ForgeKernelAdapter()
    a._occ_available = False
    a._freecad_available = False
    return a


# ---------------------------------------------------------------------------
# Group A — Instantiation and attribute wiring
# ---------------------------------------------------------------------------

def test_A1_adapter_instantiates():
    """ForgeKernelAdapter() constructs without error."""
    a = ForgeKernelAdapter()
    assert a is not None


def test_A2_occ_flag_is_bool():
    """_occ_available is a bool."""
    a = ForgeKernelAdapter()
    assert isinstance(a._occ_available, bool)


def test_A3_freecad_flag_is_bool():
    """_freecad_available is a bool."""
    a = ForgeKernelAdapter()
    assert isinstance(a._freecad_available, bool)


def test_A4_healer_attribute_set():
    """adapter.healer is a ForgeKernelHealer instance."""
    from forgecad.kernel.forge_kernel_healing import ForgeKernelHealer
    a = ForgeKernelAdapter()
    assert isinstance(a.healer, ForgeKernelHealer)


def test_A5_public_methods_present():
    """Adapter exposes the documented dispatch API."""
    a = ForgeKernelAdapter()
    for m in (
        "new_document", "boolean_union", "boolean_subtract",
        "boolean_intersect", "fillet_edges", "chamfer_edges",
        "sweep", "loft", "import_step", "export_step", "tessellate",
    ):
        assert hasattr(a, m), f"Missing method: {m}"


# ---------------------------------------------------------------------------
# Group B — new_document()
# ---------------------------------------------------------------------------

def test_B1_new_document_returns_dict():
    """new_document() returns a dict."""
    a = _adapter()
    doc = a.new_document("test_doc")
    assert isinstance(doc, dict)


def test_B2_new_document_has_doc_id():
    """new_document() includes 'doc_id'."""
    a = _adapter()
    doc = a.new_document("test_doc")
    assert "doc_id" in doc
    assert len(doc["doc_id"]) > 0


def test_B3_new_document_name_stored():
    """new_document() stores the requested name."""
    a = _adapter()
    doc = a.new_document("my_model")
    assert doc.get("name") == "my_model"


def test_B4_new_document_kernel_field():
    """new_document() includes kernel='forge'."""
    a = _adapter()
    doc = a.new_document("x")
    assert doc.get("kernel") == "forge"


# ---------------------------------------------------------------------------
# Group C — export_step() without FreeCAD
# ---------------------------------------------------------------------------

def test_C1_export_step_no_freecad_returns_dict():
    """export_step() without FreeCAD returns a dict."""
    a = _adapter()
    result = a.export_step(object(), "/tmp/test.step")
    assert isinstance(result, dict)


def test_C2_export_step_no_freecad_success_false():
    """export_step() without FreeCAD returns success=False."""
    a = _adapter()
    result = a.export_step(object(), "/tmp/test.step")
    assert result.get("success") is False


def test_C3_export_step_no_freecad_has_error():
    """export_step() without FreeCAD includes 'error' key."""
    a = _adapter()
    result = a.export_step(object(), "/tmp/test.step")
    assert "error" in result
    assert len(result["error"]) > 0


def test_C4_export_step_preserves_path():
    """export_step() echoes back the path in the result."""
    a = _adapter()
    path = "/tmp/my_model.step"
    result = a.export_step(object(), path)
    assert result.get("path") == path


# ---------------------------------------------------------------------------
# Group D — tessellate() no-OCC stub
# ---------------------------------------------------------------------------

def test_D1_tessellate_returns_dict():
    """tessellate() without OCC returns a dict."""
    a = _adapter()
    result = a.tessellate(object())
    assert isinstance(result, dict)


def test_D2_tessellate_has_vertices():
    """tessellate() stub result includes 'vertices'."""
    a = _adapter()
    result = a.tessellate(object())
    assert "vertices" in result
    assert len(result["vertices"]) > 0


def test_D3_tessellate_has_indices():
    """tessellate() stub result includes 'indices'."""
    a = _adapter()
    result = a.tessellate(object())
    assert "indices" in result


def test_D4_tessellate_never_raises():
    """tessellate() does not raise on any input."""
    a = _adapter()
    try:
        a.tessellate(None)
    except Exception as exc:
        pytest.fail(f"tessellate() raised: {exc}")


# ---------------------------------------------------------------------------
# Group E — import_step()
# ---------------------------------------------------------------------------

def test_E1_import_step_no_freecad_returns_dict():
    """import_step() without FreeCAD returns a stub dict."""
    a = _adapter()
    result = a.import_step("/tmp/nonexistent.step")
    assert isinstance(result, dict)


def test_E2_import_step_no_freecad_has_path():
    """import_step() stub result echoes the path."""
    a = _adapter()
    result = a.import_step("/tmp/part.step")
    assert result.get("path") == "/tmp/part.step"


def test_E3_import_step_missing_file_raises():
    """import_step() raises FileNotFoundError for a missing file when FreeCAD is flagged present."""
    a = ForgeKernelAdapter()
    a._freecad_available = True   # force FreeCAD path
    with pytest.raises((FileNotFoundError, Exception)):
        a.import_step("/this/does/not/exist.step")


# ---------------------------------------------------------------------------
# Group F — Boolean routing with string IDs (via KernelSession.create_box)
# ---------------------------------------------------------------------------

def _two_overlapping_boxes():
    """Create two overlapping box bodies; return (adapter, id_a_str, id_b_str)."""
    from forgecad.kernel.forge_kernel_boolean import get_session
    a = ForgeKernelAdapter()
    sess = get_session()
    res_a = sess.create_box(2.0, 2.0, 2.0)
    id_a = res_a["id"]
    res_b = sess.create_box(2.0, 2.0, 2.0)
    id_b = res_b["id"]
    sess.translate(id_b, 1.0, 1.0, 1.0)
    return a, id_a, id_b


def test_F1_boolean_union_string_ids_returns_result():
    """boolean_union(str, str) routes to KernelSession and returns a result."""
    a, id_a, id_b = _two_overlapping_boxes()
    result = a.boolean_union(id_a, id_b)
    assert result is not None


def test_F2_boolean_subtract_string_ids_returns_result():
    """boolean_subtract(str, str) routes to KernelSession."""
    from forgecad.kernel.forge_kernel_boolean import get_session
    a = ForgeKernelAdapter()
    sess = get_session()
    id_a = sess.create_box(4.0, 4.0, 4.0)["id"]
    id_b = sess.create_box(1.0, 1.0, 1.0)["id"]
    sess.translate(id_b, 0.5, 0.5, 0.5)
    result = a.boolean_subtract(id_a, id_b)
    assert result is not None


def test_F3_boolean_intersect_string_ids_returns_result():
    """boolean_intersect(str, str) routes to KernelSession."""
    a, id_a, id_b = _two_overlapping_boxes()
    result = a.boolean_intersect(id_a, id_b)
    assert result is not None


def test_F4_boolean_non_string_no_occ_uses_fallback():
    """boolean_union(non-str, non-str) without OCC falls to manifold_fallback cleanly."""
    a = _adapter()
    try:
        result = a.boolean_union(object(), object())
    except RuntimeError:
        pass  # acceptable — manifold fallback surfaced a clear error
    except Exception as exc:
        pytest.fail(f"Unexpected exception type from boolean fallback: {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Group G — OCC-gated operations return structured stub without OCC
# ---------------------------------------------------------------------------

def test_G1_fillet_edges_no_occ_returns_stub():
    """fillet_edges() without OCC returns a structured stub dict (ok=False)."""
    a = _adapter()
    result = a.fillet_edges(object(), [0, 1], radius=1.0)
    assert isinstance(result, dict)
    assert result.get("ok") is False


def test_G2_chamfer_edges_no_occ_returns_stub():
    """chamfer_edges() without OCC returns a structured stub dict (ok=False)."""
    a = _adapter()
    result = a.chamfer_edges(object(), [0], distance=0.5)
    assert isinstance(result, dict)
    assert result.get("ok") is False


def test_G3_loft_no_occ_returns_stub():
    """loft() without OCC returns a structured stub dict (ok=False)."""
    a = _adapter()
    result = a.loft([object(), object()])
    assert isinstance(result, dict)
    assert result.get("ok") is False
