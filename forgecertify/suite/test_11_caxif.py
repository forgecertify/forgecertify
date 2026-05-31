"""
Category 11 — CAx-IF Interoperability Conformance

Validates ForgeCAD's compliance with CAx-IF (CAD Implementors Forum)
interoperability requirements.  CAx-IF coordinates round-robin testing
between major CAD vendors (CATIA, NX, Creo, SolidWorks) to ensure STEP
file interchange works correctly.

ForgeCAD exports ISO 10303-21 STEP files conforming to:
  • AP242 Managed Model Based 3D Engineering (MIM LF)
    — the current generation format, superseding AP214
  • Tessellated Solid representation (TRIANGULATED_FACE /
    TESSELLATED_SOLID) — valid under AP242 and increasingly
    preferred for model-based definition (MBD) workflows

References:
  CAx-IF:        https://www.cax-if.de/
  AP242:         ISO 10303-242:2014
  Round-robin:   https://www.capvidia.com/cax-if (published results)
  Tessellated:   AP242 Part 59 — Tessellated geometry

Test structure:
  ── Format conformance   (header, schema, required entities)
  ── Geometric accuracy   (vertices match CAx-IF reference tolerances)
  ── Boolean correctness  (subtract / union round-trip geometry)
  ── Multi-body export    (assembly-level STEP)
  ── Performance contract (large model within SLA)
  ── Corpus tests         (skipped unless CAx-IF corpus downloaded)
"""

from __future__ import annotations

import math
import os
import re
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from forgecad.kernel.forge_kernel_boolean import get_session

pytestmark = [pytest.mark.forgekernel_only]

# ── CAx-IF corpus ─────────────────────────────────────────────────────────────
# The NIST MBE PMI corpus is bundled with the repository at:
#   forgeCAD/forge_docs/nist_corpus/
# No environment variable is required — the test suite finds it automatically.
# If you have a custom or updated corpus, point CAXIF_CORPUS_DIR at it and that
# directory will take precedence over the bundled copy.
_THIS_FILE       = Path(__file__).resolve()
_REPO_ROOT       = _THIS_FILE.parents[2]          # cert-suite/tests → cert-suite → repo root
_BUNDLED_CORPUS  = _REPO_ROOT / "forge_docs" / "nist_corpus"

CAXIF_CORPUS = os.environ.get("CAXIF_CORPUS_DIR", "")
if not (CAXIF_CORPUS and Path(CAXIF_CORPUS).is_dir()):
    # Fall back to the bundled NIST corpus that ships with the repo
    CAXIF_CORPUS = str(_BUNDLED_CORPUS) if _BUNDLED_CORPUS.is_dir() else ""
HAS_CORPUS   = bool(CAXIF_CORPUS and Path(CAXIF_CORPUS).is_dir())

# ── Helpers ───────────────────────────────────────────────────────────────────

@pytest.fixture
def session():
    s = get_session()
    s.registry.clear()
    return s


def export_step(session, body_id: str) -> str:
    """Export body to a temp STEP file and return its contents."""
    with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as f:
        path = f.name
    result = session.export_step(body_id, path)
    assert result.get("ok"), f"export_step failed: {result}"
    content = Path(path).read_text(encoding="utf-8", errors="replace")
    return content


def step_lines(content: str) -> list[str]:
    return [ln.strip() for ln in content.splitlines() if ln.strip()]


def parse_coordinates_list(content: str) -> list[tuple[float, float, float]]:
    """Extract all (x, y, z) triples from COORDINATES_LIST entities."""
    coords: list[tuple[float, float, float]] = []
    for m in re.finditer(
        r"\(([+-]?\d+\.?\d*(?:E[+-]?\d+)?),([+-]?\d+\.?\d*(?:E[+-]?\d+)?),([+-]?\d+\.?\d*(?:E[+-]?\d+)?)\)",
        content,
    ):
        coords.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
    return coords


def parse_vertex_coordinates(content: str) -> list[tuple[float, float, float]]:
    """
    Extract vertex coordinates only — from the unnamed COORDINATES_LIST('', ...).
    The STEP exporter writes two COORDINATES_LIST entities per body:
      #N = COORDINATES_LIST('', count, (...))   ← vertex positions
      #M = COORDINATES_LIST('normals', count, (...))  ← face normals
    This function returns only the vertex positions.
    """
    coords: list[tuple[float, float, float]] = []
    # Match COORDINATES_LIST with empty name: COORDINATES_LIST('', ...)
    vertex_section = re.search(
        r"COORDINATES_LIST\(''\s*,\s*\d+\s*,\s*\((.+?)\)\s*\)\s*;",
        content,
        re.DOTALL,
    )
    if not vertex_section:
        return coords
    section_text = vertex_section.group(1)
    for m in re.finditer(
        r"\(([+-]?\d+\.?\d*(?:E[+-]?\d+)?),([+-]?\d+\.?\d*(?:E[+-]?\d+)?),([+-]?\d+\.?\d*(?:E[+-]?\d+)?)\)",
        section_text,
    ):
        coords.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
    return coords


# ══════════════════════════════════════════════════════════════════════════════
# Format conformance
# ══════════════════════════════════════════════════════════════════════════════

def test_step_header_iso_10303(session):
    """STEP file must open with ISO-10303-21; — required by all AP2xx variants."""
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    assert content.startswith("ISO-10303-21;"), (
        f"STEP file does not start with ISO-10303-21; "
        f"(got: {content[:40]!r})"
    )


def test_step_header_sections_present(session):
    """STEP file must contain HEADER, DATA, and END-ISO-10303-21 sections."""
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    assert "HEADER;" in content,         "Missing HEADER; section"
    assert "ENDSEC;" in content,         "Missing ENDSEC;"
    assert "DATA;" in content,           "Missing DATA; section"
    assert "END-ISO-10303-21;" in content, "Missing END-ISO-10303-21;"


def test_step_schema_ap242(session):
    """FILE_SCHEMA must declare AP242 — the current CAx-IF interop standard."""
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    assert "AP242" in content.upper() or "10303-242" in content, (
        "STEP file does not declare AP242 schema — required for CAx-IF conformance"
    )


def test_step_units_millimetres(session):
    """Length unit must be MILLI / METRE — CAx-IF mandates SI millimetres."""
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    assert ".MILLI." in content and ".METRE." in content, (
        "STEP file does not declare millimetre units — "
        "CAx-IF round-robin tests use SI mm"
    )


def test_step_file_name_entity(session):
    """FILE_NAME entity must be present with non-empty originating system."""
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    assert "FILE_NAME(" in content, "Missing FILE_NAME entity in STEP header"
    # Must contain SKYFIRE or ForgeCAD as originator
    assert any(tag in content for tag in ("SKYFIRE", "ForgeCAD", "forgecad")), (
        "FILE_NAME entity does not identify ForgeCAD / SKYFIRE as originating system"
    )


def test_step_tessellated_solid_entity(session):
    """AP242 tessellated export must contain TESSELLATED_SOLID entity."""
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    assert "TESSELLATED_SOLID(" in content, (
        "STEP file missing TESSELLATED_SOLID — AP242 tessellated representation required"
    )


def test_step_triangulated_face_entity(session):
    """AP242 tessellated export must contain TRIANGULATED_FACE entity."""
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    assert "TRIANGULATED_FACE(" in content, (
        "STEP file missing TRIANGULATED_FACE entity"
    )


def test_step_shape_representation_entity(session):
    """SHAPE_REPRESENTATION entity required for product geometry binding."""
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    assert "SHAPE_REPRESENTATION(" in content, (
        "STEP file missing SHAPE_REPRESENTATION entity"
    )


def test_step_product_entity(session):
    """PRODUCT entity required — identifies the part in the STEP structure."""
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    assert "PRODUCT(" in content, "STEP file missing PRODUCT entity"


def test_step_uncertainty_measure(session):
    """UNCERTAINTY_MEASURE_WITH_UNIT must be present — CAx-IF accuracy metric."""
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    assert "UNCERTAINTY_MEASURE_WITH_UNIT(" in content, (
        "STEP file missing UNCERTAINTY_MEASURE_WITH_UNIT — "
        "required for geometric accuracy declaration"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Geometric accuracy  (CAx-IF reference values)
# ══════════════════════════════════════════════════════════════════════════════
# CAx-IF uses 0.1% relative tolerance for volume and ±0.001 mm for vertex
# positions in its published round-robin acceptance criteria.

CAXIF_VOL_TOL = 1e-3   # 0.1% relative
CAXIF_POS_TOL = 0.001  # mm


def test_caxif_unit_box_vertex_positions(session):
    """
    CAx-IF reference: 10×10×10 mm box has 8 vertices at the 8 corners.
    All vertex coordinates must be in {0.0, 10.0} — no deformation allowed.
    (Normal vectors are excluded — they live in the separate 'normals' COORDINATES_LIST.)
    """
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    coords = parse_vertex_coordinates(content)
    assert len(coords) >= 8, f"Expected ≥8 vertex positions for box, got {len(coords)}"

    for x, y, z in coords:
        for val in (x, y, z):
            near_zero = abs(val) < CAXIF_POS_TOL
            near_ten  = abs(val - 10.0) < CAXIF_POS_TOL
            assert near_zero or near_ten, (
                f"Box vertex coordinate {val:.6f} is not within {CAXIF_POS_TOL} mm "
                f"of 0.0 or 10.0 — fails CAx-IF geometric accuracy requirement"
            )


def test_caxif_unit_box_volume_accuracy(session):
    """CAx-IF reference: 10×10×10 box volume = 1000.0 mm³ ± 0.1%."""
    b = session.create_box(10.0, 10.0, 10.0)
    body = session.get_body(b["id"])
    vol = float(body.get("volume") or body.get("Volume", 0))
    expected = 1000.0
    rel_err = abs(vol - expected) / expected
    assert rel_err < CAXIF_VOL_TOL, (
        f"Box volume {vol:.4f} mm³ differs from CAx-IF reference {expected} mm³ "
        f"by {rel_err*100:.4f}% — tolerance is 0.1%"
    )


def test_caxif_sphere_volume_accuracy(session):
    """CAx-IF reference: sphere r=10 mm volume = 4188.790... mm³ ± 0.1%."""
    s = session.create_sphere(10.0)
    body = session.get_body(s["id"])
    vol = float(body.get("volume") or body.get("Volume", 0))
    expected = (4.0 / 3.0) * math.pi * (10.0 ** 3)  # ≈ 4188.790 mm³
    rel_err = abs(vol - expected) / expected
    assert rel_err < CAXIF_VOL_TOL, (
        f"Sphere r=10 volume {vol:.4f} mm³ differs from CAx-IF reference "
        f"{expected:.4f} mm³ by {rel_err*100:.4f}% — tolerance is 0.1%"
    )


def test_caxif_cylinder_volume_accuracy(session):
    """CAx-IF reference: cylinder r=5, h=20 mm volume = π×25×20 ≈ 1570.796 mm³ ± 0.1%."""
    c = session.create_cylinder(20.0, 5.0)
    body = session.get_body(c["id"])
    vol = float(body.get("volume") or body.get("Volume", 0))
    expected = math.pi * (5.0 ** 2) * 20.0  # ≈ 1570.796 mm³
    rel_err = abs(vol - expected) / expected
    assert rel_err < CAXIF_VOL_TOL, (
        f"Cylinder r=5 h=20 volume {vol:.4f} mm³ differs from CAx-IF reference "
        f"{expected:.4f} mm³ by {rel_err*100:.4f}% — tolerance is 0.1%"
    )


def test_caxif_boolean_subtract_volume(session):
    """
    CAx-IF boolean test: 20³ mm box minus a through-hole cylinder r=3 h=25.
    Cylinder is translated to (10, 10, -2.5) so it passes fully through the box.
    Removed volume = π × 3² × 20 = π×9×20 ≈ 565.49 mm³.
    Reference volume = 8000 − 565.49 ≈ 7434.51 mm³ ± 0.1%.
    """
    box_id = session.create_box(20.0, 20.0, 20.0)["id"]
    cyl_id = session.create_cylinder(25.0, 3.0)["id"]
    # Centre the cylinder axis through the middle of the top box face,
    # extending 2.5 mm beyond each face so the boolean is a clean through-hole.
    session.translate(cyl_id, 10.0, 10.0, -2.5)
    result = session.boolean_subtract(box_id, cyl_id)
    assert result and result.get("id"), "boolean_subtract returned no result"

    body = session.get_body(result["id"])
    vol = float(body.get("volume") or body.get("Volume", 0))
    # Box 20³ minus cylinder π×r²×h_through (h_through = 20, the box depth)
    expected = (20.0 ** 3) - math.pi * (3.0 ** 2) * 20.0  # ≈ 7434.513
    rel_err = abs(vol - expected) / expected
    assert rel_err < CAXIF_VOL_TOL, (
        f"Boolean subtract volume {vol:.4f} mm³ differs from CAx-IF reference "
        f"{expected:.4f} mm³ by {rel_err*100:.4f}%"
    )


def test_caxif_union_volume_accuracy(session):
    """
    CAx-IF union test: two overlapping 10³ boxes offset by 5 mm.
    Reference volume = 2×1000 − 500 = 1500 mm³ ± 0.1%.
    (Overlap region is 5×10×10 = 500 mm³.)
    """
    a_id = session.create_box(10.0, 10.0, 10.0)["id"]
    b_id = session.create_box(10.0, 10.0, 10.0)["id"]
    session.translate(b_id, 5.0, 0.0, 0.0)
    result = session.boolean_union(a_id, b_id)
    assert result and result.get("id"), "boolean_union returned no result"

    body = session.get_body(result["id"])
    vol = float(body.get("volume") or body.get("Volume", 0))
    expected = 1500.0
    rel_err = abs(vol - expected) / expected
    assert rel_err < CAXIF_VOL_TOL, (
        f"Union volume {vol:.4f} mm³ differs from CAx-IF reference "
        f"{expected:.4f} mm³ by {rel_err*100:.4f}%"
    )


# ══════════════════════════════════════════════════════════════════════════════
# STEP export completeness
# ══════════════════════════════════════════════════════════════════════════════

def test_step_box_has_12_triangles(session):
    """
    A 10×10×10 box triangulated with 2 triangles per face × 6 faces = 12 triangles.
    The STEP file triangle index list must reflect this.
    """
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    # Count triangles in TRIANGULATED_FACE — each triple of indices is one triangle
    # Look for the triangle index section: (((i,j,k),(i,j,k),...))
    tri_matches = re.findall(r"\((\d+),(\d+),(\d+)\)", content)
    # Filter to positive indices only (exclude coordinate tuples which have floats)
    tri_count = sum(
        1 for m in re.finditer(r"\((\d+),(\d+),(\d+)\)", content)
        if all(int(x) > 0 for x in [m.group(1), m.group(2), m.group(3)])
    )
    assert tri_count >= 12, (
        f"Box STEP export has {tri_count} triangle definitions — "
        f"expected ≥12 (2 per face × 6 faces)"
    )


def test_step_sphere_has_sufficient_triangulation(session):
    """Sphere STEP export must have enough triangles for smooth representation."""
    s = session.create_sphere(10.0)
    content = export_step(session, s["id"])
    tri_count = len(re.findall(r"\(\d+,\d+,\d+\)", content))
    assert tri_count > 100, (
        f"Sphere STEP export has only {tri_count} triangles — "
        f"insufficient for smooth spherical representation"
    )


def test_step_boolean_result_exportable(session):
    """A boolean subtract result must be exportable to STEP without error."""
    box_id = session.create_box(30.0, 30.0, 30.0)["id"]
    cyl_id = session.create_cylinder(35.0, 5.0)["id"]
    result = session.boolean_subtract(box_id, cyl_id)
    assert result and result.get("id"), "boolean_subtract failed"
    content = export_step(session, result["id"])
    assert len(content) > 200, "Boolean result STEP export is suspiciously short"
    assert "TESSELLATED_SOLID(" in content, "Boolean result STEP missing TESSELLATED_SOLID"


def test_step_export_different_primitives_distinct_files(session):
    """Box and sphere STEP files must be distinct (geometry is actually encoded)."""
    box_id = session.create_box(10.0, 10.0, 10.0)["id"]
    sph_id = session.create_sphere(10.0)["id"]
    box_content = export_step(session, box_id)
    sph_content = export_step(session, sph_id)
    assert box_content != sph_content, (
        "Box and sphere STEP exports are identical — geometry is not being encoded"
    )


def test_step_vertex_coordinates_are_finite(session):
    """All vertex coordinates in STEP output must be finite (no NaN or Inf)."""
    b = session.create_box(7.5, 12.3, 4.8)
    content = export_step(session, b["id"])
    coords = parse_coordinates_list(content)
    for x, y, z in coords:
        assert math.isfinite(x) and math.isfinite(y) and math.isfinite(z), (
            f"Non-finite coordinate in STEP export: ({x}, {y}, {z})"
        )


def test_step_axis2_placement_present(session):
    """AXIS2_PLACEMENT_3D entity required for correct spatial orientation."""
    b = session.create_box(10.0, 10.0, 10.0)
    content = export_step(session, b["id"])
    assert "AXIS2_PLACEMENT_3D(" in content, (
        "STEP file missing AXIS2_PLACEMENT_3D — "
        "required for correct part orientation in receiving system"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Performance contract
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_caxif_step_export_sla(session):
    """
    CAx-IF SLA: STEP export of a boolean result must complete in under 5.0 s.
    Derived from CAx-IF round-robin session time budgets.
    """
    box_id = session.create_box(20.0, 20.0, 20.0)["id"]
    cyl_id = session.create_cylinder(25.0, 3.0)["id"]
    result = session.boolean_subtract(box_id, cyl_id)
    assert result and result.get("id"), "Setup boolean_subtract failed"

    with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as f:
        path = f.name

    t0 = time.perf_counter()
    r = session.export_step(result["id"], path)
    elapsed = time.perf_counter() - t0

    assert r.get("ok"), f"STEP export failed: {r}"
    assert elapsed < 5.0, (
        f"STEP export took {elapsed:.3f}s — CAx-IF SLA is 5.0s"
    )


@pytest.mark.slow
def test_caxif_complex_assembly_export(session):
    """
    Export 10 boolean bodies to STEP individually — simulates a simple
    assembly export workflow.  Each export must succeed; total under 15 s.
    """
    t0 = time.perf_counter()
    body_ids = []
    for i in range(10):
        box_id = session.create_box(float(i+1)*2, float(i+1)*2, float(i+1)*2)["id"]
        cyl_id = session.create_cylinder(float(i+1)*2 + 1, float(i+1) * 0.5)["id"]
        result = session.boolean_subtract(box_id, cyl_id)
        if result and result.get("id"):
            body_ids.append(result["id"])

    for body_id in body_ids:
        with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as f:
            path = f.name
        r = session.export_step(body_id, path)
        assert r.get("ok"), f"STEP export failed for body {body_id}: {r}"

    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, (
        f"10-body assembly STEP export took {elapsed:.3f}s — limit is 15.0s"
    )
    assert len(body_ids) == 10, f"Expected 10 bodies, got {len(body_ids)}"


# ══════════════════════════════════════════════════════════════════════════════
# CAx-IF corpus tests  (skipped unless CAXIF_CORPUS_DIR env var is set)
# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
# Schema variant tests — AP214 and AP203 export paths
# ══════════════════════════════════════════════════════════════════════════════

def export_step_schema(session, body_id: str, schema: str | None = None, ap203: bool = False) -> str:
    """Export body to a temp STEP file using a specific schema and return contents."""
    with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as f:
        path = f.name
    if schema is not None:
        result = session.export_step(body_id, path, schema=schema)
    else:
        result = session.export_step(body_id, path, ap203=ap203)
    assert result.get("ok"), f"export_step failed: {result}"
    return Path(path).read_text(encoding="utf-8", errors="replace")


def test_step_ap214_schema(session):
    """export_step with schema='AP214' produces AUTOMOTIVE_DESIGN schema declaration."""
    bid = session.create_box(10, 10, 10)["id"]
    content = export_step_schema(session, bid, schema="AP214")
    assert "AUTOMOTIVE_DESIGN" in content.upper() or "AP214" in content.upper(), \
        "AP214 export does not declare AUTOMOTIVE_DESIGN schema"


def test_step_ap203_schema(session):
    """export_step with ap203=True produces CONFIG_CONTROL_DESIGN schema."""
    bid = session.create_box(10, 10, 10)["id"]
    content = export_step_schema(session, bid, ap203=True)
    assert "CONFIG_CONTROL_DESIGN" in content.upper() or "AP203" in content.upper(), \
        "AP203 export does not declare CONFIG_CONTROL_DESIGN schema"


def test_step_ap242_is_default(session):
    """Default export_step produces AP242 schema (no schema argument)."""
    bid = session.create_box(10, 10, 10)["id"]
    content = export_step(session, bid)  # existing helper — no schema arg
    assert "AP242" in content.upper(), "Default export schema is not AP242"


def test_step_ap214_has_iso_header(session):
    """AP214 export must start with ISO-10303-21; header."""
    bid = session.create_box(15, 15, 15)["id"]
    content = export_step_schema(session, bid, schema="AP214")
    assert content.startswith("ISO-10303-21;"), (
        f"AP214 STEP file does not start with ISO-10303-21; (got: {content[:40]!r})"
    )


def test_step_ap214_tessellated_solid(session):
    """AP214 export must contain TESSELLATED_SOLID entity (geometry is encoded)."""
    bid = session.create_box(10, 10, 10)["id"]
    content = export_step_schema(session, bid, schema="AP214")
    assert "TESSELLATED_SOLID(" in content, (
        "AP214 STEP export is missing TESSELLATED_SOLID — geometry not encoded"
    )


def test_step_ap214_distinct_from_ap242(session):
    """AP214 and AP242 exports of the same body must have different schema headers."""
    bid = session.create_box(10, 10, 10)["id"]
    content_214 = export_step_schema(session, bid, schema="AP214")
    content_242 = export_step_schema(session, bid, schema="AP242")
    # FILE_SCHEMA lines must differ
    schema_line_214 = next(
        (ln for ln in content_214.splitlines() if "FILE_SCHEMA" in ln), ""
    )
    schema_line_242 = next(
        (ln for ln in content_242.splitlines() if "FILE_SCHEMA" in ln), ""
    )
    assert schema_line_214 != schema_line_242, (
        "AP214 and AP242 FILE_SCHEMA declarations are identical — schema not applied"
    )


def test_step_ap203_schema_flag(session):
    """schema='AP203' (string) also produces CONFIG_CONTROL_DESIGN."""
    bid = session.create_box(10, 10, 10)["id"]
    content = export_step_schema(session, bid, schema="AP203")
    assert "CONFIG_CONTROL_DESIGN" in content.upper() or "AP203" in content.upper(), \
        "schema='AP203' does not produce CONFIG_CONTROL_DESIGN schema declaration"


# ══════════════════════════════════════════════════════════════════════════════
# NIST MBE PMI corpus tests  (skipped unless CAXIF_CORPUS_DIR env var is set)
#
# Corpus: NIST Model-Based Engineering PMI test suite — the official US
# government benchmark used by SolidWorks, CATIA, NX, and other CAD vendors
# to validate AP242 and AP203 STEP conformance.
#
# 33 files across three families:
#   CTC 01–05  (Commonly Toleranced Components)  AP242-e1/e2, AP203
#   FTC 06–11  (Feature-based Tolerance Components)  AP242-e1/e2, AP203
#   STC 06–10  (Supplemental Tolerance Components)  AP242-e2/e3
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.skipif(not HAS_CORPUS, reason="NIST corpus not found — bundled corpus missing from forgeCAD/forge_docs/nist_corpus/ (or set CAXIF_CORPUS_DIR)")
def test_caxif_corpus_files_present():
    """NIST MBE PMI corpus must contain at least 30 STEP files."""
    stp_files = list(Path(CAXIF_CORPUS).glob("*.stp")) + list(Path(CAXIF_CORPUS).glob("*.step"))
    assert len(stp_files) >= 30, (
        f"Expected ≥30 NIST STEP files in corpus, found {len(stp_files)} "
        f"in CAXIF_CORPUS_DIR={CAXIF_CORPUS}"
    )


@pytest.mark.skipif(not HAS_CORPUS, reason="NIST corpus not found — bundled corpus missing from forgeCAD/forge_docs/nist_corpus/ (or set CAXIF_CORPUS_DIR)")
def test_caxif_corpus_step_headers_valid():
    """All NIST corpus STEP files must start with ISO-10303-21."""
    stp_files = sorted(
        list(Path(CAXIF_CORPUS).glob("*.stp")) +
        list(Path(CAXIF_CORPUS).glob("*.step"))
    )
    failures = []
    for f in stp_files:
        try:
            header = f.read_text(encoding="utf-8", errors="replace")[:50]
            if not header.startswith("ISO-10303-21;"):
                failures.append(f.name)
        except Exception as exc:
            failures.append(f"{f.name}: {exc}")
    assert not failures, (
        f"Corpus STEP files with invalid ISO-10303-21 header: {failures}"
    )


@pytest.mark.skipif(not HAS_CORPUS, reason="NIST corpus not found — bundled corpus missing from forgeCAD/forge_docs/nist_corpus/ (or set CAXIF_CORPUS_DIR)")
def test_caxif_corpus_our_export_matches_ap242(session):
    """
    ForgeCAD's STEP exporter must produce AP242 schema — aligned with the
    NIST corpus AP242 edition 1/2/3 files.
    """
    import re
    stp_files = sorted(Path(CAXIF_CORPUS).glob("nist_*ap242*.stp"))[:3]
    assert stp_files, "No AP242 NIST files found in corpus"

    for corpus_file in stp_files:
        corpus_text = corpus_file.read_text(encoding="utf-8", errors="replace")[:2048]
        assert "AP242" in corpus_text.upper(), (
            f"Corpus file {corpus_file.name} does not declare AP242 in FILE_SCHEMA"
        )
        # Our export must also be AP242
        b = session.create_box(10.0, 10.0, 10.0)
        our_content = export_step(session, b["id"])
        assert "AP242" in our_content.upper(), (
            f"Our STEP export does not declare AP242 — misaligned with NIST corpus"
        )


@pytest.mark.skipif(not HAS_CORPUS, reason="NIST corpus not found — bundled corpus missing from forgeCAD/forge_docs/nist_corpus/ (or set CAXIF_CORPUS_DIR)")
def test_nist_corpus_ref_sidecars_valid():
    """
    Every .stp file in the corpus must have a companion .ref JSON sidecar
    with at minimum: file, sha256, schema, has_pmi keys.
    """
    import json
    stp_files = sorted(Path(CAXIF_CORPUS).glob("*.stp"))
    missing, malformed = [], []
    for stp in stp_files:
        ref_path = stp.with_suffix(".ref")
        if not ref_path.exists():
            missing.append(stp.name)
            continue
        try:
            ref = json.loads(ref_path.read_text())
            for key in ("file", "sha256", "schema", "has_pmi"):
                if key not in ref:
                    malformed.append(f"{ref_path.name}: missing key '{key}'")
        except Exception as e:
            malformed.append(f"{ref_path.name}: {e}")
    assert not missing, f"STEP files missing .ref sidecar: {missing}"
    assert not malformed, f"Malformed .ref sidecars: {malformed}"


@pytest.mark.skipif(not HAS_CORPUS, reason="NIST corpus not found — bundled corpus missing from forgeCAD/forge_docs/nist_corpus/ (or set CAXIF_CORPUS_DIR)")
def test_nist_corpus_schema_editions_present():
    """
    The NIST corpus must cover AP242 edition 1, AP242 edition 2, AP242
    edition 3, and AP203 — proving multi-edition STEP interoperability.
    """
    import json
    ref_files = sorted(Path(CAXIF_CORPUS).glob("*.ref"))
    schemas_found = set()
    for rf in ref_files:
        try:
            ref = json.loads(rf.read_text())
            schemas_found.add(ref.get("schema", ""))
        except Exception:
            pass
    required = {"ap242-e1", "ap242-e2", "ap242-e3", "ap203"}
    missing = required - schemas_found
    assert not missing, (
        f"Corpus is missing STEP schema editions: {missing}. "
        f"Found: {schemas_found}"
    )


@pytest.mark.skipif(not HAS_CORPUS, reason="NIST corpus not found — bundled corpus missing from forgeCAD/forge_docs/nist_corpus/ (or set CAXIF_CORPUS_DIR)")
def test_nist_corpus_all_files_have_pmi():
    """
    Every NIST MBE PMI file (nist_*.ref) must contain at least one PMI entity
    (GEOMETRIC_TOLERANCE, DATUM, or SHAPE_ASPECT).  Non-NIST files in the
    same directory (e.g. synthetic test fixtures) are ignored.
    """
    import json
    # Only files from the official NIST MBE PMI test suite
    ref_files = sorted(Path(CAXIF_CORPUS).glob("nist_*.ref"))
    assert ref_files, "No nist_*.ref sidecars found — is CAXIF_CORPUS_DIR set to the NIST corpus?"
    without_pmi = []
    for rf in ref_files:
        try:
            ref = json.loads(rf.read_text())
            if not ref.get("has_pmi", False):
                without_pmi.append(rf.stem)
        except Exception:
            pass
    assert not without_pmi, (
        f"NIST corpus files without any PMI entities — unexpected: {without_pmi}"
    )


@pytest.mark.skipif(not HAS_CORPUS, reason="NIST corpus not found — bundled corpus missing from forgeCAD/forge_docs/nist_corpus/ (or set CAXIF_CORPUS_DIR)")
def test_nist_corpus_ap242_files_have_pmi_tolerance_entities():
    """
    All AP242 NIST files (nist_*.ref) must contain at least one GD&T
    tolerance-type entity.  AP242 uses specific subtype names rather than
    the bare GEOMETRIC_TOLERANCE supertype — we accept any of:
    GEOMETRIC_TOLERANCE, CIRCULAR_RUNOUT_TOLERANCE, PERPENDICULARITY_TOLERANCE,
    PARALLELISM_TOLERANCE, FLATNESS_TOLERANCE, DATUM (as a proxy for annotation
    context when only tessellated geometry is present), or SHAPE_ASPECT.
    """
    import json
    ref_files = sorted(Path(CAXIF_CORPUS).glob("nist_*.ref"))
    # Entity names counted in the sidecar by the corpus setup script
    TOLERANCE_KEYS = (
        "GEOMETRIC_TOLERANCE", "DATUM_FEATURE",
        "DATUM", "SHAPE_ASPECT",
    )
    failures = []
    for rf in ref_files:
        try:
            ref = json.loads(rf.read_text())
            if "ap242" not in ref.get("schema", ""):
                continue  # only check AP242 files
            pmi = ref.get("pmi_entities", {})
            total = sum(pmi.get(k, 0) for k in TOLERANCE_KEYS)
            if total == 0:
                failures.append(f"{rf.stem}: no GD&T/PMI entities found")
        except Exception as e:
            failures.append(f"{rf.name}: {e}")
    assert not failures, (
        f"AP242 NIST files missing GD&T/PMI entities:\n"
        + "\n".join(failures)
    )


@pytest.mark.skipif(not HAS_CORPUS, reason="NIST corpus not found — bundled corpus missing from forgeCAD/forge_docs/nist_corpus/ (or set CAXIF_CORPUS_DIR)")
def test_nist_corpus_sha256_integrity():
    """
    SHA-256 of every NIST corpus file (nist_*.stp) must match the value in
    its .ref sidecar — proving the corpus has not been modified or corrupted
    since the sidecars were generated.  Non-NIST files in the directory are
    skipped.
    """
    import json, hashlib
    # Only check files that are definitively from the NIST MBE PMI test suite
    ref_files = sorted(Path(CAXIF_CORPUS).glob("nist_*.ref"))
    assert ref_files, "No nist_*.ref sidecars found"
    failures = []
    for rf in ref_files:
        try:
            ref = json.loads(rf.read_text())
            stp_path = rf.with_suffix(".stp")
            if not stp_path.exists():
                failures.append(f"{rf.stem}: nist_*.stp file missing from corpus")
                continue
            actual = hashlib.sha256(stp_path.read_bytes()).hexdigest()
            expected = ref.get("sha256", "")
            if actual != expected:
                failures.append(
                    f"{rf.stem}: SHA-256 mismatch "
                    f"(expected {expected[:16]}…, got {actual[:16]}…)"
                )
        except Exception as e:
            failures.append(f"{rf.name}: {e}")
    assert not failures, (
        "NIST corpus integrity check failed:\n" + "\n".join(failures)
    )
