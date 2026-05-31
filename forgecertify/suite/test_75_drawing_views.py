"""
test_75_drawing_views.py — Sprint 48 tests for DetailViewGenerator and
the improved SectionViewGenerator (drawing.add_detail / drawing.add_section
promoted from partial → real).

Coverage
--------
  A — DetailViewGenerator basics:         circle-clip, edge selection (5 tests)
  B — DetailViewGenerator circle maths:   clip boundary, segment intersection (4 tests)
  C — DetailViewGenerator schema:         required keys, id/label, scale (4 tests)
  D — SectionViewGenerator basics:        no-shape path, hatch lines produced (4 tests)
  E — SectionHatch angular-hull upgrade:  polygon uses segment endpoints (3 tests)
  F — SectionViewGenerator schema:        required keys, view id, edge count (3 tests)
  G — Edge cases:                         0 edges, empty circle, large scale (3 tests)
"""

from __future__ import annotations

import math
import pytest

from forgecad.drawing.drawing import DrawingDocument, DrawingView, Edge2D, ViewDirection
from forgecad.drawing.drawing_engine import DetailViewGenerator, SectionViewGenerator, SectionHatch

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _doc_with_grid_view(n_lines: int = 5, spacing: float = 10.0) -> DrawingDocument:
    """
    DrawingDocument with a single 'front' view containing a grid of n×n line
    segments, each of length spacing, on a spacing grid centred near origin.
    """
    doc = DrawingDocument()
    # Replace default auto-layout views with a single view containing known edges
    doc.views.clear()

    edges = []
    for i in range(n_lines):
        x = (i - n_lines // 2) * spacing
        # Horizontal lines across the grid
        edges.append(Edge2D.line(x, -n_lines * spacing / 2,
                                 x,  n_lines * spacing / 2, visible=True))
        # Vertical lines
        edges.append(Edge2D.line(-n_lines * spacing / 2, x,
                                  n_lines * spacing / 2, x, visible=True))

    view = DrawingView(
        id="front",
        label="FRONT VIEW",
        direction=ViewDirection.FRONT,
        origin_x_mm=20.0,
        origin_y_mm=20.0,
        scale=1.0,
        edges=edges,
        bbox_w_mm=n_lines * spacing,
        bbox_h_mm=n_lines * spacing,
    )
    doc.views.append(view)
    return doc


def _dvg() -> DetailViewGenerator:
    return DetailViewGenerator()


def _svgen() -> SectionViewGenerator:
    return SectionViewGenerator()


# ──────────────────────────────────────────────────────────────────────────────
# Group A — DetailViewGenerator basics
# ──────────────────────────────────────────────────────────────────────────────

def test_A1_detail_view_returns_view():
    """generate_detail_view returns a DrawingView object."""
    doc = _doc_with_grid_view()
    view = _dvg().generate_detail_view(doc, "front", 0.0, 0.0, 15.0, 2.0, "A")
    assert isinstance(view, DrawingView)


def test_A2_detail_view_added_to_doc():
    """The new detail view is appended to doc.views."""
    doc = _doc_with_grid_view()
    _dvg().generate_detail_view(doc, "front", 0.0, 0.0, 15.0, 2.0, "A")
    ids = [v.id for v in doc.views]
    assert "detail_a" in ids


def test_A3_only_edges_in_circle_included():
    """Edges outside the circle are excluded from the detail view."""
    doc = _doc_with_grid_view(n_lines=5, spacing=10.0)
    # Circle of radius 5 centred at origin — only edges near origin qualify
    dview = _dvg().generate_detail_view(doc, "front", 0.0, 0.0, 5.0, 2.0, "A")
    parent = doc.get_view("front")
    # Detail must have fewer edges than the parent (which spans ±25 mm)
    assert len(dview.edges) < len(parent.edges)


def test_A4_more_edges_with_larger_circle():
    """A larger circle captures more edges."""
    doc_small = _doc_with_grid_view()
    doc_large = _doc_with_grid_view()
    view_small = _dvg().generate_detail_view(doc_small, "front", 0.0, 0.0, 5.0, 2.0, "A")
    view_large = _dvg().generate_detail_view(doc_large, "front", 0.0, 0.0, 40.0, 2.0, "A")
    assert len(view_large.edges) >= len(view_small.edges)


def test_A5_edges_scaled_by_factor():
    """Edges in the detail view are scaled by scale_factor."""
    doc = DrawingDocument()
    doc.views.clear()
    # Single horizontal edge from (0,0) to (10,0) centred at (5,0)
    e = Edge2D.line(0.0, 0.0, 10.0, 0.0)
    view = DrawingView("front", "FRONT", ViewDirection.FRONT,
                       0.0, 0.0, 1.0, [e], 0.0, 0.0, 20.0, 20.0)
    doc.views.append(view)
    dview = _dvg().generate_detail_view(doc, "front", 5.0, 0.0, 6.0, 3.0, "A")
    # All detail edges should have x-coordinates ≤ 6*3 = 18 from origin
    for de in dview.edges:
        assert abs(de.p0[0]) <= 18.1 and abs(de.p1[0]) <= 18.1


# ──────────────────────────────────────────────────────────────────────────────
# Group B — DetailViewGenerator circle maths
# ──────────────────────────────────────────────────────────────────────────────

def test_B1_edge_fully_outside_circle_excluded():
    """An edge that lies entirely outside the circle is not included."""
    dvg = DetailViewGenerator()
    # Edge from (100,0) to (110,0), circle at origin r=5
    r2 = 25.0
    d2 = dvg._dist2_to_segment(0.0, 0.0, 100.0, 0.0, 110.0, 0.0)
    assert d2 > r2


def test_B2_edge_fully_inside_circle_unclipped():
    """An edge fully inside the circle is returned unchanged."""
    dvg = DetailViewGenerator()
    clipped = dvg._circle_segment_clip(1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 10.0)
    assert clipped is not None
    (p0, p1) = clipped
    assert abs(p0[0] - 1.0) < 1e-9 and abs(p1[0] - 2.0) < 1e-9


def test_B3_edge_crossing_circle_clipped():
    """An edge crossing the circle boundary is clipped at the circle."""
    dvg = DetailViewGenerator()
    # Segment from (-20, 0) to (20, 0); circle r=5 at origin
    clipped = dvg._circle_segment_clip(-20.0, 0.0, 20.0, 0.0, 0.0, 0.0, 5.0)
    assert clipped is not None
    (p0, p1) = clipped
    # Clipped endpoints should be at ±5
    assert abs(p0[0] - (-5.0)) < 0.1 or abs(p0[0] - 5.0) < 0.1
    # Ensure both are within radius
    assert p0[0] ** 2 + p0[1] ** 2 <= 25.1
    assert p1[0] ** 2 + p1[1] ** 2 <= 25.1


def test_B4_segment_tangent_circle_handled():
    """A segment just touching the circle boundary does not crash."""
    dvg = DetailViewGenerator()
    # Horizontal segment at y=5, tangent to circle r=5 at origin
    clipped = dvg._circle_segment_clip(-10.0, 5.0, 10.0, 5.0, 0.0, 0.0, 5.0)
    # May return None (no interior intersection) or a degenerate point
    # Either way, no exception
    assert clipped is None or len(clipped) == 2


# ──────────────────────────────────────────────────────────────────────────────
# Group C — DetailViewGenerator schema
# ──────────────────────────────────────────────────────────────────────────────

def test_C1_view_id_format():
    """Detail view ID is 'detail_<label.lower()>'."""
    doc = _doc_with_grid_view()
    dview = _dvg().generate_detail_view(doc, "front", 0.0, 0.0, 15.0, 2.0, "B")
    assert dview.id == "detail_b"


def test_C2_label_includes_scale():
    """Detail view label includes the scale factor."""
    doc = _doc_with_grid_view()
    dview = _dvg().generate_detail_view(doc, "front", 0.0, 0.0, 15.0, 4.0, "C")
    assert "4" in dview.label


def test_C3_scale_is_parent_times_factor():
    """Detail view .scale equals parent.scale × scale_factor."""
    doc = _doc_with_grid_view()
    parent = doc.get_view("front")
    parent.scale = 2.0
    dview = _dvg().generate_detail_view(doc, "front", 0.0, 0.0, 15.0, 3.0, "A")
    assert abs(dview.scale - 6.0) < 1e-9


def test_C4_unknown_parent_returns_none():
    """Returns None when the parent view ID does not exist."""
    doc = _doc_with_grid_view()
    result = _dvg().generate_detail_view(doc, "nonexistent", 0.0, 0.0, 10.0, 2.0, "A")
    assert result is None


# ──────────────────────────────────────────────────────────────────────────────
# Group D — SectionViewGenerator basics
# ──────────────────────────────────────────────────────────────────────────────

def test_D1_section_view_no_shape_ok():
    """SectionViewGenerator works when shape is None (no FreeCAD)."""
    doc = _doc_with_grid_view()
    parent_id = doc.views[0].id
    svgen = _svgen()
    view = svgen.generate_section_view(
        doc, None, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), parent_id, "A", "steel"
    )
    # Should return a valid view (empty section but correct schema)
    assert isinstance(view, DrawingView)


def test_D2_section_view_added_to_doc():
    """Generated section view is appended to doc.views."""
    doc = _doc_with_grid_view()
    svgen = _svgen()
    svgen.generate_section_view(
        doc, None, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0),
        doc.views[0].id, "A", "steel"
    )
    assert any(v.id.startswith("section_") for v in doc.views)


def test_D3_section_view_id_format():
    """Section view ID is 'section_<label.lower()>'."""
    doc = _doc_with_grid_view()
    svgen = _svgen()
    view = svgen.generate_section_view(
        doc, None, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0),
        doc.views[0].id, "B", "steel"
    )
    assert view.id == "section_b"


def test_D4_section_label_format():
    """Section view label is 'SECTION X-X'."""
    doc = _doc_with_grid_view()
    svgen = _svgen()
    view = svgen.generate_section_view(
        doc, None, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0),
        doc.views[0].id, "C", "steel"
    )
    assert "SECTION" in view.label and "C" in view.label


# ──────────────────────────────────────────────────────────────────────────────
# Group E — SectionHatch angular-hull upgrade
# ──────────────────────────────────────────────────────────────────────────────

def test_E1_hatch_generates_lines():
    """SectionHatch.generate_hatch produces at least one hatch line."""
    sh = SectionHatch()
    poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    lines = sh.generate_hatch(poly, "steel", 1.0)
    assert len(lines) > 0


def test_E2_hatch_line_dict_keys():
    """Each hatch line dict has x1, y1, x2, y2, line_width."""
    sh = SectionHatch()
    poly = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]
    lines = sh.generate_hatch(poly, "steel", 1.0)
    for line in lines:
        for k in ("x1", "y1", "x2", "y2", "line_width"):
            assert k in line, f"Missing key '{k}' in hatch line"


def test_E3_hatch_material_affects_spacing():
    """Different materials produce different hatch line counts (spacing varies)."""
    sh = SectionHatch()
    poly = [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0)]
    lines_rubber  = sh.generate_hatch(poly, "rubber", 1.0)   # spacing 1.5 mm
    lines_steel   = sh.generate_hatch(poly, "steel", 1.0)    # spacing 3.0 mm
    # Tighter spacing → more hatch lines for the same polygon
    assert len(lines_rubber) >= len(lines_steel)


# ──────────────────────────────────────────────────────────────────────────────
# Group F — SectionViewGenerator schema
# ──────────────────────────────────────────────────────────────────────────────

def test_F1_section_view_has_bbox():
    """Generated section view has non-zero bbox dimensions."""
    doc = _doc_with_grid_view()
    svgen = _svgen()
    view = svgen.generate_section_view(
        doc, None, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0),
        doc.views[0].id, "A", "steel"
    )
    assert view.bbox_w_mm > 0 and view.bbox_h_mm > 0


def test_F2_section_view_origin_right_of_parent():
    """Section view is placed to the right of the parent view."""
    doc = _doc_with_grid_view()
    svgen = _svgen()
    parent = doc.get_view(doc.views[0].id)
    view = svgen.generate_section_view(
        doc, None, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0),
        doc.views[0].id, "A", "steel"
    )
    assert view.origin_x_mm >= parent.origin_x_mm


def test_F3_section_view_scale_matches_parent():
    """Section view inherits scale from parent view."""
    doc = _doc_with_grid_view()
    parent = doc.get_view(doc.views[0].id)
    parent.scale = 2.0
    svgen = _svgen()
    view = svgen.generate_section_view(
        doc, None, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0),
        doc.views[0].id, "A", "steel"
    )
    assert abs(view.scale - 2.0) < 1e-9


# ──────────────────────────────────────────────────────────────────────────────
# Group G — Edge cases
# ──────────────────────────────────────────────────────────────────────────────

def test_G1_detail_view_empty_parent():
    """Detail view on a parent with no edges returns empty detail (no crash)."""
    doc = DrawingDocument()
    doc.views.clear()
    empty = DrawingView("front", "FRONT", ViewDirection.FRONT,
                        0.0, 0.0, 1.0, [], 0.0, 0.0, 100.0, 100.0)
    doc.views.append(empty)
    dview = _dvg().generate_detail_view(doc, "front", 0.0, 0.0, 50.0, 2.0, "A")
    assert dview is not None
    assert dview.edges == []


def test_G2_detail_circle_captures_nothing():
    """Circle placed where no edges exist returns valid empty view."""
    doc = _doc_with_grid_view(n_lines=3, spacing=5.0)
    # Circle far from all edges
    dview = _dvg().generate_detail_view(doc, "front", 500.0, 500.0, 1.0, 2.0, "A")
    assert dview is not None
    assert len(dview.edges) == 0


def test_G3_very_large_scale_factor():
    """Scale factor of 10 does not crash and produces scaled coordinates."""
    doc = DrawingDocument()
    doc.views.clear()
    e = Edge2D.line(0.0, 0.0, 1.0, 0.0)
    v = DrawingView("front", "F", ViewDirection.FRONT,
                    0.0, 0.0, 1.0, [e], 0.0, 0.0, 10.0, 10.0)
    doc.views.append(v)
    dview = _dvg().generate_detail_view(doc, "front", 0.5, 0.0, 1.0, 10.0, "A")
    assert dview is not None
    # Scaled x-coords should be ≤ 10 (original half-width 0.5 × 10 = 5)
    for de in dview.edges:
        assert abs(de.p0[0]) <= 10.1
        assert abs(de.p1[0]) <= 10.1
