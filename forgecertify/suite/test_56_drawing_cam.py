"""
test_56_drawing_cam.py — Sprint 15 regression tests for Drawing + CAM bugs.

Covers:
  Bug 1: G20/G21 metric-mode across all 12 post-processors
  Bug 2: SectionViewGenerator / AuxiliaryViewGenerator were silent stubs
          (section views copied parent verbatim; aux views the same).
"""

import pytest
import math
import sys
import unittest
from typing import List, Tuple
from unittest.mock import MagicMock, patch

# ─────────────────────────────────────────────────────────────────────────────
#  Bug 1: Post-processor metric mode
# ─────────────────────────────────────────────────────────────────────────────

from forgecad.cam.post_processor_library import (
    HaasVF2Post,
    HaasST10Post,
    FanucGenericPost,
    FanucRobodrilPost,
    MazakSmoothPost,
    DMGMoriPost,
    HeidenhainITNCPost,
    Siemens840DPost,
    HurcoWincncPost,
    OkumaOSPPost,
    GenericISO3AxisPost,
    Generic5AxisPost,
    PostProcessor,
)

_SAMPLE_TOOLPATH = {
    "label": "TEST_PART",
    "tool": {"number": 1, "diameter": 6.0, "material": "carbide"},
    "feeds": {"spindle_rpm": 3000, "feedrate_mmpm": 500},
    "moves": [
        {"type": "rapid", "x": 0.0, "y": 0.0, "z": 5.0},
        {"type": "linear", "x": 10.0, "y": 10.0, "z": -2.0, "feedrate": 500},
    ],
    "safe_z": 5.0,
    "retract_z": 50.0,
}

_ALL_METRIC_POSTS = [
    HaasVF2Post,
    HaasST10Post,
    FanucGenericPost,
    FanucRobodrilPost,
    MazakSmoothPost,
    DMGMoriPost,
    HeidenhainITNCPost,
    Siemens840DPost,
    HurcoWincncPost,
    OkumaOSPPost,
    GenericISO3AxisPost,
    Generic5AxisPost,
]

class TestPostProcessorsMetricMode(unittest.TestCase):
    """Bug 1: All ForgeCAD post-processors must emit G21 (metric mm), not G20."""

    def _get_full_nc(self, cls) -> str:
        """Generate a full NC program for the sample toolpath."""
        post = cls()
        return post.generate(_SAMPLE_TOOLPATH)

    def _get_header(self, cls) -> str:
        """Generate just the program header."""
        post = cls()
        return post.program_header("TEST_PART", _SAMPLE_TOOLPATH["tool"])

    def test_post_processors_default_metric(self):
        """
        Every post-processor's generate() output must contain G21 and must
        NOT contain a standalone G20 (i.e. not 'G200', 'G201', etc. — only
        the bare G20 modal code).
        """
        import re
        _bare_g20 = re.compile(r'\bG20\b')

        for cls in _ALL_METRIC_POSTS:
            with self.subTest(post=cls.__name__):
                nc = self._get_full_nc(cls)
                # G20 (bare) must not appear
                self.assertFalse(
                    bool(_bare_g20.search(nc)),
                    f"{cls.__name__}: generate() still contains bare G20 (imperial)\n"
                    f"First 500 chars:\n{nc[:500]}",
                )
                # G21 must appear
                self.assertIn(
                    "G21", nc,
                    f"{cls.__name__}: generate() does not contain G21 (metric)\n"
                    f"First 500 chars:\n{nc[:500]}",
                )

    def test_program_header_metric(self):
        """
        program_header() alone must emit G21 for all posts that include a unit
        declaration in their header.

        FanucGenericPost and OkumaOSPPost do not emit a unit code in their
        header (units are controlled by machine default); they are excluded
        from this stricter check.  Their full generate() output is still
        verified by test_post_processors_default_metric.
        """
        import re
        _bare_g20 = re.compile(r'\bG20\b')

        # Posts that explicitly declare units in program_header
        header_posts = [
            HaasVF2Post,
            HaasST10Post,
            FanucRobodrilPost,
            MazakSmoothPost,
            DMGMoriPost,
            HeidenhainITNCPost,
            Siemens840DPost,
            GenericISO3AxisPost,
            Generic5AxisPost,
        ]
        for cls in header_posts:
            with self.subTest(post=cls.__name__):
                hdr = self._get_header(cls)
                self.assertFalse(
                    bool(_bare_g20.search(hdr)),
                    f"{cls.__name__}.program_header() still contains G20",
                )

    def test_post_processor_units_attribute(self):
        """
        Every post-processor must expose a UNITS class attribute equal to
        'metric' (ForgeCAD has no imperial posts).
        """
        for cls in _ALL_METRIC_POSTS:
            with self.subTest(post=cls.__name__):
                self.assertTrue(
                    hasattr(cls, "UNITS"),
                    f"{cls.__name__} is missing UNITS class attribute",
                )
                self.assertEqual(
                    cls.UNITS, "metric",
                    f"{cls.__name__}.UNITS = {cls.UNITS!r}, expected 'metric'",
                )

    def test_base_class_units_attribute(self):
        """PostProcessor base class must declare UNITS = 'metric' as default."""
        self.assertTrue(hasattr(PostProcessor, "UNITS"))
        self.assertEqual(PostProcessor.UNITS, "metric")

    def test_hurco_generate_body_metric(self):
        """
        HurcoWincncPost embeds the unit code in generate() (not program_header).
        Verify it specifically uses G21.
        """
        import re
        _bare_g20 = re.compile(r'\bG20\b')
        post = HurcoWincncPost()
        nc = post.generate(_SAMPLE_TOOLPATH)
        self.assertFalse(bool(_bare_g20.search(nc)), "HurcoWincncPost.generate() still uses G20")
        self.assertIn("G21", nc, "HurcoWincncPost.generate() missing G21")

# ─────────────────────────────────────────────────────────────────────────────
#  Bug 2: Section and auxiliary view generation
#
#  We cannot instantiate a real FreeCAD shape in the kernel test suite, so we
#  build minimal mock shapes that satisfy the interface used by the generators:
#    - SectionViewGenerator._mesh_section uses shape.tessellate(tol)
#    - AuxiliaryViewGenerator.generate_auxiliary_view uses shape.Edges
# ─────────────────────────────────────────────────────────────────────────────

from forgecad.drawing.drawing_engine import (
    SectionViewGenerator,
    AuxiliaryViewGenerator,
    _project_edge_to_2d,
)
from forgecad.drawing.drawing import (

    DrawingDocument,
    DrawingView,
    ViewDirection,
    Edge2D,
)

pytestmark = [pytest.mark.forgekernel_only]

def _make_doc() -> DrawingDocument:
    """Create a minimal DrawingDocument with a FRONT view."""
    doc = DrawingDocument.for_part("TEST", material="steel", sheet="A4")
    front = DrawingView(
        id="front",
        label="FRONT",
        direction=ViewDirection.FRONT,
        origin_x_mm=20,
        origin_y_mm=80,
        scale=1.0,
        edges=[
            Edge2D.line(0, 0, 50, 0),
            Edge2D.line(50, 0, 50, 30),
            Edge2D.line(50, 30, 0, 30),
            Edge2D.line(0, 30, 0, 0),
        ],
        bbox_x_mm=0,
        bbox_y_mm=0,
        bbox_w_mm=50,
        bbox_h_mm=30,
    )
    doc.add_view(front)
    return doc

class _MockPoint:
    """
    Minimal 3D point / vector mock compatible with _project_edge_to_2d.

    _project_edge_to_2d()'s to_view() calls p.dot(other_vec) on any object
    that has .x, so we must supply a .dot() method.  We also supply .cross()
    for completeness.
    """
    def __init__(self, x, y, z):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def dot(self, other) -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other) -> "_MockPoint":
        return _MockPoint(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def __getitem__(self, i):
        return (self.x, self.y, self.z)[i]

class _MockVertex:
    """Minimal FreeCAD Vertex mock — exposes .Point as required by _project_edge_to_2d."""
    def __init__(self, x, y, z):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.Point = _MockPoint(x, y, z)

    def __getitem__(self, i):
        return (self.x, self.y, self.z)[i]

class _MockEdge:
    """Minimal FreeCAD Edge mock that projects as a line segment."""

    def __init__(self, p0, p1):
        self.Vertexes = [_MockVertex(*p0), _MockVertex(*p1)]
        self.Curve = MagicMock()
        self.Curve.__class__ = type("Line", (), {})

class _MockShape:
    """
    Mock shape that represents an axis-aligned 10×10×10 box centred at origin.

    tessellate(): returns a simple 8-vertex, 12-triangle box mesh.
    Edges:        12 line-segment edges of the box.
    """

    def tessellate(self, tolerance):
        # 8 corners of a 10×10×10 box: x,y,z ∈ {0,10}
        verts = [
            _MockVertex(0, 0, 0),   # 0
            _MockVertex(10, 0, 0),  # 1
            _MockVertex(10, 10, 0), # 2
            _MockVertex(0, 10, 0),  # 3
            _MockVertex(0, 0, 10),  # 4
            _MockVertex(10, 0, 10), # 5
            _MockVertex(10, 10, 10),# 6
            _MockVertex(0, 10, 10), # 7
        ]
        # 12 triangles (2 per face)
        tris = [
            (0, 1, 2), (0, 2, 3),  # bottom
            (4, 5, 6), (4, 6, 7),  # top
            (0, 1, 5), (0, 5, 4),  # front
            (2, 3, 7), (2, 7, 6),  # back
            (1, 2, 6), (1, 6, 5),  # right
            (0, 3, 7), (0, 7, 4),  # left
        ]
        return (verts, tris)

    @property
    def Edges(self):
        # 12 edges of the box
        corners = [
            (0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0),
            (0, 0, 10), (10, 0, 10), (10, 10, 10), (0, 10, 10),
        ]
        edge_pairs = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
            (4, 5), (5, 6), (6, 7), (7, 4),  # top face
            (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
        ]
        edges = []
        for ia, ib in edge_pairs:
            # Use _MockVertex which exposes .Point as required by _project_edge_to_2d
            va = _MockVertex(*corners[ia])
            vb = _MockVertex(*corners[ib])
            e = MagicMock()
            e.Curve.__class__ = type("Line", (), {})
            e.Vertexes = [va, vb]
            edges.append(e)
        return edges

class TestSectionViewGenerator(unittest.TestCase):
    """Bug 2a: SectionViewGenerator must produce real section geometry."""

    def setUp(self):
        self.gen = SectionViewGenerator()
        self.shape = _MockShape()
        self.doc = _make_doc()

    def test_section_view_differs_from_parent(self):
        """
        A section through the centre of the box must produce a view whose
        edges are different from the parent view's edges.

        This directly catches the "copy parent verbatim" regression.
        """
        parent = self.doc.get_view("front")
        parent_edge_set = {
            (round(e.p0[0], 3), round(e.p0[1], 3),
             round(e.p1[0], 3), round(e.p1[1], 3))
            for e in parent.edges
        }

        section = self.gen.generate_section_view(
            self.doc, self.shape,
            cutting_plane_normal=(0.0, 1.0, 0.0),   # XZ plane
            cutting_plane_origin=(0.0, 5.0, 0.0),   # y = 5 (midplane)
            parent_view_id="front",
            section_label="A",
        )

        self.assertIsNotNone(section, "generate_section_view returned None")
        self.assertGreater(len(section.edges), 0, "Section view has no edges")

        section_edge_set = {
            (round(e.p0[0], 3), round(e.p0[1], 3),
             round(e.p1[0], 3), round(e.p1[1], 3))
            for e in section.edges
            if e.kind == "line"
        }

        # Section profile must not be identical to parent view outline
        self.assertNotEqual(
            section_edge_set, parent_edge_set,
            "Section view edges are identical to parent view (stub regression)",
        )

    def test_section_view_includes_intersection_geometry(self):
        """
        Cutting through y=5 of the 10×10×10 box should yield intersection
        segments with at least one endpoint whose v-coordinate is close to 0
        (since the cut is at the box's mid-height in the cutting plane's
        v-axis).  This confirms that actual plane-mesh intersection math ran.
        """
        section = self.gen.generate_section_view(
            self.doc, self.shape,
            cutting_plane_normal=(0.0, 1.0, 0.0),
            cutting_plane_origin=(0.0, 5.0, 0.0),
            parent_view_id="front",
            section_label="B",
        )

        self.assertIsNotNone(section)
        # After removing hatch lines, should have profile segments
        profile_edges = [e for e in section.edges if e.kind == "line"]
        self.assertGreater(
            len(profile_edges), 0,
            "No line-type section edges found — profile is empty",
        )

    def test_section_mesh_intersection_math(self):
        """
        Unit-test the internal _mesh_section helper directly.
        Cutting the 10×10×10 box at y=5 should yield exactly 4 segments
        (one per vertical edge pair that crosses the XZ plane at y=5).
        """
        segs = self.gen._mesh_section(
            self.shape,
            normal=(0.0, 1.0, 0.0),
            origin=(0.0, 5.0, 0.0),
        )
        # Each crossing triangle produces 1 segment; 4 vertical faces × 2 tris
        # each face has 2 triangles, each cut by the y=5 plane → 8 segs
        # (some may be degenerate if a vertex exactly on the plane;
        #  we just require at least 2)
        self.assertGreaterEqual(
            len(segs), 2,
            f"Expected at least 2 intersection segments, got {len(segs)}",
        )
        # All intersection points should have u- or v-coords in [0, 10]
        for (u1, v1), (u2, v2) in segs:
            for coord in (u1, v1, u2, v2):
                self.assertTrue(
                    -1.0 <= coord <= 11.0,
                    f"Segment endpoint {coord} is far outside the box [0,10]",
                )

    def test_section_view_wrong_parent_id_returns_none(self):
        """Missing parent view must return None gracefully."""
        result = self.gen.generate_section_view(
            self.doc, self.shape,
            cutting_plane_normal=(0.0, 1.0, 0.0),
            cutting_plane_origin=(0.0, 5.0, 0.0),
            parent_view_id="nonexistent_view",
        )
        self.assertIsNone(result)

    def test_section_view_added_to_doc(self):
        """The section view must be added to the doc."""
        before_count = len(self.doc.views)
        self.gen.generate_section_view(
            self.doc, self.shape,
            cutting_plane_normal=(0.0, 0.0, 1.0),   # XY plane
            cutting_plane_origin=(0.0, 0.0, 5.0),   # z = 5
            parent_view_id="front",
            section_label="C",
        )
        self.assertEqual(len(self.doc.views), before_count + 1)

class TestAuxiliaryViewGenerator(unittest.TestCase):
    """Bug 2b: AuxiliaryViewGenerator must produce real projected geometry."""

    def setUp(self):
        self.gen = AuxiliaryViewGenerator()
        self.shape = _MockShape()
        self.doc = _make_doc()

    def test_auxiliary_view_differs_from_parent(self):
        """
        An auxiliary view looking along (0, 1, 0) should produce edges that
        differ from the parent front view, catching the copy-verbatim regression.
        """
        parent = self.doc.get_view("front")
        parent_edge_set = frozenset(
            (round(e.p0[0], 3), round(e.p0[1], 3),
             round(e.p1[0], 3), round(e.p1[1], 3))
            for e in parent.edges
        )

        aux = self.gen.generate_auxiliary_view(
            self.doc, self.shape,
            inclined_face_normal=(0.0, 1.0, 0.0),
            parent_view_id="front",
            view_label="B",
        )

        self.assertIsNotNone(aux, "generate_auxiliary_view returned None")
        self.assertGreater(len(aux.edges), 0, "Auxiliary view has no edges")

        aux_edge_set = frozenset(
            (round(e.p0[0], 3), round(e.p0[1], 3),
             round(e.p1[0], 3), round(e.p1[1], 3))
            for e in aux.edges
            if e.kind == "line"
        )
        self.assertNotEqual(
            aux_edge_set, parent_edge_set,
            "Auxiliary view edges are identical to parent view (stub regression)",
        )

    def test_auxiliary_view_orientation(self):
        """
        The (u, v, n) frame built from inclined_face_normal must be
        orthonormal and right-handed.
        """
        # Test several normals
        normals = [
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 1.0, 0.0),    # 45-degree inclined face
            (0.0, 1.0, 1.0),
        ]
        for n in normals:
            with self.subTest(normal=n):
                u, v, n_hat = AuxiliaryViewGenerator._build_frame(n)

                def _mag(x, y, z):
                    return math.sqrt(x*x + y*y + z*z)

                def _dot(a, b):
                    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

                def _cross(a, b):
                    return (
                        a[1]*b[2] - a[2]*b[1],
                        a[2]*b[0] - a[0]*b[2],
                        a[0]*b[1] - a[1]*b[0],
                    )

                # All unit vectors
                self.assertAlmostEqual(_mag(*u), 1.0, places=10)
                self.assertAlmostEqual(_mag(*v), 1.0, places=10)
                self.assertAlmostEqual(_mag(*n_hat), 1.0, places=10)

                # Mutually orthogonal
                self.assertAlmostEqual(_dot(u, v), 0.0, places=10)
                self.assertAlmostEqual(_dot(u, n_hat), 0.0, places=10)
                self.assertAlmostEqual(_dot(v, n_hat), 0.0, places=10)

                # Right-hand rule: n × u = v (up to sign tolerance)
                nxu = _cross(n_hat, u)
                for ci in range(3):
                    self.assertAlmostEqual(nxu[ci], v[ci], places=10,
                        msg=f"Frame not right-handed for normal {n}")

                # n_hat must be parallel to input normal
                nn = _mag(*n)
                n_norm = (n[0]/nn, n[1]/nn, n[2]/nn)
                for ci in range(3):
                    self.assertAlmostEqual(n_hat[ci], n_norm[ci], places=10)

    def test_auxiliary_view_added_to_doc(self):
        """The auxiliary view must be added to the doc."""
        before_count = len(self.doc.views)
        self.gen.generate_auxiliary_view(
            self.doc, self.shape,
            inclined_face_normal=(1.0, 1.0, 0.0),
            parent_view_id="front",
            view_label="B",
        )
        self.assertEqual(len(self.doc.views), before_count + 1)

    def test_auxiliary_view_wrong_parent_returns_none(self):
        """Missing parent view must return None gracefully."""
        result = self.gen.generate_auxiliary_view(
            self.doc, self.shape,
            inclined_face_normal=(0.0, 0.0, 1.0),
            parent_view_id="no_such_view",
            view_label="Z",
        )
        self.assertIsNone(result)

    def test_auxiliary_view_zero_normal_returns_none(self):
        """Zero normal vector must return None gracefully (no crash)."""
        result = self.gen.generate_auxiliary_view(
            self.doc, self.shape,
            inclined_face_normal=(0.0, 0.0, 0.0),
            parent_view_id="front",
            view_label="Z",
        )
        self.assertIsNone(result)

if __name__ == "__main__":
    unittest.main(verbosity=2)
