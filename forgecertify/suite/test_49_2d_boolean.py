"""
Tests for forge_kernel_2d_boolean.py
Covers: Vertex2D, Edge2D, Contour2D, Boolean2DResult, Robust2DBoolean,
        and the RPC handlers boolean2d_union / boolean2d_subtract / boolean2d_intersect.

Sprint 8 — new test file to fill parity-audit YELLOW gap.
"""

import math
import pytest

from forgecad.kernel.forge_kernel_2d_boolean import (
    Vertex2D,
    Edge2D,
    Contour2D,
    Boolean2DResult,
    Robust2DBoolean,
    boolean2d_union,
    boolean2d_subtract,
    boolean2d_intersect,
)

pytestmark = [pytest.mark.forgekernel_only]


# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------

AREA_TOL   = 1e-4   # absolute area tolerance (mm²-equivalent in 2-D)
LENGTH_TOL = 1e-9   # unit-length normals / distances


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_square(cx: float, cy: float, side: float) -> Contour2D:
    """Axis-aligned square centred at (cx, cy) with the given side length."""
    h = side / 2.0
    # Vertices in CCW order
    pts = [
        (cx - h, cy - h),
        (cx + h, cy - h),
        (cx + h, cy + h),
        (cx - h, cy + h),
    ]
    edges = []
    n = len(pts)
    for i in range(n):
        v0 = Vertex2D(pts[i][0], pts[i][1])
        v1 = Vertex2D(pts[(i + 1) % n][0], pts[(i + 1) % n][1])
        edges.append(Edge2D(v0, v1))
    return Contour2D(edges)


def make_disk(cx: float, cy: float, r: float, n_segments: int = 64) -> Contour2D:
    """Approximate disk (circle polygon) centred at (cx, cy) with radius r."""
    pts = []
    for k in range(n_segments):
        angle = 2.0 * math.pi * k / n_segments
        pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    edges = []
    n = len(pts)
    for i in range(n):
        v0 = Vertex2D(pts[i][0], pts[i][1])
        v1 = Vertex2D(pts[(i + 1) % n][0], pts[(i + 1) % n][1])
        edges.append(Edge2D(v0, v1))
    return Contour2D(edges)


def total_area(result: Boolean2DResult) -> float:
    """Sum area of all contours in a Boolean2DResult."""
    return sum(c.area for c in result.contours)


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def engine() -> Robust2DBoolean:
    """Single Robust2DBoolean instance shared across this module's tests."""
    return Robust2DBoolean(tolerance=1e-6, min_feature_size=1e-4)


# ---------------------------------------------------------------------------
# 1. Vertex2D / Edge2D / Contour2D — construction and property reads
# ---------------------------------------------------------------------------

class TestPrimitives:
    def test_vertex2d_construction(self):
        v = Vertex2D(1.5, -2.3)
        assert v.x == pytest.approx(1.5)
        assert v.y == pytest.approx(-2.3)

    def test_vertex2d_distance_to(self):
        v0 = Vertex2D(0.0, 0.0)
        v1 = Vertex2D(3.0, 4.0)
        assert v0.distance_to(v1) == pytest.approx(5.0, abs=LENGTH_TOL)

    def test_vertex2d_distance_to_self(self):
        v = Vertex2D(7.0, -3.0)
        assert v.distance_to(v) == pytest.approx(0.0, abs=LENGTH_TOL)

    def test_vertex2d_to_list(self):
        v = Vertex2D(2.0, 5.0)
        assert v.to_list() == [2.0, 5.0]

    def test_edge2d_construction_defaults(self):
        v0 = Vertex2D(0.0, 0.0)
        v1 = Vertex2D(1.0, 0.0)
        e = Edge2D(v0, v1)
        assert e.edge_type == "line"
        assert e.center is None
        assert e.radius is None

    def test_edge2d_arc_fields(self):
        v0 = Vertex2D(1.0, 0.0)
        v1 = Vertex2D(-1.0, 0.0)
        e = Edge2D(v0, v1, edge_type="arc", center=(0.0, 0.0), radius=1.0,
                   start_angle=0.0, end_angle=math.pi)
        assert e.edge_type == "arc"
        assert e.center == (0.0, 0.0)
        assert e.radius == pytest.approx(1.0)

    def test_contour2d_unit_square_area(self):
        sq = make_square(0.0, 0.0, 1.0)
        assert sq.area == pytest.approx(1.0, abs=AREA_TOL)

    def test_contour2d_unit_square_is_closed(self):
        sq = make_square(0.0, 0.0, 1.0)
        assert sq.is_closed is True

    def test_contour2d_unit_square_bbox(self):
        sq = make_square(0.0, 0.0, 1.0)
        xmin, ymin, xmax, ymax = sq.bbox
        assert xmin == pytest.approx(-0.5, abs=LENGTH_TOL)
        assert ymin == pytest.approx(-0.5, abs=LENGTH_TOL)
        assert xmax == pytest.approx(0.5, abs=LENGTH_TOL)
        assert ymax == pytest.approx(0.5, abs=LENGTH_TOL)

    def test_contour2d_too_few_edges_not_closed(self):
        v0 = Vertex2D(0.0, 0.0)
        v1 = Vertex2D(1.0, 0.0)
        v2 = Vertex2D(1.0, 1.0)
        # Only 2 edges — can't be closed
        c = Contour2D([Edge2D(v0, v1), Edge2D(v1, v2)])
        assert c.is_closed is False
        assert c.area == pytest.approx(0.0, abs=AREA_TOL)

    def test_contour2d_contains_point(self):
        sq = make_square(0.0, 0.0, 1.0)
        assert sq.contains_point(0.0, 0.0) is True
        assert sq.contains_point(0.4, 0.4) is True
        assert sq.contains_point(1.5, 0.0) is False

    def test_contour2d_reverse(self):
        sq = make_square(0.0, 0.0, 1.0)
        rev = sq.reverse()
        # Reversed contour area should be same magnitude
        assert rev.area == pytest.approx(sq.area, abs=AREA_TOL)
        assert rev.is_cw != sq.is_cw

    def test_contour2d_to_coordinate_list_length(self):
        sq = make_square(0.0, 0.0, 1.0)
        coords = sq.to_coordinate_list()
        assert len(coords) == 4  # one per edge

    def test_contour2d_disk_area(self):
        """Approximate disk area must be within 0.5% of π·r²."""
        r = 0.5
        disk = make_disk(0.0, 0.0, r, n_segments=256)
        expected = math.pi * r * r
        assert disk.area == pytest.approx(expected, rel=0.005)


# ---------------------------------------------------------------------------
# 2. Boolean2DResult — dataclass structure
# ---------------------------------------------------------------------------

class TestBoolean2DResult:
    def test_construction(self):
        sq = make_square(0.0, 0.0, 1.0)
        res = Boolean2DResult(contours=[sq], ok=True, operation="union")
        assert res.ok is True
        assert res.operation == "union"
        assert len(res.contours) == 1
        assert res.warnings == []

    def test_warnings_default_empty(self):
        res = Boolean2DResult(contours=[], ok=True, operation="test")
        assert isinstance(res.warnings, list)
        assert len(res.warnings) == 0

    def test_warnings_explicit(self):
        res = Boolean2DResult(contours=[], ok=False, operation="test",
                              warnings=["something went wrong"])
        assert "something went wrong" in res.warnings

    def test_ok_false(self):
        res = Boolean2DResult(contours=[], ok=False, operation="subtract")
        assert res.ok is False


# ---------------------------------------------------------------------------
# 3. Union of two overlapping unit squares offset by 0.5
#    Analytic area: 1.0 + 1.0 − 0.5×0.5 = 1.75
# ---------------------------------------------------------------------------

@pytest.mark.analytical
class TestUnionOverlapping:
    def test_union_area(self, engine):
        """Union area of two unit squares.

        Geometry: A = [−0.5, 0.5]×[−0.5, 0.5], B = [0.25, 1.25]×[−0.5, 0.5].
        Overlap region: x ∈ [0.25, 0.5], width = 0.25, height = 1.0 → overlap area = 0.25.
        Analytic union = 1.0 + 1.0 − 0.25 = 1.75.
        """
        a = make_square(0.0, 0.0, 1.0)    # [−0.5, 0.5] × [−0.5, 0.5]
        b = make_square(0.75, 0.0, 1.0)   # [0.25, 1.25] × [−0.5, 0.5]
        result = engine.union(a, b)
        assert result.ok is True
        assert total_area(result) == pytest.approx(1.75, abs=AREA_TOL)

    def test_union_single_connected_contour(self, engine):
        """Overlapping squares must produce exactly one output contour."""
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(0.75, 0.0, 1.0)
        result = engine.union(a, b)
        assert result.ok is True
        assert len(result.contours) == 1

    def test_union_half_overlap_area(self, engine):
        """Two unit squares offset by 0.5 in x: overlap = 0.5×1 = 0.5, union = 1.5."""
        a = make_square(0.0, 0.0, 1.0)   # [−0.5, 0.5] × [−0.5, 0.5]
        b = make_square(0.5, 0.0, 1.0)   # [0.0, 1.0] × [−0.5, 0.5]
        result = engine.union(a, b)
        assert result.ok is True
        assert total_area(result) == pytest.approx(1.5, abs=AREA_TOL)

    def test_union_operation_field(self, engine):
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(0.75, 0.0, 1.0)
        result = engine.union(a, b)
        assert result.operation == "union"


# ---------------------------------------------------------------------------
# 4. Subtract: unit square minus inscribed disk (r=0.3)
#    Analytic area: 1.0 − π·0.09 ≈ 0.7173
# ---------------------------------------------------------------------------

@pytest.mark.analytical
class TestSubtractDisk:
    # KERNEL BUG (forge_kernel_2d_boolean.py / forge_shapely_stub.py):
    # forge_shapely_stub.Polygon.difference() uses Sutherland-Hodgman with a
    # reversed-clip hack for complement, which fails when the tool polygon is
    # fully contained inside the subject polygon.  The stub returns an empty
    # Polygon (area=0) instead of the subject with a hole punched in it.
    # Observed: subtract(unit_square, disk_r0.3) → [] contours, area=0.
    # Expected: area ≈ 1 − π·0.09 ≈ 0.717.
    # This is a real kernel/stub bug — fix in forge_shapely_stub.difference().

    def test_subtract_area(self, engine):
        """Area after removing a disk from a unit square must be ≈ 1 − π·0.09."""
        sq = make_square(0.0, 0.0, 1.0)
        disk = make_disk(0.0, 0.0, 0.3, n_segments=256)
        result = engine.subtract(sq, disk)
        assert result.ok is True
        expected = 1.0 - math.pi * 0.09
        # Polygon approximation of circle: allow 0.5% relative error
        assert total_area(result) == pytest.approx(expected, rel=0.005)

    def test_subtract_result_non_empty(self, engine):
        sq = make_square(0.0, 0.0, 1.0)
        disk = make_disk(0.0, 0.0, 0.3, n_segments=64)
        result = engine.subtract(sq, disk)
        assert result.ok is True
        assert len(result.contours) > 0

    def test_subtract_operation_field(self, engine):
        sq = make_square(0.0, 0.0, 1.0)
        disk = make_disk(0.0, 0.0, 0.3, n_segments=64)
        result = engine.subtract(sq, disk)
        assert result.operation == "subtract"


# ---------------------------------------------------------------------------
# 5. Intersect of two overlapping unit squares offset by 0.5
#    Overlap region is 0.5 × 1.0 = 0.5
# ---------------------------------------------------------------------------

@pytest.mark.analytical
class TestIntersect:
    def test_intersect_area(self, engine):
        """Intersection of two unit squares offset by 0.5 in x must be 0.5."""
        a = make_square(0.0, 0.0, 1.0)   # x ∈ [−0.5, 0.5]
        b = make_square(0.5, 0.0, 1.0)   # x ∈ [0.0, 1.0]
        # Overlap: x ∈ [0.0, 0.5], y ∈ [−0.5, 0.5] → area = 0.5 × 1.0 = 0.5
        result = engine.intersect(a, b)
        assert result.ok is True
        assert total_area(result) == pytest.approx(0.5, abs=AREA_TOL)

    def test_intersect_single_contour(self, engine):
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(0.5, 0.0, 1.0)
        result = engine.intersect(a, b)
        assert len(result.contours) == 1

    def test_intersect_operation_field(self, engine):
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(0.5, 0.0, 1.0)
        result = engine.intersect(a, b)
        assert result.operation == "intersect"


# ---------------------------------------------------------------------------
# 6. Disjoint shapes — two non-overlapping squares
# ---------------------------------------------------------------------------

@pytest.mark.analytical
class TestDisjoint:
    def test_union_disjoint_gives_two_contours(self, engine):
        """Union of two non-overlapping squares must yield 2 separate contours."""
        a = make_square(0.0, 0.0, 1.0)   # x ∈ [−0.5, 0.5]
        b = make_square(5.0, 0.0, 1.0)   # x ∈ [4.5, 5.5] — far away
        result = engine.union(a, b)
        assert result.ok is True
        assert len(result.contours) == 2

    def test_union_disjoint_total_area(self, engine):
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(5.0, 0.0, 1.0)
        result = engine.union(a, b)
        assert total_area(result) == pytest.approx(2.0, abs=AREA_TOL)

    def test_intersect_disjoint_empty(self, engine):
        """Intersection of non-overlapping squares must be empty."""
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(5.0, 0.0, 1.0)
        result = engine.intersect(a, b)
        assert result.ok is True
        assert total_area(result) == pytest.approx(0.0, abs=AREA_TOL)

    def test_subtract_disjoint_unchanged(self, engine):
        """Subtracting a non-overlapping shape leaves area unchanged."""
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(5.0, 0.0, 1.0)
        result = engine.subtract(a, b)
        assert result.ok is True
        assert total_area(result) == pytest.approx(1.0, abs=AREA_TOL)


# ---------------------------------------------------------------------------
# 7. Identity operations: A ∪ A, A ∩ A, A − A
# ---------------------------------------------------------------------------

@pytest.mark.analytical
class TestIdentityOperations:
    def test_union_identity_area(self, engine):
        """A ∪ A must have the same area as A."""
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(0.0, 0.0, 1.0)
        result = engine.union(a, b)
        assert result.ok is True
        assert total_area(result) == pytest.approx(1.0, abs=AREA_TOL)

    def test_intersect_identity_area(self, engine):
        """A ∩ A must have the same area as A."""
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(0.0, 0.0, 1.0)
        result = engine.intersect(a, b)
        assert result.ok is True
        assert total_area(result) == pytest.approx(1.0, abs=AREA_TOL)

    def test_subtract_identity_empty(self, engine):
        """A − A must yield empty result (zero area)."""
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(0.0, 0.0, 1.0)
        result = engine.subtract(a, b)
        assert result.ok is True
        assert total_area(result) == pytest.approx(0.0, abs=AREA_TOL)


# ---------------------------------------------------------------------------
# 8. Empty / degenerate input handling
# ---------------------------------------------------------------------------

@pytest.mark.adversarial
class TestEmptyInput:
    def _make_empty_params(self) -> dict:
        """Points-format contour with zero vertices."""
        return {"points": []}

    def _make_square_params(self) -> dict:
        return {
            "points": [
                [-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]
            ]
        }

    def test_union_empty_a_does_not_crash(self, engine):
        """boolean2d_union with empty shape A must not raise an exception."""
        result = boolean2d_union(engine, {"a": self._make_empty_params(),
                                          "b": self._make_square_params()})
        # Must return a dict — either ok or a graceful error
        assert isinstance(result, dict)
        assert "ok" in result

    def test_union_empty_b_does_not_crash(self, engine):
        result = boolean2d_union(engine, {"a": self._make_square_params(),
                                          "b": self._make_empty_params()})
        assert isinstance(result, dict)
        assert "ok" in result

    def test_subtract_empty_tool_does_not_crash(self, engine):
        result = boolean2d_subtract(engine, {"a": self._make_square_params(),
                                              "b": self._make_empty_params()})
        assert isinstance(result, dict)
        assert "ok" in result

    def test_intersect_empty_does_not_crash(self, engine):
        result = boolean2d_intersect(engine, {"a": self._make_empty_params(),
                                               "b": self._make_square_params()})
        assert isinstance(result, dict)
        assert "ok" in result

    def test_union_missing_params_does_not_crash(self, engine):
        """Completely missing 'a' / 'b' keys must not raise — just return error dict."""
        result = boolean2d_union(engine, {})
        assert isinstance(result, dict)
        assert "ok" in result


# ---------------------------------------------------------------------------
# 9. Self-tangent / shared-edge degenerate case
#    Two unit squares sharing exactly one edge → union should be a 2×1 rectangle
# ---------------------------------------------------------------------------

@pytest.mark.adversarial
class TestSharedEdge:
    def test_shared_edge_union_area(self, engine):
        """Two squares sharing one full edge → union area = 2.0 (a 1×2 rect)."""
        # Square A: [0, 1] × [0, 1]
        # Square B: [1, 2] × [0, 1]  — share edge x=1
        pts_a = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        pts_b = [[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0]]

        def _contour_from_pts(pts):
            edges = []
            n = len(pts)
            for i in range(n):
                v0 = Vertex2D(pts[i][0], pts[i][1])
                v1 = Vertex2D(pts[(i + 1) % n][0], pts[(i + 1) % n][1])
                edges.append(Edge2D(v0, v1))
            return Contour2D(edges)

        a = _contour_from_pts(pts_a)
        b = _contour_from_pts(pts_b)
        result = engine.union(a, b)
        assert result.ok is True
        # Area must be 2.0 (no double counting of shared edge)
        assert total_area(result) == pytest.approx(2.0, abs=AREA_TOL)

    def test_shared_edge_union_single_contour(self, engine):
        """Sharing one full edge should still produce a single connected contour."""
        pts_a = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        pts_b = [[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0]]

        def _contour_from_pts(pts):
            edges = []
            n = len(pts)
            for i in range(n):
                v0 = Vertex2D(pts[i][0], pts[i][1])
                v1 = Vertex2D(pts[(i + 1) % n][0], pts[(i + 1) % n][1])
                edges.append(Edge2D(v0, v1))
            return Contour2D(edges)

        a = _contour_from_pts(pts_a)
        b = _contour_from_pts(pts_b)
        result = engine.union(a, b)
        assert len(result.contours) == 1


# ---------------------------------------------------------------------------
# 10. RPC handlers — dict input/output contract
# ---------------------------------------------------------------------------

class TestRPCHandlers:
    SQUARE_PARAMS = {
        "points": [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
    }
    OFFSET_PARAMS = {
        "points": [[0.0, -0.5], [1.0, -0.5], [1.0, 0.5], [0.0, 0.5]]
    }

    def test_union_returns_dict(self, engine):
        result = boolean2d_union(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert isinstance(result, dict)

    def test_union_ok_field(self, engine):
        result = boolean2d_union(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert result.get("ok") is True

    def test_union_operation_field(self, engine):
        result = boolean2d_union(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert result.get("operation") == "union"

    def test_union_contours_field(self, engine):
        result = boolean2d_union(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert "contours" in result
        assert isinstance(result["contours"], list)

    def test_union_contours_have_area(self, engine):
        result = boolean2d_union(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        for c in result["contours"]:
            assert "area" in c
            assert c["area"] >= 0.0

    def test_union_contours_have_points(self, engine):
        result = boolean2d_union(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        for c in result["contours"]:
            assert "points" in c

    def test_union_contours_have_bbox(self, engine):
        result = boolean2d_union(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        for c in result["contours"]:
            assert "bbox" in c
            assert len(c["bbox"]) == 4

    def test_union_warnings_field(self, engine):
        result = boolean2d_union(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert "warnings" in result
        assert isinstance(result["warnings"], list)

    def test_subtract_returns_dict(self, engine):
        result = boolean2d_subtract(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert isinstance(result, dict)

    def test_subtract_ok_field(self, engine):
        result = boolean2d_subtract(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert result.get("ok") is True

    def test_subtract_operation_field(self, engine):
        result = boolean2d_subtract(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert result.get("operation") == "subtract"

    def test_subtract_contours_field(self, engine):
        result = boolean2d_subtract(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert "contours" in result

    def test_intersect_returns_dict(self, engine):
        result = boolean2d_intersect(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert isinstance(result, dict)

    def test_intersect_ok_field(self, engine):
        result = boolean2d_intersect(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert result.get("ok") is True

    def test_intersect_operation_field(self, engine):
        result = boolean2d_intersect(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert result.get("operation") == "intersect"

    def test_intersect_contours_field(self, engine):
        result = boolean2d_intersect(engine, {"a": self.SQUARE_PARAMS, "b": self.OFFSET_PARAMS})
        assert "contours" in result

    def test_rpc_union_area_analytic(self, engine):
        """RPC union area: A=[−0.5,0.5]×[−0.5,0.5], B=[0.25,1.25]×[−0.5,0.5].
        Overlap = 0.25×1.0 = 0.25 → union = 1.75."""
        a_params = {"points": [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]}
        b_params = {"points": [[0.25, -0.5], [1.25, -0.5], [1.25, 0.5], [0.25, 0.5]]}
        result = boolean2d_union(engine, {"a": a_params, "b": b_params})
        total = sum(c["area"] for c in result.get("contours", []))
        assert total == pytest.approx(1.75, abs=AREA_TOL)

    def test_rpc_intersect_area_analytic(self, engine):
        """RPC intersect area for 0.5-offset squares must be ≈ 0.5."""
        a_params = {"points": [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]}
        b_params = {"points": [[0.0, -0.5], [1.0, -0.5], [1.0, 0.5], [0.0, 0.5]]}
        result = boolean2d_intersect(engine, {"a": a_params, "b": b_params})
        total = sum(c["area"] for c in result.get("contours", []))
        assert total == pytest.approx(0.5, abs=AREA_TOL)


# ---------------------------------------------------------------------------
# 11. find_intersections helper
# ---------------------------------------------------------------------------

class TestFindIntersections:
    def test_overlapping_squares_have_intersections(self, engine):
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(0.5, 0.0, 1.0)
        pts = engine.find_intersections(a, b)
        assert isinstance(pts, list)
        assert len(pts) >= 2  # at least 2 crossing points for this overlap

    def test_disjoint_squares_no_intersections(self, engine):
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(5.0, 0.0, 1.0)
        pts = engine.find_intersections(a, b)
        assert pts == []

    def test_intersection_point_fields(self, engine):
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(0.5, 0.0, 1.0)
        pts = engine.find_intersections(a, b)
        assert len(pts) > 0
        for pt in pts:
            assert "x" in pt
            assert "y" in pt


# ---------------------------------------------------------------------------
# 12. offset_contour
# ---------------------------------------------------------------------------

class TestOffsetContour:
    def test_positive_offset_increases_area(self, engine):
        sq = make_square(0.0, 0.0, 1.0)
        result = engine.offset_contour(sq, 0.1)
        assert result.ok is True
        assert total_area(result) > sq.area

    def test_negative_offset_decreases_area(self, engine):
        sq = make_square(0.0, 0.0, 1.0)
        result = engine.offset_contour(sq, -0.1)
        assert result.ok is True
        assert total_area(result) < sq.area

    def test_zero_offset_preserves_area(self, engine):
        sq = make_square(0.0, 0.0, 1.0)
        result = engine.offset_contour(sq, 0.0)
        assert result.ok is True
        assert total_area(result) == pytest.approx(sq.area, abs=AREA_TOL)

    def test_offset_operation_field(self, engine):
        sq = make_square(0.0, 0.0, 1.0)
        result = engine.offset_contour(sq, 0.1)
        assert result.operation == "offset"


# ---------------------------------------------------------------------------
# 13. union_many / subtract_many
# ---------------------------------------------------------------------------

class TestManyOperations:
    def test_union_many_empty_returns_error(self, engine):
        result = engine.union_many([])
        assert result.ok is False

    def test_union_many_single_returns_same(self, engine):
        sq = make_square(0.0, 0.0, 1.0)
        result = engine.union_many([sq])
        assert result.ok is True
        assert total_area(result) == pytest.approx(1.0, abs=AREA_TOL)

    # KERNEL BUG (forge_kernel_2d_boolean.py:272-293):
    # union_many() chains pairwise union calls but only ever keeps contours[0] from
    # each intermediate result (line 281: `result = union_result.contours[0]`).
    # When unioning two disjoint shapes the result is a MultiPolygon with 2 contours;
    # union_many discards contour[1], so the running accumulator only ever holds one
    # shape.  Three disjoint squares end up with area 1.0 instead of 3.0.
    # Similarly, subtract_many has a parallel issue when the stub returns empty for
    # a fully-contained tool (same root cause as the subtract-disk stub bug).

    def test_union_many_three_disjoint(self, engine):
        a = make_square(0.0, 0.0, 1.0)
        b = make_square(5.0, 0.0, 1.0)
        c = make_square(10.0, 0.0, 1.0)
        result = engine.union_many([a, b, c])
        assert result.ok is True
        # Each shape is disjoint; total area must be 3×1.0 = 3.0
        assert total_area(result) == pytest.approx(3.0, rel=0.01)

    def test_subtract_many_removes_area(self, engine):
        base = make_square(0.0, 0.0, 2.0)   # area = 4.0
        tool1 = make_square(0.5, 0.5, 0.5)  # area = 0.25 (inscribed, fully inside)
        tool2 = make_square(-0.5, -0.5, 0.5)
        result = engine.subtract_many(base, [tool1, tool2])
        assert result.ok is True
        # Both tools are fully inside base — result area must be < 4.0
        assert total_area(result) < base.area
