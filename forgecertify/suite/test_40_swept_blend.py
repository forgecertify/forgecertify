"""
Tests for forge_kernel_swept_blend.py — G2-continuous swept blend surfaces.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from forgecad.kernel.forge_kernel_swept_blend import (
    SweptBlendEngine,
    blend_continuity_check,
    evaluate_hermite_g2,
    hermite_g2_profile,
    resample_path,
    swept_blend,
)

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ──────────────────────────────────────────────────────────────────────────────

def make_line_path(n: int = 5, axis: int = 0, offset: float = 0.0) -> np.ndarray:
    """Return an (n, 3) straight-line polyline along one axis."""
    pts = np.zeros((n, 3), dtype=float)
    pts[:, axis] = np.linspace(0.0, 1.0, n)
    pts[:, 1] += offset
    return pts


def make_arc_path(n: int = 8, radius: float = 1.0) -> np.ndarray:
    """Return an (n, 3) arc in the XY plane."""
    angles = np.linspace(0.0, math.pi / 2, n)
    pts = np.zeros((n, 3), dtype=float)
    pts[:, 0] = radius * np.cos(angles)
    pts[:, 1] = radius * np.sin(angles)
    return pts


# ──────────────────────────────────────────────────────────────────────────────
# resample_path
# ──────────────────────────────────────────────────────────────────────────────

class TestResamplePath:

    def test_output_shape(self):
        """resample_path: output shape must be (n, 3)."""
        path = make_line_path(5)
        out = resample_path(path, 10)
        assert out.shape == (10, 3)

    def test_arc_length_preserved(self):
        """resample_path: total arc length of output approximately equals input arc length."""
        path = make_arc_path(20, radius=2.0)
        input_len = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        out = resample_path(path, 30)
        output_len = float(np.sum(np.linalg.norm(np.diff(out, axis=0), axis=1)))
        assert abs(output_len - input_len) / input_len < 0.02  # within 2%

    def test_first_point_preserved(self):
        """resample_path: first resampled point matches input first point."""
        path = make_line_path(5)
        out = resample_path(path, 10)
        np.testing.assert_allclose(out[0], path[0], atol=1e-10)

    def test_last_point_preserved(self):
        """resample_path: last resampled point matches input last point."""
        path = make_line_path(5)
        out = resample_path(path, 10)
        np.testing.assert_allclose(out[-1], path[-1], atol=1e-10)

    def test_n_equals_input_length(self):
        """resample_path: n equal to input length still returns (n, 3)."""
        path = make_arc_path(8)
        out = resample_path(path, 8)
        assert out.shape == (8, 3)

    def test_minimum_n_two(self):
        """resample_path: n=2 returns exactly first and last points."""
        path = make_line_path(10)
        out = resample_path(path, 2)
        assert out.shape == (2, 3)
        np.testing.assert_allclose(out[0], path[0], atol=1e-10)
        np.testing.assert_allclose(out[1], path[-1], atol=1e-10)

    def test_n_less_than_two_raises(self):
        """resample_path: n < 2 must raise ValueError."""
        path = make_line_path(5)
        with pytest.raises(ValueError):
            resample_path(path, 1)


# ──────────────────────────────────────────────────────────────────────────────
# evaluate_hermite_g2
# ──────────────────────────────────────────────────────────────────────────────

class TestEvaluateHermiteG2:

    def _default_args(self):
        pa = np.array([0.0, 0.0, 0.0])
        pb = np.array([1.0, 0.0, 0.0])
        ta = np.array([0.0, 1.0, 0.0])
        tb = np.array([0.0, -1.0, 0.0])
        return pa, pb, ta, tb

    def test_returns_3d_point(self):
        """evaluate_hermite_g2: result must be a (3,) array."""
        pa, pb, ta, tb = self._default_args()
        pt = evaluate_hermite_g2(0.5, pa, pb, ta, tb, 0.0, 0.0)
        assert pt.shape == (3,)

    def test_t0_returns_pa(self):
        """evaluate_hermite_g2: t=0 must return pa."""
        pa, pb, ta, tb = self._default_args()
        pt = evaluate_hermite_g2(0.0, pa, pb, ta, tb, 0.0, 0.0)
        np.testing.assert_allclose(pt, pa, atol=1e-10)

    def test_t1_returns_pb(self):
        """evaluate_hermite_g2: t=1 must return pb."""
        pa, pb, ta, tb = self._default_args()
        pt = evaluate_hermite_g2(1.0, pa, pb, ta, tb, 0.0, 0.0)
        np.testing.assert_allclose(pt, pb, atol=1e-10)

    def test_intermediate_t_between_endpoints(self):
        """evaluate_hermite_g2: t=0.5 x-coordinate must be between pa.x and pb.x."""
        pa = np.array([0.0, 0.0, 0.0])
        pb = np.array([2.0, 0.0, 0.0])
        ta = np.array([0.0, 1.0, 0.0])
        tb = np.array([0.0, -1.0, 0.0])
        pt = evaluate_hermite_g2(0.5, pa, pb, ta, tb, 0.0, 0.0)
        # x should be somewhere between 0 and 2
        assert 0.0 <= pt[0] <= 2.0


# ──────────────────────────────────────────────────────────────────────────────
# hermite_g2_profile
# ──────────────────────────────────────────────────────────────────────────────

class TestHermiteG2Profile:

    def _default_profile(self, n_pts: int = 16) -> np.ndarray:
        pa = np.array([0.0, 0.0, 0.0])
        pb = np.array([1.0, 1.0, 0.0])
        ta = np.array([0.0, 1.0, 0.0])
        tb = np.array([0.0, -1.0, 0.0])
        na = np.array([0.0, 0.0, 1.0])
        nb = np.array([0.0, 0.0, 1.0])
        return hermite_g2_profile(pa, pb, ta, tb, na, nb, 0.0, 0.0, n_pts=n_pts)

    def test_output_shape(self):
        """hermite_g2_profile: output shape must be (n_pts, 3)."""
        pts = self._default_profile(n_pts=16)
        assert pts.shape == (16, 3)

    def test_custom_n_pts_shape(self):
        """hermite_g2_profile: n_pts=8 gives (8, 3) output."""
        pts = self._default_profile(n_pts=8)
        assert pts.shape == (8, 3)

    def test_first_point_matches_pa(self):
        """hermite_g2_profile: first point equals pa."""
        pa = np.array([0.0, 0.0, 0.0])
        pb = np.array([1.0, 1.0, 0.0])
        ta = np.array([0.0, 1.0, 0.0])
        tb = np.array([0.0, -1.0, 0.0])
        na = nb = np.array([0.0, 0.0, 1.0])
        pts = hermite_g2_profile(pa, pb, ta, tb, na, nb, 0.0, 0.0, n_pts=16)
        np.testing.assert_allclose(pts[0], pa, atol=1e-10)

    def test_last_point_matches_pb(self):
        """hermite_g2_profile: last point equals pb."""
        pa = np.array([0.0, 0.0, 0.0])
        pb = np.array([1.0, 1.0, 0.0])
        ta = np.array([0.0, 1.0, 0.0])
        tb = np.array([0.0, -1.0, 0.0])
        na = nb = np.array([0.0, 0.0, 1.0])
        pts = hermite_g2_profile(pa, pb, ta, tb, na, nb, 0.0, 0.0, n_pts=16)
        np.testing.assert_allclose(pts[-1], pb, atol=1e-10)

    def test_intermediate_points_between_endpoints(self):
        """hermite_g2_profile: intermediate points x-coords lie between pa and pb x-coords."""
        pa = np.array([0.0, 0.0, 0.0])
        pb = np.array([4.0, 0.0, 0.0])
        ta = np.array([0.0, 1.0, 0.0])
        tb = np.array([0.0, -1.0, 0.0])
        na = nb = np.array([0.0, 0.0, 1.0])
        pts = hermite_g2_profile(pa, pb, ta, tb, na, nb, 0.0, 0.0, n_pts=12)
        # Interior points should have x between 0 and 4
        interior = pts[1:-1]
        assert np.all(interior[:, 0] >= -0.5)  # slight tolerance for polynomial overshoot
        assert np.all(interior[:, 0] <= 4.5)


# ──────────────────────────────────────────────────────────────────────────────
# swept_blend
# ──────────────────────────────────────────────────────────────────────────────

class TestSweptBlend:

    def _simple_edges(self, n: int = 6):
        """Two parallel straight edges offset in Y."""
        ea = make_line_path(n, axis=0, offset=0.0)
        eb = make_line_path(n, axis=0, offset=1.0)
        return ea, eb

    def test_returns_tuple(self):
        """swept_blend: must return a (verts, tris) tuple."""
        ea, eb = self._simple_edges()
        result = swept_blend(ea, eb)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_verts_shape(self):
        """swept_blend: verts must be (N, 3)."""
        ea, eb = self._simple_edges()
        verts, tris = swept_blend(ea, eb, n_cross=8)
        assert verts.ndim == 2
        assert verts.shape[1] == 3

    def test_tris_shape(self):
        """swept_blend: tris must be (T, 3) or (T, 4)."""
        ea, eb = self._simple_edges()
        verts, tris = swept_blend(ea, eb, n_cross=8)
        assert tris.ndim == 2
        assert tris.shape[1] in (3, 4)

    def test_non_empty_result(self):
        """swept_blend: both verts and tris must be non-empty."""
        ea, eb = self._simple_edges()
        verts, tris = swept_blend(ea, eb)
        assert len(verts) > 0
        assert len(tris) > 0

    def test_tris_indices_valid(self):
        """swept_blend: all triangle indices must be < len(verts)."""
        ea, eb = self._simple_edges()
        verts, tris = swept_blend(ea, eb, n_cross=8)
        assert int(tris.max()) < len(verts)
        assert int(tris.min()) >= 0

    def test_n_cross_controls_columns(self):
        """swept_blend: larger n_cross produces more vertices."""
        ea, eb = self._simple_edges(6)
        v8, _ = swept_blend(ea, eb, n_cross=8)
        v16, _ = swept_blend(ea, eb, n_cross=16)
        assert len(v16) > len(v8)

    def test_parallel_edges(self):
        """swept_blend: two parallel edge paths produce a valid mesh."""
        ea = np.array([[i, 0.0, 0.0] for i in range(5)], dtype=float)
        eb = np.array([[i, 2.0, 0.0] for i in range(5)], dtype=float)
        verts, tris = swept_blend(ea, eb, n_cross=8)
        assert verts.shape[1] == 3
        assert tris.shape[1] == 3
        assert int(tris.max()) < len(verts)

    def test_different_length_edges(self):
        """swept_blend: edges with different point counts are resampled and produce valid mesh."""
        ea = make_line_path(4, axis=0, offset=0.0)
        eb = make_line_path(9, axis=0, offset=1.0)
        verts, tris = swept_blend(ea, eb)
        assert len(verts) > 0
        assert int(tris.max()) < len(verts)

    def test_arc_path_edges(self):
        """swept_blend: arc-shaped edges produce a valid mesh."""
        ea = make_arc_path(8, radius=1.0)
        eb = make_arc_path(8, radius=2.0)
        verts, tris = swept_blend(ea, eb, n_cross=10)
        assert len(verts) > 0
        assert int(tris.max()) < len(verts)


# ──────────────────────────────────────────────────────────────────────────────
# blend_continuity_check
# ──────────────────────────────────────────────────────────────────────────────

class TestBlendContinuityCheck:

    def _build_blend(self):
        ea = make_line_path(6, axis=0, offset=0.0)
        eb = make_line_path(6, axis=0, offset=1.0)
        verts, tris = swept_blend(ea, eb, n_cross=8)
        return verts, tris, ea, eb

    def test_returns_dict(self):
        """blend_continuity_check: must return a dict."""
        verts, tris, ea, eb = self._build_blend()
        result = blend_continuity_check(verts, tris, ea, eb)
        assert isinstance(result, dict)

    def test_g0_error_key_exists(self):
        """blend_continuity_check: 'g0_error_a' key must exist and be float."""
        verts, tris, ea, eb = self._build_blend()
        result = blend_continuity_check(verts, tris, ea, eb)
        assert "g0_error_a" in result
        assert isinstance(result["g0_error_a"], float)

    def test_g0_error_b_key_exists(self):
        """blend_continuity_check: 'g0_error_b' key must exist and be float."""
        verts, tris, ea, eb = self._build_blend()
        result = blend_continuity_check(verts, tris, ea, eb)
        assert "g0_error_b" in result
        assert isinstance(result["g0_error_b"], float)

    def test_g1_error_key_exists(self):
        """blend_continuity_check: 'g1_error_deg' key must exist."""
        verts, tris, ea, eb = self._build_blend()
        result = blend_continuity_check(verts, tris, ea, eb)
        assert "g1_error_deg" in result

    def test_passed_g0_key_exists(self):
        """blend_continuity_check: 'passed_g0' key must exist and be bool."""
        verts, tris, ea, eb = self._build_blend()
        result = blend_continuity_check(verts, tris, ea, eb)
        assert "passed_g0" in result
        assert isinstance(result["passed_g0"], bool)

    def test_passed_g1_key_exists(self):
        """blend_continuity_check: 'passed_g1' key must exist and be bool."""
        verts, tris, ea, eb = self._build_blend()
        result = blend_continuity_check(verts, tris, ea, eb)
        assert "passed_g1" in result
        assert isinstance(result["passed_g1"], bool)

    def test_g2_error_key_exists(self):
        """blend_continuity_check: 'g2_error' key must exist."""
        verts, tris, ea, eb = self._build_blend()
        result = blend_continuity_check(verts, tris, ea, eb)
        assert "g2_error" in result


# ──────────────────────────────────────────────────────────────────────────────
# SweptBlendEngine
# ──────────────────────────────────────────────────────────────────────────────

class TestSweptBlendEngine:

    def test_instantiation(self):
        """SweptBlendEngine: must instantiate without error."""
        eng = SweptBlendEngine()
        assert eng is not None

    def test_rpc_handlers_has_expected_keys(self):
        """SweptBlendEngine.rpc_handlers(): must contain all four expected keys."""
        eng = SweptBlendEngine()
        handlers = eng.rpc_handlers()
        expected = {
            "blend.swept",
            "blend.hermite_profile",
            "blend.continuity_check",
            "blend.resample_path",
        }
        assert expected.issubset(set(handlers.keys()))

    def test_rpc_handlers_values_callable(self):
        """SweptBlendEngine.rpc_handlers(): all values must be callable."""
        eng = SweptBlendEngine()
        for name, fn in eng.rpc_handlers().items():
            assert callable(fn), f"Handler '{name}' is not callable"
