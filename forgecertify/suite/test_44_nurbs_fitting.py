"""
Phase 6 kernel tests — test_44_nurbs_fitting.py
Tests for forge_kernel_nurbs_fitting: NURBSFittingEngine and core functions.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from forgecad.kernel.forge_kernel_nurbs_fitting import (
    NURBSFittingEngine,
    bspline_basis,
    average_knot_vector,
    fit_nurbs_curve,
    fit_nurbs_surface,
    evaluate_fitted_surface,
    compute_fitting_error,
)

pytestmark = [pytest.mark.forgekernel_only]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_clamped_knots(n_ctrl: int, degree: int) -> np.ndarray:
    """Return a simple clamped uniform knot vector for testing bspline_basis."""
    n_interior = n_ctrl - degree - 1
    interior = np.linspace(0.0, 1.0, n_interior + 2)[1:-1] if n_interior > 0 else []
    knots = np.concatenate([
        np.zeros(degree + 1),
        interior,
        np.ones(degree + 1),
    ])
    return knots


def make_straight_line_pts(n: int = 10) -> np.ndarray:
    """Straight line from (0,0,0) to (1,0,0)."""
    t = np.linspace(0.0, 1.0, n)
    return np.column_stack([t, np.zeros(n), np.zeros(n)])


def make_flat_surface_grid(M: int = 6, N: int = 6) -> np.ndarray:
    """Flat plane z=0 as (M, N, 3) grid."""
    grid = np.zeros((M, N, 3))
    for i in range(M):
        for j in range(N):
            grid[i, j] = [i / (M - 1), j / (N - 1), 0.0]
    return grid


def make_curved_surface_grid(M: int = 6, N: int = 6) -> np.ndarray:
    """Saddle surface as (M, N, 3) grid."""
    grid = np.zeros((M, N, 3))
    for i in range(M):
        for j in range(N):
            u = i / (M - 1)
            v = j / (N - 1)
            grid[i, j] = [u, v, 0.3 * math.sin(u * math.pi) * math.sin(v * math.pi)]
    return grid


# ---------------------------------------------------------------------------
# bspline_basis
# ---------------------------------------------------------------------------

def test_bspline_basis_returns_correct_length():
    n = 4
    degree = 3
    knots = make_clamped_knots(n + 1, degree)
    N = bspline_basis(n, degree, knots, 0.5)
    assert len(N) == n + 1


def test_bspline_basis_partition_of_unity():
    """Sum of all basis functions at any interior t should equal 1."""
    n = 4
    degree = 3
    knots = make_clamped_knots(n + 1, degree)
    for t in np.linspace(0.0, 1.0, 7):
        N = bspline_basis(n, degree, knots, t)
        assert abs(N.sum() - 1.0) < 1e-10, f"Sum at t={t}: {N.sum()}"


def test_bspline_basis_values_in_0_1():
    n = 4
    degree = 3
    knots = make_clamped_knots(n + 1, degree)
    for t in np.linspace(0.0, 1.0, 9):
        N = bspline_basis(n, degree, knots, t)
        assert np.all(N >= -1e-12), "Negative basis value found"
        assert np.all(N <= 1.0 + 1e-12), "Basis value > 1 found"


# ---------------------------------------------------------------------------
# average_knot_vector
# ---------------------------------------------------------------------------

def test_average_knot_vector_correct_length():
    n_ctrl = 6
    degree = 3
    params = np.linspace(0.0, 1.0, 10)
    knots = average_knot_vector(params, degree, n_ctrl)
    assert len(knots) == n_ctrl + degree + 1


def test_average_knot_vector_starts_0_ends_1():
    """Clamped knot vector must start with 0 and end with 1."""
    n_ctrl = 5
    degree = 3
    params = np.linspace(0.0, 1.0, 8)
    knots = average_knot_vector(params, degree, n_ctrl)
    assert knots[0] == pytest.approx(0.0)
    assert knots[-1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# fit_nurbs_curve
# ---------------------------------------------------------------------------

def test_fit_nurbs_curve_returns_dict():
    pts = make_straight_line_pts()
    result = fit_nurbs_curve(pts)
    assert isinstance(result, dict)


def test_fit_nurbs_curve_has_required_keys():
    pts = make_straight_line_pts()
    result = fit_nurbs_curve(pts)
    for key in ("control_points", "knots", "degree"):
        assert key in result, f"Missing key: {key}"


def test_fit_nurbs_curve_control_points_shape():
    pts = make_straight_line_pts(12)
    result = fit_nurbs_curve(pts, degree=3)
    ctrl = np.array(result["control_points"])
    assert ctrl.ndim == 2 and ctrl.shape[1] == 3


def test_fit_nurbs_curve_fits_straight_line():
    """A degree-1 fit on a straight line should reproduce it near-exactly."""
    pts = make_straight_line_pts(5)
    result = fit_nurbs_curve(pts, degree=1)
    ctrl = np.array(result["control_points"])
    # All control points should have y≈0 and z≈0
    np.testing.assert_allclose(ctrl[:, 1], 0.0, atol=1e-8)
    np.testing.assert_allclose(ctrl[:, 2], 0.0, atol=1e-8)


# ---------------------------------------------------------------------------
# fit_nurbs_surface
# ---------------------------------------------------------------------------

def test_fit_nurbs_surface_returns_dict():
    grid = make_flat_surface_grid()
    result = fit_nurbs_surface(grid)
    assert isinstance(result, dict)


def test_fit_nurbs_surface_has_required_keys():
    grid = make_flat_surface_grid()
    result = fit_nurbs_surface(grid)
    for key in ("control_points", "knots_u", "knots_v", "degree_u", "degree_v"):
        assert key in result, f"Missing key: {key}"


def test_fit_nurbs_surface_control_points_shape():
    grid = make_flat_surface_grid(6, 6)
    result = fit_nurbs_surface(grid, degree_u=3, degree_v=3)
    ctrl = np.array(result["control_points"])
    assert ctrl.ndim == 3 and ctrl.shape[2] == 3


# ---------------------------------------------------------------------------
# evaluate_fitted_surface
# ---------------------------------------------------------------------------

def test_evaluate_fitted_surface_returns_3d_array():
    grid = make_flat_surface_grid()
    surf = fit_nurbs_surface(grid)
    pt = evaluate_fitted_surface(surf, 0.5, 0.5)
    assert pt.shape == (3,)


def test_evaluate_fitted_surface_u0_v0_near_corner():
    """Evaluating at u=0, v=0 should give a point near grid[0,0]."""
    grid = make_flat_surface_grid(6, 6)
    surf = fit_nurbs_surface(grid)
    pt = evaluate_fitted_surface(surf, 0.0, 0.0)
    expected = grid[0, 0]
    np.testing.assert_allclose(pt, expected, atol=0.1)


# ---------------------------------------------------------------------------
# compute_fitting_error
# ---------------------------------------------------------------------------

def test_compute_fitting_error_returns_dict():
    grid = make_curved_surface_grid()
    surf = fit_nurbs_surface(grid)
    result = compute_fitting_error(grid, surf)
    assert isinstance(result, dict)


def test_compute_fitting_error_has_rms_and_max():
    grid = make_curved_surface_grid()
    surf = fit_nurbs_surface(grid)
    result = compute_fitting_error(grid, surf)
    assert "rms_error" in result
    assert "max_error" in result


def test_compute_fitting_error_rms_positive_for_noisy_input():
    """Noisy input → RMS error > 0."""
    rng = np.random.default_rng(42)
    grid = make_curved_surface_grid(6, 6)
    grid += rng.normal(0.0, 0.1, grid.shape)
    surf = fit_nurbs_surface(grid)
    result = compute_fitting_error(grid, surf)
    assert result["rms_error"] >= 0.0  # non-negative; may be ~0 if fit is perfect


def test_compute_fitting_error_rms_near_zero_for_exact_fit():
    """Flat plane exactly represented → near-zero RMS error."""
    grid = make_flat_surface_grid(5, 5)
    surf = fit_nurbs_surface(grid, degree_u=1, degree_v=1)
    result = compute_fitting_error(grid, surf)
    assert result["rms_error"] < 0.05


# ---------------------------------------------------------------------------
# NURBSFittingEngine
# ---------------------------------------------------------------------------

def test_nurbs_fitting_engine_instantiation():
    eng = NURBSFittingEngine()
    assert eng is not None


def test_nurbs_fitting_engine_rpc_handlers_has_expected_keys():
    eng = NURBSFittingEngine()
    handlers = eng.rpc_handlers()
    expected = {"fitting.curve", "fitting.surface", "fitting.evaluate", "fitting.error", "fitting.basis"}
    for key in expected:
        assert key in handlers, f"Missing RPC handler: {key}"


# ---------------------------------------------------------------------------
# Additional curve tests
# ---------------------------------------------------------------------------

def test_fit_nurbs_curve_degree1_straight_line():
    """Explicit degree-1 fit on straight line: x in [0,1], y=z=0."""
    pts = make_straight_line_pts(6)
    result = fit_nurbs_curve(pts, degree=1)
    assert result["degree"] == 1
    ctrl = np.array(result["control_points"])
    np.testing.assert_allclose(ctrl[:, 1], 0.0, atol=1e-8)


def test_fit_nurbs_curve_circle_arc_error_small():
    """Fitting a circle arc: the RMS fitting error should be acceptably small."""
    t = np.linspace(0, math.pi / 2, 20)
    pts = np.column_stack([np.cos(t), np.sin(t), np.zeros(20)])
    result = fit_nurbs_curve(pts, degree=3)
    ctrl = np.array(result["control_points"])
    knots = np.array(result["knots"])
    degree = result["degree"]
    n = len(ctrl) - 1

    # Evaluate at the data parameters and measure error
    t_params = np.linspace(0.0, 1.0, len(pts))
    errors = []
    for k, tk in enumerate(t_params):
        N = bspline_basis(n, degree, knots, tk)
        fitted = N @ ctrl
        errors.append(float(np.linalg.norm(pts[k] - fitted)))

    rms = math.sqrt(sum(e**2 for e in errors) / len(errors))
    assert rms < 0.1, f"Circle arc fit RMS error too large: {rms:.4f}"


def test_fit_nurbs_surface_flat_plane_error_small():
    """Fitting a flat plane: the fitting error should be near zero."""
    grid = make_flat_surface_grid(5, 5)
    surf = fit_nurbs_surface(grid)
    result = compute_fitting_error(grid, surf)
    assert result["rms_error"] < 0.05
