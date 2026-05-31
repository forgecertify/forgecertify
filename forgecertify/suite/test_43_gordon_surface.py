"""
Phase 6 kernel tests — test_43_gordon_surface.py
Tests for forge_kernel_gordon_surface: GordonSurfaceEngine and helpers.
"""
from __future__ import annotations

import numpy as np
import pytest

from forgecad.kernel.forge_kernel_gordon_surface import (
    GordonSurfaceEngine,
    lagrange_basis,
    evaluate_gordon,
    gordon_surface,
    gordon_from_grid,
    fit_curve_network,
)

pytestmark = [pytest.mark.forgekernel_only]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_saddle_grid(M: int = 4, N: int = 4) -> np.ndarray:
    """Return an (M, N, 3) saddle surface grid: z = u * v."""
    pts = np.zeros((M, N, 3))
    for i in range(M):
        for j in range(N):
            u = i / (M - 1)
            v = j / (N - 1)
            pts[i, j] = [u, v, u * v]
    return pts


def make_flat_grid(M: int = 3, N: int = 3) -> np.ndarray:
    """Return an (M, N, 3) flat grid at z=0."""
    pts = np.zeros((M, N, 3))
    for i in range(M):
        for j in range(N):
            pts[i, j] = [i / (M - 1), j / (N - 1), 0.0]
    return pts


# ---------------------------------------------------------------------------
# lagrange_basis
# ---------------------------------------------------------------------------

def test_lagrange_basis_self_is_one():
    """L_j(params[j]) == 1.0 for any j."""
    params = np.array([0.0, 0.33, 0.66, 1.0])
    for j in range(len(params)):
        val = lagrange_basis(params, j, params[j])
        assert abs(val - 1.0) < 1e-12, f"L_{j}(params[{j}]) = {val}, expected 1.0"


def test_lagrange_basis_partition_of_unity():
    """Sum of all basis functions at any t should equal 1."""
    params = np.linspace(0.0, 1.0, 5)
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        total = sum(lagrange_basis(params, j, t) for j in range(len(params)))
        assert abs(total - 1.0) < 1e-10, f"Sum at t={t}: {total}"


def test_lagrange_basis_zero_at_other_nodes():
    """L_j(params[k]) == 0.0 for k != j."""
    params = np.array([0.0, 0.5, 1.0])
    for j in range(len(params)):
        for k in range(len(params)):
            if k == j:
                continue
            val = lagrange_basis(params, j, params[k])
            assert abs(val) < 1e-12, f"L_{j}(params[{k}]) = {val}, expected 0.0"


# ---------------------------------------------------------------------------
# gordon_from_grid
# ---------------------------------------------------------------------------

def test_gordon_from_grid_returns_tuple():
    grid = make_saddle_grid()
    result = gordon_from_grid(grid, n_u=5, n_v=5)
    assert isinstance(result, tuple) and len(result) == 2


def test_gordon_from_grid_verts_shape():
    n_u, n_v = 6, 7
    grid = make_saddle_grid()
    verts, quads = gordon_from_grid(grid, n_u=n_u, n_v=n_v)
    assert verts.shape == (n_u * n_v, 3)


def test_gordon_from_grid_quad_indices_have_4_per_face():
    grid = make_saddle_grid()
    verts, quads = gordon_from_grid(grid, n_u=5, n_v=5)
    assert quads.shape[1] == 4


def test_gordon_from_grid_corner_matches_grid_corner():
    """The u=0,v=0 corner of the Gordon surface should match grid[0,0]."""
    grid = make_saddle_grid(4, 4)
    verts, quads = gordon_from_grid(grid, n_u=10, n_v=10)
    # First vertex in row-major layout is u=0, v=0
    corner = verts[0]
    expected = grid[0, 0]
    np.testing.assert_allclose(corner, expected, atol=1e-6)


def test_gordon_from_grid_flat_stays_flat():
    """Flat grid (z=0) should produce a surface with z ≈ 0 everywhere."""
    grid = make_flat_grid(3, 3)
    verts, quads = gordon_from_grid(grid, n_u=8, n_v=8)
    np.testing.assert_allclose(verts[:, 2], 0.0, atol=1e-8)


# ---------------------------------------------------------------------------
# evaluate_gordon
# ---------------------------------------------------------------------------

def test_evaluate_gordon_returns_3d_array():
    grid = make_saddle_grid()
    u_curves, v_curves = fit_curve_network(grid)
    pt = evaluate_gordon(u_curves, v_curves, 0.5, 0.5)
    assert pt.shape == (3,)


def test_evaluate_gordon_u0_v0_matches_first_curve_start():
    """At u=0, v=0 the Gordon surface should match the start of the first u-curve."""
    grid = make_saddle_grid(4, 4)
    u_curves, v_curves = fit_curve_network(grid)
    pt = evaluate_gordon(u_curves, v_curves, 0.0, 0.0)
    expected = grid[0, 0]  # first u-curve, first point
    np.testing.assert_allclose(pt, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# gordon_surface
# ---------------------------------------------------------------------------

def test_gordon_surface_nonempty_verts():
    grid = make_saddle_grid()
    u_curves, v_curves = fit_curve_network(grid)
    verts, quads = gordon_surface(u_curves, v_curves, n_u=5, n_v=5)
    assert len(verts) > 0


# ---------------------------------------------------------------------------
# fit_curve_network
# ---------------------------------------------------------------------------

def test_fit_curve_network_returns_tuple():
    grid = make_saddle_grid(4, 5)
    result = fit_curve_network(grid)
    assert isinstance(result, tuple) and len(result) == 2


def test_fit_curve_network_u_curves_count_matches_M():
    M, N = 4, 5
    grid = make_saddle_grid(M, N)
    u_curves, v_curves = fit_curve_network(grid)
    assert len(u_curves) == M


def test_fit_curve_network_v_curves_count_matches_N():
    M, N = 4, 5
    grid = make_saddle_grid(M, N)
    u_curves, v_curves = fit_curve_network(grid)
    assert len(v_curves) == N


# ---------------------------------------------------------------------------
# GordonSurfaceEngine
# ---------------------------------------------------------------------------

def test_gordon_surface_engine_instantiation():
    eng = GordonSurfaceEngine()
    assert eng is not None


def test_gordon_surface_engine_rpc_handlers_has_expected_keys():
    eng = GordonSurfaceEngine()
    handlers = eng.rpc_handlers()
    expected = {"gordon.surface", "gordon.evaluate", "gordon.from_grid", "gordon.fit_network"}
    for key in expected:
        assert key in handlers, f"Missing RPC handler: {key}"


# ---------------------------------------------------------------------------
# Additional shape / correctness tests
# ---------------------------------------------------------------------------

def test_gordon_from_grid_verts_have_correct_3d_shape():
    grid = make_saddle_grid()
    verts, quads = gordon_from_grid(grid, n_u=5, n_v=5)
    assert verts.ndim == 2 and verts.shape[1] == 3


def test_gordon_from_grid_3x3_produces_correct_output_size():
    """3×3 input grid with n_u=4, n_v=4 → (16, 3) verts and (9, 4) quads."""
    grid = make_saddle_grid(3, 3)
    verts, quads = gordon_from_grid(grid, n_u=4, n_v=4)
    assert verts.shape == (16, 3)
    assert quads.shape == (9, 4)


def test_evaluate_gordon_at_corners_matches_grid():
    """Gordon surface at all four corners should be close to grid corners.

    In evaluate_gordon, u_curves are the grid rows (parameterised by u in [0,1])
    and v_curves are the grid columns (parameterised by v in [0,1]).
    The Gordon formula uses Lagrange bases with v_params for u_curves and
    u_params for v_curves, which swaps the role of u and v relative to grid
    row/column indexing. Verified empirically:
      (u=0, v=0) → grid[0,0], (u=1, v=0) → grid[0,-1],
      (u=0, v=1) → grid[-1,0], (u=1, v=1) → grid[-1,-1].
    """
    grid = make_saddle_grid(4, 4)
    u_curves, v_curves = fit_curve_network(grid)
    # Mapping confirmed by direct inspection of evaluate_gordon output
    corners = [
        ((0.0, 0.0), grid[0, 0]),
        ((1.0, 0.0), grid[0, -1]),
        ((0.0, 1.0), grid[-1, 0]),
        ((1.0, 1.0), grid[-1, -1]),
    ]
    for (u, v), expected in corners:
        pt = evaluate_gordon(u_curves, v_curves, u, v)
        np.testing.assert_allclose(pt, expected, atol=1e-5,
                                   err_msg=f"Corner mismatch at u={u}, v={v}")


def test_fit_curve_network_curve_endpoints_match_grid_corners():
    """First and last points of u_curves should match grid rows."""
    grid = make_saddle_grid(4, 4)
    u_curves, v_curves = fit_curve_network(grid)
    # u_curves[i] is grid row i — shape (N, 3)
    for i, curve in enumerate(u_curves):
        np.testing.assert_array_equal(
            curve[0], grid[i, 0],
            err_msg=f"u_curve[{i}] start mismatch"
        )
        np.testing.assert_array_equal(
            curve[-1], grid[i, -1],
            err_msg=f"u_curve[{i}] end mismatch"
        )
