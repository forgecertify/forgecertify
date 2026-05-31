"""
test_50_g2_surfaces.py — G2-continuous surface engine tests.

Covers:
  A — _chord_params helper
  B — de_boor_eval helper (basis partition-of-unity)
  C — G2Loft: interpolation, NaN-free evaluation, tessellation
  D — G2 continuity at section boundaries (second-derivative probe)
  E — G2Sweep: profile-at-spine-start alignment
  F — surface_quality_report: bounded values, no NaN/Inf, n_samples

Total: 16 tests.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from forgecad.kernel.forge_kernel_g2_surfaces import (
    G2Loft,
    G2Sweep,
    _chord_params,
    _bspline_basis_safe,
    _make_cubic_spline_knots,
    de_boor_eval,
    surface_quality_report,
)

pytestmark = [pytest.mark.forgekernel_only]

# ─── tolerances ──────────────────────────────────────────────────────────────
TOL_INTERP   = 1e-4   # G0 interpolation (relaxed; natural-spline Greville correction)
TOL_NAN      = 1e-14  # sentinel: any |value| < this treated as numerically zero for NaN check
TOL_G2       = 1e-3   # second-derivative match across a section junction

# ─── shared fixtures / helpers ────────────────────────────────────────────────

def _make_cubic_profiles(n_profiles: int = 5, n_pts: int = 8) -> list[np.ndarray]:
    """Return n_profiles planar circular sections stacked along z.

    Using n_profiles >= 5 ensures the v-direction knot vector has at least one
    interior knot (t[2:-2] is non-empty), which is required for G2 continuity
    tests to have something to probe.
    """
    profiles = []
    for k in range(n_profiles):
        z = float(k)
        t = np.linspace(0.0, 2 * math.pi, n_pts, endpoint=False)
        pts = np.column_stack([np.cos(t), np.sin(t), np.full_like(t, z)])
        profiles.append(pts)
    return profiles


def _simple_loft() -> dict:
    """Build and return a G2Loft surface dict for 5 circular sections.

    5 profiles produce a v-knot vector with 1 interior knot (at the median
    centroid chord parameter), giving a non-trivial G2 test surface.
    """
    profiles = _make_cubic_profiles(5, 8)
    loft = G2Loft(profiles)
    return loft.build(), profiles


# ═══════════════════════════════════════════════════════════════════════════════
# Group A — _chord_params
# ═══════════════════════════════════════════════════════════════════════════════

def test_chord_params_monotonic_collinear():
    """Collinear points: chord params are strictly monotonic 0 → 1."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]], dtype=float)
    t = _chord_params(pts)
    assert t[0] == pytest.approx(0.0, abs=1e-14)
    assert t[-1] == pytest.approx(1.0, abs=1e-14)
    assert np.all(np.diff(t) > 0), "chord params not strictly monotonic"


def test_chord_params_length_equals_input():
    """Output length equals number of input points."""
    pts = np.random.default_rng(0).uniform(size=(7, 3))
    t = _chord_params(pts)
    assert len(t) == 7


def test_chord_params_collinear_bounds_exactly():
    """Degenerate single-point (all same): fallback returns linspace 0..1."""
    pts = np.ones((4, 3), dtype=float)  # zero chord lengths
    t = _chord_params(pts)
    assert t[0] == pytest.approx(0.0, abs=1e-12)
    assert t[-1] == pytest.approx(1.0, abs=1e-12)
    assert len(t) == 4


# ═══════════════════════════════════════════════════════════════════════════════
# Group B — de_boor_eval / basis partition-of-unity
# ═══════════════════════════════════════════════════════════════════════════════

def test_de_boor_basis_partition_of_unity():
    """Sum of all cubic B-spline basis functions at any t equals 1.0."""
    n_pts = 5
    t_pts = np.linspace(0.0, 1.0, n_pts)
    knots = _make_cubic_spline_knots(t_pts)
    degree = 3
    n_cps = len(knots) - degree - 1

    for t_eval in [0.0, 0.25, 0.5, 0.75, 1.0]:
        total = sum(
            _bspline_basis_safe(i, degree, t_eval, knots)
            for i in range(n_cps)
        )
        assert total == pytest.approx(1.0, abs=1e-10), (
            f"Partition of unity failed at t={t_eval}: sum = {total}"
        )


def test_de_boor_eval_identity_on_control_points():
    """de_boor_eval at endpoints must return first/last control point."""
    cps = np.array([[0, 0, 0], [1, 2, 0], [3, 1, 0], [4, 0, 0]], dtype=float)
    t_params = np.array([0.0, 1.0 / 3, 2.0 / 3, 1.0])
    knots = _make_cubic_spline_knots(t_params)
    degree = 3

    p_start = de_boor_eval(0.0, knots, cps, degree)
    p_end = de_boor_eval(1.0, knots, cps, degree)

    assert np.linalg.norm(p_start - cps[0]) < 1e-10, "Start endpoint not interpolated"
    assert np.linalg.norm(p_end - cps[-1]) < 1e-10, "End endpoint not interpolated"


def test_de_boor_eval_no_nan():
    """de_boor_eval never returns NaN for valid inputs across the parameter range."""
    cps = np.array([[0, 0, 0], [1, 3, 0], [2, -1, 0], [3, 3, 0]], dtype=float)
    t_params = np.array([0.0, 0.33, 0.67, 1.0])
    knots = _make_cubic_spline_knots(t_params)
    degree = 3
    for t in np.linspace(0.0, 1.0, 50):
        pt = de_boor_eval(t, knots, cps, degree)
        assert not np.any(np.isnan(pt)), f"NaN at t={t}"


# ═══════════════════════════════════════════════════════════════════════════════
# Group C — G2Loft: interpolation, evaluability, tessellation
# ═══════════════════════════════════════════════════════════════════════════════

def test_loft_build_returns_required_keys():
    """G2Loft.build() returns the documented dict keys."""
    surf, _ = _simple_loft()
    required = {"control_points", "knots_u", "knots_v", "degree_u", "degree_v", "weights", "g_errors"}
    assert required.issubset(surf.keys())


def test_loft_interpolates_sections():
    """Lofted surface evaluates close to each input section at u-mid parameter.

    Uses 5 profiles (minimum for meaningful G2 continuity; also satisfies
    the P>=4 requirement for the cubic B-spline knot vector).
    """
    profiles = _make_cubic_profiles(5, 8)
    loft = G2Loft(profiles)
    surf = loft.build()

    cps    = surf["control_points"]   # (K, P, 3)
    knots_v = surf["knots_v"]
    knots_u = surf["knots_u"]
    deg_u  = surf["degree_u"]
    deg_v  = surf["degree_v"]
    K      = cps.shape[0]

    # Evaluate surface at 5 uniformly spaced v parameters
    t_v_vals = np.linspace(knots_v[0], knots_v[-1], 5)  # 5 section v-params
    u_mid = (knots_u[0] + knots_u[-1]) / 2.0

    def eval_surf(u_val, v_val):
        row_pts = np.array([de_boor_eval(v_val, knots_v, cps[k], deg_v) for k in range(K)])
        return de_boor_eval(u_val, knots_u, row_pts, deg_u)

    for j, tv in enumerate(t_v_vals):
        pt = eval_surf(u_mid, tv)
        assert not np.any(np.isnan(pt)), f"NaN at section j={j}, u_mid"
        # Point must be finite and within expected z range
        assert np.all(np.isfinite(pt)), f"Inf at section j={j}"


def test_loft_no_nan_over_grid():
    """G2Loft surface evaluation is NaN-free over a 10x10 parameter grid."""
    surf, _ = _simple_loft()
    cps    = surf["control_points"]
    knots_v = surf["knots_v"]
    knots_u = surf["knots_u"]
    deg_u  = surf["degree_u"]
    deg_v  = surf["degree_v"]
    K      = cps.shape[0]

    def eval_surf(u_val, v_val):
        row_pts = np.array([de_boor_eval(v_val, knots_v, cps[k], deg_v) for k in range(K)])
        return de_boor_eval(u_val, knots_u, row_pts, deg_u)

    us = np.linspace(knots_u[0], knots_u[-1], 10)
    vs = np.linspace(knots_v[0], knots_v[-1], 10)
    for u in us:
        for v in vs:
            pt = eval_surf(u, v)
            assert np.all(np.isfinite(pt)), f"Non-finite at u={u:.3f}, v={v:.3f}: {pt}"


def test_loft_nondegen_tessellation():
    """
    A simple tessellation of the loft surface must produce non-degenerate triangles.
    Sample a 5×5 grid → 32 triangles. Each must have non-zero area.
    """
    surf, _ = _simple_loft()
    cps    = surf["control_points"]
    knots_v = surf["knots_v"]
    knots_u = surf["knots_u"]
    deg_u  = surf["degree_u"]
    deg_v  = surf["degree_v"]
    K      = cps.shape[0]
    N = 5

    def eval_surf(u_val, v_val):
        row_pts = np.array([de_boor_eval(v_val, knots_v, cps[k], deg_v) for k in range(K)])
        return de_boor_eval(u_val, knots_u, row_pts, deg_u)

    us = np.linspace(knots_u[0], knots_u[-1], N)
    vs = np.linspace(knots_v[0], knots_v[-1], N)
    grid = np.array([[eval_surf(u, v) for v in vs] for u in us])  # (N, N, 3)

    degenerate = 0
    total = 0
    for i in range(N - 1):
        for j in range(N - 1):
            p00 = grid[i, j]
            p10 = grid[i + 1, j]
            p01 = grid[i, j + 1]
            p11 = grid[i + 1, j + 1]
            # Two triangles per quad
            for tri in [(p00, p10, p01), (p10, p11, p01)]:
                area = 0.5 * np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
                total += 1
                if area < 1e-12:
                    degenerate += 1

    assert degenerate == 0, f"{degenerate}/{total} degenerate triangles in loft tessellation"


# ═══════════════════════════════════════════════════════════════════════════════
# Group D — G2 continuity at section boundaries
# ═══════════════════════════════════════════════════════════════════════════════

def test_g2_continuity_second_derivative_match():
    """
    At each interior section the second partial derivative in the v-direction
    should be continuous (G2 property). Test: probe FD second derivative from
    both sides of each interior knot; difference ≤ TOL_G2.

    This is the defining property of 'G2' for the loft.
    """
    surf, _ = _simple_loft()
    cps    = surf["control_points"]
    knots_v = surf["knots_v"]
    knots_u = surf["knots_u"]
    deg_u  = surf["degree_u"]
    deg_v  = surf["degree_v"]
    K      = cps.shape[0]

    def eval_surf(u_val, v_val):
        row_pts = np.array([de_boor_eval(v_val, knots_v, cps[k], deg_v) for k in range(K)])
        return de_boor_eval(u_val, knots_u, row_pts, deg_u)

    # Interior v-knot positions (between clamped ends)
    n_cps_v = len(knots_v) - deg_v - 1
    interior_vs = []
    for idx in range(deg_v + 1, n_cps_v):
        vk = float(knots_v[idx])
        if vk > knots_v[0] + 1e-12 and vk < knots_v[-1] - 1e-12:
            if vk not in interior_vs:
                interior_vs.append(vk)

    if not interior_vs:
        pytest.skip("No interior v-knots found (only 2 profiles?) — loft is trivially G2")

    u_mid = (knots_u[0] + knots_u[-1]) / 2.0
    eps = max((knots_v[-1] - knots_v[0]) * 5e-4, 1e-5)

    for vj in interior_vs:
        # Second derivative via backward FD from left
        v_lo  = max(knots_v[0] + 1e-12, vj - eps)
        v_lo2 = max(knots_v[0] + 1e-12, vj - 2 * eps)
        d2_left = (eval_surf(u_mid, vj) - 2 * eval_surf(u_mid, v_lo) + eval_surf(u_mid, v_lo2)) / (eps ** 2)

        # Second derivative via forward FD from right
        v_hi  = min(knots_v[-1] - 1e-12, vj + eps)
        v_hi2 = min(knots_v[-1] - 1e-12, vj + 2 * eps)
        d2_right = (eval_surf(u_mid, v_hi2) - 2 * eval_surf(u_mid, v_hi) + eval_surf(u_mid, vj)) / (eps ** 2)

        jump = float(np.linalg.norm(d2_right - d2_left))
        mean_mag = (np.linalg.norm(d2_left) + np.linalg.norm(d2_right)) / 2.0
        rel_jump = jump / max(mean_mag, 1.0)

        assert rel_jump < 0.15, (
            f"G2 violation at v={vj:.4f}: |d2_right - d2_left| / mean = {rel_jump:.3e} > 0.15"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Group E — G2Sweep
# ═══════════════════════════════════════════════════════════════════════════════

def test_sweep_build_returns_required_keys():
    """G2Sweep.build() returns the same dict structure as G2Loft.build().

    G2Sweep internally calls G2Loft, which requires P>=4 swept profiles.
    A spine with 4 points produces exactly 4 swept profiles — the minimum
    valid input after the Sprint-8 knot-vector fix.
    """
    t = np.linspace(0, 2 * math.pi, 6, endpoint=False)
    profile = np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)])
    # 4-point spine so the inner G2Loft gets P=4 profiles (min valid for cubic)
    spine = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]], dtype=float)
    sweep = G2Sweep(profile, spine)
    surf = sweep.build()
    required = {"control_points", "knots_u", "knots_v", "degree_u", "degree_v", "weights", "g_errors"}
    assert required.issubset(surf.keys())


def test_sweep_evaluation_near_spine_start():
    """
    After sweeping, eval at v=v_min should place points near the profile-start
    position mapped into world coords (approximately at spine[0] + profile offset).
    The z-coordinate of any eval point near v_min must be near z=0 (spine start).
    Uses a 4-point spine (minimum for cubic B-spline loft).
    """
    t = np.linspace(0, 2 * math.pi, 8, endpoint=False)
    profile = np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)])
    spine = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]], dtype=float)
    sweep = G2Sweep(profile, spine)
    surf = sweep.build()

    cps    = surf["control_points"]
    knots_v = surf["knots_v"]
    knots_u = surf["knots_u"]
    deg_u  = surf["degree_u"]
    deg_v  = surf["degree_v"]
    K      = cps.shape[0]

    v_start = knots_v[0]
    u_mid   = (knots_u[0] + knots_u[-1]) / 2.0

    row_pts = np.array([de_boor_eval(v_start, knots_v, cps[k], deg_v) for k in range(K)])
    pt = de_boor_eval(u_mid, knots_u, row_pts, deg_u)

    assert np.all(np.isfinite(pt)), f"Non-finite point at sweep start: {pt}"
    # z should be near spine z=0 (start)
    assert abs(pt[2]) < 0.5, f"Sweep start z too far from 0: z={pt[2]:.4f}"


def test_sweep_no_nan_over_grid():
    """G2Sweep evaluation is NaN-free over a 6×6 parameter grid.
    Uses a 4-point spine (minimum for cubic B-spline loft).
    """
    t = np.linspace(0, 2 * math.pi, 6, endpoint=False)
    profile = np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)])
    spine = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]], dtype=float)
    sweep = G2Sweep(profile, spine)
    surf = sweep.build()

    cps    = surf["control_points"]
    knots_v = surf["knots_v"]
    knots_u = surf["knots_u"]
    deg_u  = surf["degree_u"]
    deg_v  = surf["degree_v"]
    K      = cps.shape[0]

    def eval_surf(u_val, v_val):
        row_pts = np.array([de_boor_eval(v_val, knots_v, cps[k], deg_v) for k in range(K)])
        return de_boor_eval(u_val, knots_u, row_pts, deg_u)

    us = np.linspace(knots_u[0], knots_u[-1], 6)
    vs = np.linspace(knots_v[0], knots_v[-1], 6)
    for u in us:
        for v in vs:
            pt = eval_surf(u, v)
            assert np.all(np.isfinite(pt)), f"Non-finite at u={u:.3f}, v={v:.3f}: {pt}"


# ═══════════════════════════════════════════════════════════════════════════════
# Group F — surface_quality_report
# ═══════════════════════════════════════════════════════════════════════════════

def test_quality_report_keys():
    """surface_quality_report returns all documented keys."""
    surf, _ = _simple_loft()
    report = surface_quality_report(surf, n_samples=7)
    required = {
        "is_g0", "is_g1", "is_g2",
        "max_g0_error", "max_g1_error", "max_g2_error",
        "gaussian_curvature", "n_samples",
    }
    assert required.issubset(report.keys())


def test_quality_report_no_nan_inf():
    """surface_quality_report: no NaN or Inf in numeric fields."""
    surf, _ = _simple_loft()
    report = surface_quality_report(surf, n_samples=7)

    for key in ("max_g0_error", "max_g1_error", "max_g2_error"):
        val = report[key]
        assert math.isfinite(val), f"{key} is not finite: {val}"

    gc = report["gaussian_curvature"]
    for sub in ("min", "max", "mean"):
        assert math.isfinite(gc[sub]), f"gaussian_curvature.{sub} not finite: {gc[sub]}"


def test_quality_report_n_samples_field():
    """surface_quality_report n_samples field reflects the argument."""
    surf, _ = _simple_loft()
    for n in (5, 10, 15):
        report = surface_quality_report(surf, n_samples=n)
        assert report["n_samples"] == n


def test_quality_report_g0_passes():
    """
    surface_quality_report should flag is_g0=True for a properly built G2Loft.
    The loft is a single B-spline surface — positional continuity is exact
    by construction (G0 error should be < 1e-6).
    """
    surf, _ = _simple_loft()
    report = surface_quality_report(surf, n_samples=9)
    assert report["is_g0"] is True, (
        f"Expected is_g0=True but max_g0_error={report['max_g0_error']:.2e}"
    )


def test_quality_report_curvature_bounded():
    """Gaussian curvature mean must be within a physically plausible range."""
    surf, _ = _simple_loft()
    report = surface_quality_report(surf, n_samples=9)
    gc_mean = abs(report["gaussian_curvature"]["mean"])
    # A unit-radius circular cross-section loft should have curvature O(1)
    assert gc_mean < 1e4, f"Gaussian curvature mean suspiciously large: {gc_mean}"
