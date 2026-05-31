"""
Tests for forge_kernel_rbf_deformation.py — RBF mesh deformation and scalar interpolation.
"""
from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest

from forgecad.kernel.forge_kernel_rbf_deformation import (
    RBFDeformationEngine,
    rbf_kernel,
    _rbf_matrix,
    fit_rbf,
    apply_rbf,
    rbf_deform_mesh,
    smooth_deformation_energy,
    rbf_interpolate_scalar,
)

pytestmark = [pytest.mark.forgekernel_only]


# ── helpers ────────────────────────────────────────────────────────────────────

def make_box():
    v = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=float)
    t = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    return v, t


def make_ctrl_pts(n=4):
    """Simple control points: source at corners, destination slightly shifted."""
    base = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
    ], dtype=float)
    src = base[:n]
    dst = src + np.tile([0.1, 0.0, 0.0], (n, 1))
    return src, dst


# ── 1. Module instantiation ────────────────────────────────────────────────────

def test_engine_instantiation():
    eng = RBFDeformationEngine()
    assert eng is not None


# ── 2. rpc_handlers keys ──────────────────────────────────────────────────────

def test_rpc_handlers_keys():
    eng = RBFDeformationEngine()
    handlers = eng.rpc_handlers()
    expected = {
        "rbf.fit",
        "rbf.apply",
        "rbf.deform_mesh",
        "rbf.energy",
        "rbf.interpolate_scalar",
    }
    assert set(handlers.keys()) == expected


def test_rpc_handlers_all_callable():
    eng = RBFDeformationEngine()
    for name, fn in eng.rpc_handlers().items():
        assert callable(fn), f"{name} is not callable"


# ── 3. rbf_kernel values ──────────────────────────────────────────────────────

def test_rbf_kernel_thin_plate_at_zero():
    # r=0 → 0² * log(0 + ε) ≈ 0
    val = rbf_kernel(0.0, "thin_plate_spline")
    assert abs(val) < 1e-3


def test_rbf_kernel_multiquadric():
    val = rbf_kernel(0.0, "multiquadric")
    assert abs(val - 1.0) < 1e-9  # sqrt(0+1) = 1


def test_rbf_kernel_gaussian_zero():
    val = rbf_kernel(0.0, "gaussian")
    assert abs(val - 1.0) < 1e-9  # exp(0) = 1


def test_rbf_kernel_linear():
    val = rbf_kernel(3.0, "linear")
    assert abs(val - 3.0) < 1e-9


def test_rbf_kernel_cubic():
    val = rbf_kernel(2.0, "cubic")
    assert abs(val - 8.0) < 1e-9


def test_rbf_kernel_unknown_raises():
    with pytest.raises(ValueError):
        rbf_kernel(1.0, "unknown_kernel")


# ── 4. _rbf_matrix ────────────────────────────────────────────────────────────

def test_rbf_matrix_shape():
    pts = np.random.rand(5, 3)
    M = _rbf_matrix(pts, "gaussian")
    assert M.shape == (5, 5)


def test_rbf_matrix_symmetric():
    pts = np.random.rand(4, 3)
    M = _rbf_matrix(pts, "thin_plate_spline")
    np.testing.assert_allclose(M, M.T, atol=1e-12)


# ── 5. fit_rbf ────────────────────────────────────────────────────────────────

def test_fit_rbf_returns_correct_keys():
    src, dst = make_ctrl_pts(4)
    result = fit_rbf(src, dst)
    assert "weights" in result
    assert "poly_coeffs" in result
    assert "src_pts" in result
    assert "kernel" in result


def test_fit_rbf_weight_shape():
    src, dst = make_ctrl_pts(4)
    result = fit_rbf(src, dst)
    assert result["weights"].shape == (4, 3)
    assert result["poly_coeffs"].shape == (4, 3)


def test_fit_rbf_bad_shape_raises():
    src = np.random.rand(3, 3)
    dst = np.random.rand(4, 3)
    with pytest.raises(ValueError):
        fit_rbf(src, dst)


def test_fit_rbf_reproduces_control_points():
    src, dst = make_ctrl_pts(4)
    rbf = fit_rbf(src, dst, kernel="gaussian")
    deformed = apply_rbf(src, rbf)
    # The fitted RBF should map src → dst (up to regularization noise)
    np.testing.assert_allclose(deformed, dst, atol=1e-3)


# ── 6. apply_rbf ─────────────────────────────────────────────────────────────

def test_apply_rbf_shape():
    v, _ = make_box()
    src, dst = make_ctrl_pts(4)
    rbf = fit_rbf(src, dst)
    new_v = apply_rbf(v, rbf)
    assert new_v.shape == v.shape


def test_apply_rbf_identity_shift():
    """Pure translation control: all src → src + delta should translate mesh."""
    v, _ = make_box()
    delta = np.array([0.0, 0.0, 5.0])
    src = v.copy()
    dst = v + delta
    rbf = fit_rbf(src, dst, kernel="gaussian")
    new_v = apply_rbf(v, rbf)
    np.testing.assert_allclose(new_v, v + delta, atol=1e-3)


# ── 7. rbf_deform_mesh ────────────────────────────────────────────────────────

def test_rbf_deform_mesh_shape():
    v, t = make_box()
    src, dst = make_ctrl_pts(4)
    new_v, new_t = rbf_deform_mesh(v, t, src, dst)
    assert new_v.shape == v.shape
    assert new_t.shape == t.shape


def test_rbf_deform_mesh_tris_unchanged():
    v, t = make_box()
    src, dst = make_ctrl_pts(4)
    _, new_t = rbf_deform_mesh(v, t, src, dst)
    np.testing.assert_array_equal(new_t, t)


# ── 8. smooth_deformation_energy ─────────────────────────────────────────────

def test_energy_zero_for_identity():
    v, t = make_box()
    e = smooth_deformation_energy(v, v, t)
    assert abs(e) < 1e-10


def test_energy_positive_for_deformation():
    v, t = make_box()
    v_def = v.copy()
    v_def[0] += np.array([0.5, 0.5, 0.5])
    e = smooth_deformation_energy(v, v_def, t)
    assert e > 0.0


# ── 9. rbf_interpolate_scalar ─────────────────────────────────────────────────

def test_interpolate_scalar_shape():
    ctrl = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    vals = np.array([1.0, 2.0, 3.0, 4.0])
    query = np.array([[0.25, 0.25, 0.25], [0.5, 0.0, 0.0]])
    result = rbf_interpolate_scalar(ctrl, vals, query)
    assert result.shape == (2,)


def test_interpolate_scalar_reproduces_at_control():
    ctrl = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    vals = np.array([1.0, 2.0, 3.0, 4.0])
    result = rbf_interpolate_scalar(ctrl, vals, ctrl)
    np.testing.assert_allclose(result, vals, atol=1e-3)


# ── 10. RPC: rbf.fit ──────────────────────────────────────────────────────────

def test_rpc_fit_returns_id():
    eng = RBFDeformationEngine()
    src, dst = make_ctrl_pts(4)
    result = asyncio.run(eng.rpc_handlers()["rbf.fit"]({
        "src_pts": src.tolist(),
        "dst_pts": dst.tolist(),
        "kernel": "gaussian",
    }))
    assert "rbf_id" in result
    assert result["n_ctrl"] == 4


# ── 11. RPC: rbf.apply ────────────────────────────────────────────────────────

def test_rpc_apply_after_fit():
    eng = RBFDeformationEngine()
    src, dst = make_ctrl_pts(4)
    v, _ = make_box()
    fit_result = asyncio.run(eng.rpc_handlers()["rbf.fit"]({
        "src_pts": src.tolist(),
        "dst_pts": dst.tolist(),
    }))
    apply_result = asyncio.run(eng.rpc_handlers()["rbf.apply"]({
        "rbf_id": fit_result["rbf_id"],
        "verts": v.tolist(),
    }))
    assert "verts" in apply_result
    assert len(apply_result["verts"]) == len(v)


def test_rpc_apply_unknown_id():
    eng = RBFDeformationEngine()
    v, _ = make_box()
    result = asyncio.run(eng.rpc_handlers()["rbf.apply"]({
        "rbf_id": "nonexistent-id",
        "verts": v.tolist(),
    }))
    assert "error" in result


# ── 12. RPC: rbf.deform_mesh ─────────────────────────────────────────────────

def test_rpc_deform_mesh_ok():
    eng = RBFDeformationEngine()
    v, t = make_box()
    src, dst = make_ctrl_pts(4)
    result = asyncio.run(eng.rpc_handlers()["rbf.deform_mesh"]({
        "verts": v.tolist(),
        "tris": t.tolist(),
        "src_pts": src.tolist(),
        "dst_pts": dst.tolist(),
        "kernel": "thin_plate_spline",
    }))
    assert "verts" in result
    assert "tris" in result
    assert "rbf_id" in result
    assert len(result["verts"]) == len(v)


# ── 13. RPC: rbf.energy ──────────────────────────────────────────────────────

def test_rpc_energy_zero_identity():
    eng = RBFDeformationEngine()
    v, t = make_box()
    result = asyncio.run(eng.rpc_handlers()["rbf.energy"]({
        "verts_orig": v.tolist(),
        "verts_deformed": v.tolist(),
        "tris": t.tolist(),
    }))
    assert "energy" in result
    assert abs(result["energy"]) < 1e-9


# ── 14. RPC: rbf.interpolate_scalar ──────────────────────────────────────────

def test_rpc_interpolate_scalar_ok():
    eng = RBFDeformationEngine()
    ctrl = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    vals = [1.0, 2.0, 3.0, 4.0]
    query = [[0.5, 0.0, 0.0]]
    result = asyncio.run(eng.rpc_handlers()["rbf.interpolate_scalar"]({
        "control_pts": ctrl,
        "scalar_values": vals,
        "query_pts": query,
    }))
    assert "values" in result
    assert len(result["values"]) == 1


# ── 15. rbf stored after fit ──────────────────────────────────────────────────

def test_rpc_fit_stores_rbf():
    eng = RBFDeformationEngine()
    src, dst = make_ctrl_pts(4)
    r1 = asyncio.run(eng.rpc_handlers()["rbf.fit"]({
        "src_pts": src.tolist(), "dst_pts": dst.tolist(),
    }))
    r2 = asyncio.run(eng.rpc_handlers()["rbf.fit"]({
        "src_pts": src.tolist(), "dst_pts": dst.tolist(),
    }))
    # Two separate fits → two different IDs
    assert r1["rbf_id"] != r2["rbf_id"]
    # Both should still be retrievable
    v, _ = make_box()
    for rid in [r1["rbf_id"], r2["rbf_id"]]:
        res = asyncio.run(eng.rpc_handlers()["rbf.apply"]({
            "rbf_id": rid, "verts": v.tolist(),
        }))
        assert "verts" in res


# ── 16. kernel name stored in rbf dict ───────────────────────────────────────

def test_fit_rbf_kernel_stored():
    src, dst = make_ctrl_pts(4)
    for k in ("thin_plate_spline", "multiquadric", "gaussian", "linear", "cubic"):
        result = fit_rbf(src, dst, kernel=k)
        assert result["kernel"] == k


# ── 17. gaussian decreases with radius ────────────────────────────────────────

def test_gaussian_decreasing():
    vals = [rbf_kernel(r, "gaussian") for r in [0.0, 0.5, 1.0, 2.0]]
    for i in range(len(vals) - 1):
        assert vals[i] > vals[i + 1]


# ── 18. energy positive for twisted deformation ───────────────────────────────

def test_energy_larger_for_bigger_deformation():
    v, t = make_box()
    v_small = v.copy()
    v_small[0] += 0.01
    v_large = v.copy()
    v_large[0] += 1.0
    e_small = smooth_deformation_energy(v, v_small, t)
    e_large = smooth_deformation_energy(v, v_large, t)
    assert e_large > e_small


# ── 19. all supported kernels work in fit_rbf ─────────────────────────────────

def test_all_kernels_in_fit():
    src, dst = make_ctrl_pts(4)
    for k in ("thin_plate_spline", "multiquadric", "gaussian", "linear", "cubic"):
        rbf = fit_rbf(src, dst, kernel=k)
        assert rbf["kernel"] == k


# ── 20. poly_coeffs shape ─────────────────────────────────────────────────────

def test_poly_coeffs_shape():
    src, dst = make_ctrl_pts(5)
    rbf = fit_rbf(src, dst)
    # poly_coeffs should be (4, 3): [const, dx, dy, dz] × [x, y, z]
    assert rbf["poly_coeffs"].shape == (4, 3)
