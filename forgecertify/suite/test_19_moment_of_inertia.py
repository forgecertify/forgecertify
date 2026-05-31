"""
Category 19: Moment of Inertia / Inertia Tensor.

Every test here verifies that the kernel's inertia_tensor() method returns
mathematically correct values for unit density (ρ = 1).

Analytic reference formulas (unit density, about centroid)
----------------------------------------------------------
Box(a, b, c):
    I_xx = V(b²+c²)/12       V = a·b·c
    I_yy = V(a²+c²)/12
    I_zz = V(a²+b²)/12
    off-diagonals = 0 (axis-aligned primitive)

Sphere(r):
    I_xx = I_yy = I_zz = 2Vr²/5    V = (4/3)πr³
    off-diagonals = 0 (spherical symmetry)

Cylinder(r, h), axis along Z:
    I_xx = I_yy = V(3r²+h²)/12     V = πr²h
    I_zz = Vr²/2
    off-diagonals = 0 (axial symmetry)

Parallel-axis theorem (inverse Steiner):
    I_origin = I_cm + M·diag(cy²+cz², cx²+cz², cx²+cy²)
    (off-diagonal signs flip)

Inertia is additive for disjoint bodies about a common reference point.

Scale law: Scaling all dimensions by k → I scales by k⁵
(volume ~ k³, moment-arm-squared ~ k²).

Tolerances
----------
REL_TOL_EXACT  (1e-5) for box (polyhedral mesh — exact computation).
REL_TOL_CURVED (2e-2) for sphere/cylinder (tessellation-approximate, ~1-2%).
ABS_TOL_OFFDIAG (1e-4) for expected-zero off-diagonal terms.
"""
from __future__ import annotations

import importlib.util as _ilu
import math
import pathlib as _pl

import numpy as np
import pytest

pytestmark = [pytest.mark.forgekernel_only]
# ── Load tolerance constants from conftest ─────────────────────────────────────
_conftest_path = _pl.Path(__file__).parent / "conftest.py"
_conftest_spec = _ilu.spec_from_file_location("_forge_conftest_19", _conftest_path)
_conftest_mod  = _ilu.module_from_spec(_conftest_spec)
_conftest_spec.loader.exec_module(_conftest_mod)
REL_TOL_VOLUME  = _conftest_mod.REL_TOL_VOLUME
REL_TOL_BOOLEAN = _conftest_mod.REL_TOL_BOOLEAN
del _ilu, _pl, _conftest_path, _conftest_spec, _conftest_mod

REL_TOL_EXACT   = 1e-5   # box (polyhedral mesh, exact)
REL_TOL_CURVED  = 2e-2   # sphere / cylinder (tessellation)
ABS_TOL_OFFDIAG = 1e-4   # terms expected to be zero


# ── Fixtures & helpers ─────────────────────────────────────────────────────────

@pytest.fixture
def session():
    from forgecad.kernel.forge_kernel_boolean import get_session
    return get_session()


def _inertia(session, body_id: str, about_centroid: bool = True):
    """Return 3×3 inertia tensor as a flat (I_xx,I_yy,I_zz,I_xy,I_xz,I_yz) tuple."""
    I = session.get_body(body_id)["inertia_tensor"]
    return I


def _ivals(I):
    """Extract principal and off-diagonal values from 3×3 list."""
    Ixx, Iyy, Izz = I[0][0], I[1][1], I[2][2]
    Ixy, Ixz, Iyz = I[0][1], I[0][2], I[1][2]
    return Ixx, Iyy, Izz, Ixy, Ixz, Iyz


def _rel(a, e):
    return abs(a - e) / max(abs(e), 1e-30)


def _assert_rel(a, e, tol, label):
    __tracebackhide__ = True
    err = _rel(a, e)
    assert err < tol, (
        f"{label}: got {a:.10g}, expected {e:.10g} (rel err {err:.2e} > tol {tol:.2e})"
    )


def _assert_abs(a, e, tol, label):
    __tracebackhide__ = True
    err = abs(a - e)
    assert err < tol, (
        f"{label}: got {a:.10g}, expected {e:.10g} (abs err {err:.2e} > tol {tol:.2e})"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — Box inertia tensor (exact polyhedral computation)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_box_ixx(session):
    """Box(6,8,10): I_xx = V*(b²+c²)/12 — exact polyhedral mesh."""
    a, b, c = 6.0, 8.0, 10.0
    bid = session.create_box(a, b, c)["id"]
    I = _inertia(session, bid)
    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _ivals(I)
    V = a * b * c
    expected = V * (b**2 + c**2) / 12.0
    _assert_rel(Ixx, expected, REL_TOL_EXACT, "box I_xx")


@pytest.mark.analytical
def test_box_iyy(session):
    """Box(6,8,10): I_yy = V*(a²+c²)/12."""
    a, b, c = 6.0, 8.0, 10.0
    bid = session.create_box(a, b, c)["id"]
    I = _inertia(session, bid)
    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _ivals(I)
    V = a * b * c
    expected = V * (a**2 + c**2) / 12.0
    _assert_rel(Iyy, expected, REL_TOL_EXACT, "box I_yy")


@pytest.mark.analytical
def test_box_izz(session):
    """Box(6,8,10): I_zz = V*(a²+b²)/12."""
    a, b, c = 6.0, 8.0, 10.0
    bid = session.create_box(a, b, c)["id"]
    I = _inertia(session, bid)
    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _ivals(I)
    V = a * b * c
    expected = V * (a**2 + b**2) / 12.0
    _assert_rel(Izz, expected, REL_TOL_EXACT, "box I_zz")


@pytest.mark.analytical
def test_box_off_diagonal_zero(session):
    """Axis-aligned box: all off-diagonal inertia terms must be exactly zero."""
    bid = session.create_box(5.0, 7.0, 11.0)["id"]
    I = _inertia(session, bid)
    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _ivals(I)
    _assert_abs(Ixy, 0.0, ABS_TOL_OFFDIAG, "box I_xy")
    _assert_abs(Ixz, 0.0, ABS_TOL_OFFDIAG, "box I_xz")
    _assert_abs(Iyz, 0.0, ABS_TOL_OFFDIAG, "box I_yz")


@pytest.mark.analytical
def test_cube_inertia_isotropic(session):
    """Cube(a,a,a): I_xx = I_yy = I_zz = V*a²/6 (isotropic)."""
    a = 5.0
    bid = session.create_box(a, a, a)["id"]
    I = _inertia(session, bid)
    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _ivals(I)
    V = a**3
    expected = V * (a**2 + a**2) / 12.0  # = V * a² / 6
    _assert_rel(Ixx, expected, REL_TOL_EXACT, "cube I_xx")
    _assert_rel(Iyy, expected, REL_TOL_EXACT, "cube I_yy")
    _assert_rel(Izz, expected, REL_TOL_EXACT, "cube I_zz")


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — Sphere inertia tensor (tessellation-approximate)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_sphere_isotropic(session):
    """Sphere(r=5): I_xx = I_yy = I_zz = 2Vr²/5 (isotropic)."""
    r = 5.0
    bid = session.create_sphere(r)["id"]
    I = _inertia(session, bid)
    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _ivals(I)
    V = (4.0 / 3.0) * math.pi * r**3
    expected = 2.0 * V * r**2 / 5.0
    _assert_rel(Ixx, expected, REL_TOL_CURVED, "sphere I_xx")
    _assert_rel(Iyy, expected, REL_TOL_CURVED, "sphere I_yy")
    _assert_rel(Izz, expected, REL_TOL_CURVED, "sphere I_zz")


@pytest.mark.analytical
def test_sphere_off_diagonal_zero(session):
    """Sphere at origin: all off-diagonal terms ≈ 0 (spherical symmetry)."""
    bid = session.create_sphere(4.0)["id"]
    I = _inertia(session, bid)
    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _ivals(I)
    # Use a generous absolute tolerance relative to Ixx
    tol = REL_TOL_CURVED * I[0][0]
    _assert_abs(Ixy, 0.0, tol, "sphere I_xy")
    _assert_abs(Ixz, 0.0, tol, "sphere I_xz")
    _assert_abs(Iyz, 0.0, tol, "sphere I_yz")


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — Cylinder inertia tensor (tessellation-approximate)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_cylinder_ixx_iyy(session):
    """Cylinder(r=4,h=10): I_xx = I_yy = V*(3r²+h²)/12."""
    r, h = 4.0, 10.0
    bid = session.create_cylinder(h, r)["id"]
    I = _inertia(session, bid)
    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _ivals(I)
    V = math.pi * r**2 * h
    expected_trans = V * (3.0 * r**2 + h**2) / 12.0
    _assert_rel(Ixx, expected_trans, REL_TOL_CURVED, "cylinder I_xx")
    _assert_rel(Iyy, expected_trans, REL_TOL_CURVED, "cylinder I_yy")


@pytest.mark.analytical
def test_cylinder_izz(session):
    """Cylinder(r=4,h=10): I_zz = V*r²/2 (axial moment)."""
    r, h = 4.0, 10.0
    bid = session.create_cylinder(h, r)["id"]
    I = _inertia(session, bid)
    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _ivals(I)
    V = math.pi * r**2 * h
    expected_axial = V * r**2 / 2.0
    _assert_rel(Izz, expected_axial, REL_TOL_CURVED, "cylinder I_zz")


@pytest.mark.analytical
def test_cylinder_izz_less_than_ixx(session):
    """For a tall cylinder, I_zz < I_xx (axial moment < transverse moment)."""
    r, h = 2.0, 20.0   # very tall
    bid = session.create_cylinder(h, r)["id"]
    I = _inertia(session, bid)
    Ixx, Iyy, Izz, _, _, _ = _ivals(I)
    assert Izz < Ixx, (
        f"tall cylinder: I_zz ({Izz:.4g}) should be < I_xx ({Ixx:.4g})"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — Tensor structural properties
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_tensor_symmetric_box(session):
    """Inertia tensor must be symmetric: I[i][j] == I[j][i]."""
    bid = session.create_box(3.0, 7.0, 11.0)["id"]
    I = _inertia(session, bid)
    assert abs(I[0][1] - I[1][0]) < 1e-12, "I[0][1] != I[1][0]"
    assert abs(I[0][2] - I[2][0]) < 1e-12, "I[0][2] != I[2][0]"
    assert abs(I[1][2] - I[2][1]) < 1e-12, "I[1][2] != I[2][1]"


@pytest.mark.analytical
def test_tensor_positive_diagonal_box(session):
    """All diagonal entries of the inertia tensor must be strictly positive."""
    bid = session.create_box(5.0, 6.0, 7.0)["id"]
    I = _inertia(session, bid)
    assert I[0][0] > 0.0, f"I_xx = {I[0][0]} not positive"
    assert I[1][1] > 0.0, f"I_yy = {I[1][1]} not positive"
    assert I[2][2] > 0.0, f"I_zz = {I[2][2]} not positive"


@pytest.mark.analytical
def test_tensor_positive_diagonal_sphere(session):
    """Sphere inertia principal moments must all be positive."""
    bid = session.create_sphere(3.0)["id"]
    I = _inertia(session, bid)
    assert I[0][0] > 0.0 and I[1][1] > 0.0 and I[2][2] > 0.0, (
        "sphere inertia diagonal has non-positive entry"
    )


@pytest.mark.analytical
def test_triangle_inequality_principal_moments(session):
    """Each principal moment ≤ sum of the other two (triangle inequality for I)."""
    bid = session.create_box(3.0, 5.0, 7.0)["id"]
    I = _inertia(session, bid)
    Ixx, Iyy, Izz = I[0][0], I[1][1], I[2][2]
    assert Ixx <= Iyy + Izz + 1e-9, f"I_xx ({Ixx}) > I_yy + I_zz ({Iyy+Izz})"
    assert Iyy <= Ixx + Izz + 1e-9, f"I_yy ({Iyy}) > I_xx + I_zz ({Ixx+Izz})"
    assert Izz <= Ixx + Iyy + 1e-9, f"I_zz ({Izz}) > I_xx + I_yy ({Ixx+Iyy})"


# ══════════════════════════════════════════════════════════════════════════════
# Group 5 — Scale law, parallel-axis theorem, additivity
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_scale_law_k5(session):
    """Scaling a box by k scales the inertia tensor by k⁵ (V~k³, r²~k²)."""
    k = 3.0
    b1 = session.create_box(2.0, 3.0, 4.0)["id"]
    b2 = session.create_box(2.0*k, 3.0*k, 4.0*k)["id"]
    I1 = _inertia(session, b1)
    I2 = _inertia(session, b2)
    # I_xx should scale by k⁵
    ratio = I2[0][0] / I1[0][0]
    _assert_rel(ratio, k**5, REL_TOL_EXACT,
                f"inertia scale law k={k}: I_xx ratio expected k^5={k**5}")


@pytest.mark.analytical
def test_parallel_axis_theorem_box(session):
    """I_origin = I_cm + M*(cy²+cz², cx²+cz², cx²+cy²) for a box.

    Approach: compute I about origin directly (about_centroid=False) and
    compare to I_cm + Steiner correction using the known centroid position.
    """
    a, b, c = 4.0, 6.0, 8.0
    bid = session.create_box(a, b, c)["id"]
    body = session.get_body(bid)

    V   = body["volume"]
    cx, cy, cz = body["centroid"]

    # I about centroid (default)
    I_cm_list = body["inertia_tensor"]
    I_cm = np.array(I_cm_list)

    # I about origin (about_centroid=False)
    b_obj = session.registry.get(bid)
    I_org_list = b_obj.inertia_tensor(about_centroid=False)
    I_org = np.array(I_org_list)

    # Steiner correction: I_org = I_cm + M * D
    M = V   # unit density
    D = np.array([
        [cy*cy + cz*cz, -cx*cy,         -cx*cz        ],
        [-cx*cy,         cx*cx + cz*cz,  -cy*cz        ],
        [-cx*cz,         -cy*cz,          cx*cx + cy*cy],
    ])
    I_expected = I_cm + M * D

    for i in range(3):
        for j in range(3):
            _assert_rel(
                float(I_org[i, j]), float(I_expected[i, j]),
                REL_TOL_EXACT,
                f"parallel-axis theorem I_org[{i},{j}]",
            )


@pytest.mark.analytical
def test_translation_does_not_change_I_cm(session):
    """Translating a box does NOT change its inertia about its own centroid."""
    bid = session.create_box(5.0, 5.0, 5.0)["id"]
    I_before = _inertia(session, bid)

    session.translate(bid, 100.0, 200.0, 300.0)
    I_after = _inertia(session, bid)

    for i in range(3):
        for j in range(3):
            if i == j:
                # Diagonal: use relative tolerance (values are non-zero)
                _assert_rel(
                    float(I_after[i][j]), float(I_before[i][j]),
                    REL_TOL_EXACT,
                    f"I_cm[{i},{j}] changed after translation",
                )
            else:
                # Off-diagonal should be near zero; compare absolutely
                assert abs(float(I_after[i][j])) < ABS_TOL_OFFDIAG, (
                    f"I_cm[{i},{j}] after translation: {I_after[i][j]!r} exceeds {ABS_TOL_OFFDIAG}"
                )


@pytest.mark.analytical
def test_additivity_disjoint_boxes(session):
    """I(A∪B)_about_origin = I_A_about_origin + I_B_about_origin for disjoint bodies.

    Two boxes separated by 200 mm (no overlap). The inertia tensor about the
    origin is an extensive quantity: it sums exactly for disjoint rigid bodies.
    """
    # Box A at origin
    a_id = session.create_box(10.0, 10.0, 10.0)["id"]
    # Box B far away (no overlap)
    b_id = session.create_box(10.0, 10.0, 10.0)["id"]
    session.translate(b_id, 200.0, 0.0, 0.0)

    # Union of A and B
    ab_id = session.boolean_union(a_id, b_id)["id"]

    # Inertia about origin for each component and their union
    a_obj  = session.registry.get(a_id)
    b_obj  = session.registry.get(b_id)
    ab_obj = session.registry.get(ab_id)

    I_a  = np.array(a_obj.inertia_tensor(about_centroid=False))
    I_b  = np.array(b_obj.inertia_tensor(about_centroid=False))
    I_ab = np.array(ab_obj.inertia_tensor(about_centroid=False))

    I_sum = I_a + I_b

    for i in range(3):
        for j in range(3):
            _assert_rel(
                float(I_ab[i, j]), float(I_sum[i, j]),
                1e-3,   # boolean mesh introduces small tessellation error
                f"additivity I_origin[{i},{j}]",
            )
