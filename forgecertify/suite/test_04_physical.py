"""
Category 4: Physical correctness — analytical closed-form verification.

Every test compares a kernel-computed property against the exact analytic
formula for the primitive shape.  All tests are marked ``analytical``.

Groups
------
1  Box     — volume, surface area
2  Cylinder — volume, surface area
3  Sphere   — volume, surface area, relative precision
4  Cone     — volume, area
5  Torus    — volume, surface area
6  Boolean volume arithmetic — disjoint union, half-subtract, inclusion-exclusion
7  Centroid — box, sphere, cylinder, cone, torus (all analytic primitives)

Tolerances
----------
All tolerance constants are imported from conftest.py — the single
authoritative source under manifest coverage.  Do NOT redeclare them here;
any local override would silently bypass the certified tolerance chain.

  ABS_TOL_VOLUME   = 1e-6   mm³  — exact for analytic primitives
  REL_TOL_VOLUME   = 1e-5   0.001 % — large volumes
  ABS_TOL_AREA     = 1e-4   mm²  — exact for analytic primitives
  REL_TOL_AREA     = 1e-4   0.01 %
  ABS_TOL_CENTROID = 1e-6   mm   — exact analytic path
  REL_TOL_BOOLEAN  = 1e-3   0.1 % — mesh-based boolean results
"""
from __future__ import annotations

import base64
import math

import numpy as np
import pytest

# ── Tolerance constants — loaded from the canonical conftest.py ───────────────
# conftest.py defines these constants and is itself under manifest/signature
# coverage.  Loading it by absolute path works whether pytest is invoked from
# the repo root or the test directory — no sys.path dependency.
import importlib.util as _ilu
import pathlib as _pl
_conftest_path = _pl.Path(__file__).parent / "conftest.py"
_conftest_spec = _ilu.spec_from_file_location("_forge_conftest_04", _conftest_path)
_conftest_mod  = _ilu.module_from_spec(_conftest_spec)
_conftest_spec.loader.exec_module(_conftest_mod)
ABS_TOL_VOLUME   = _conftest_mod.ABS_TOL_VOLUME
REL_TOL_VOLUME   = _conftest_mod.REL_TOL_VOLUME
ABS_TOL_AREA     = _conftest_mod.ABS_TOL_AREA
REL_TOL_AREA     = _conftest_mod.REL_TOL_AREA
ABS_TOL_CENTROID = _conftest_mod.ABS_TOL_CENTROID
REL_TOL_BOOLEAN  = _conftest_mod.REL_TOL_BOOLEAN
del _ilu, _pl, _conftest_path, _conftest_spec, _conftest_mod


# ── shared helpers ────────────────────────────────────────────────────────────

def _vol(session, body_id: str) -> float:
    return float(session.get_body(body_id)["volume"])


def _area(session, body_id: str) -> float:
    return float(session.get_body(body_id)["surface_area"])


def _decode_mesh(session, body_id: str):
    """Return (vertices Nx3 float32, triangles Mx3 int32)."""
    raw = session.get_mesh(body_id)
    if "vertices" in raw and "triangles" in raw:
        verts = np.array(raw["vertices"], dtype=np.float32)
        tris  = np.array(raw["triangles"], dtype=np.int32)
    else:
        verts = np.frombuffer(
            base64.b64decode(raw["vertices_b64"]), dtype=np.float32
        ).reshape(-1, 3)
        tris = np.frombuffer(
            base64.b64decode(raw["triangles_b64"]), dtype=np.int32
        ).reshape(-1, 3)
    return verts, tris


def _centroid(session, body_id: str) -> list:
    """Return the centroid of body_id via the kernel's analytic path.

    ``get_body()["centroid"]`` is populated by ``forge_kernel_boolean.py``
    using the exact closed-form formula for each primitive type (box, sphere,
    cylinder, cone, torus) and the divergence-theorem mesh integral for
    boolean results.  The analytic path is always preferred; the mesh path
    is a verified fallback.
    """
    body = session.get_body(body_id)
    if "centroid" not in body:
        raise RuntimeError(
            f"get_body({body_id!r}) did not return a 'centroid' field — "
            "the kernel must expose it for certified physical tests."
        )
    return list(body["centroid"])


def _rel_err(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), 1.0)


def _assert_vol(actual: float, expected: float, label: str = "") -> None:
    """Assert volume matches analytic expectation within ABS_TOL_VOLUME or REL_TOL_VOLUME."""
    __tracebackhide__ = True
    abs_err = abs(actual - expected)
    rel_err = abs_err / max(abs(expected), 1.0)
    # Use absolute tolerance for small volumes, relative for large ones
    if abs(expected) < 1.0:
        assert abs_err < ABS_TOL_VOLUME, (
            f"{label}: volume {actual:.10g} != expected {expected:.10g} "
            f"(abs err {abs_err:.2e} > ABS_TOL_VOLUME={ABS_TOL_VOLUME})"
        )
    else:
        assert rel_err < REL_TOL_VOLUME, (
            f"{label}: volume {actual:.10g} != expected {expected:.10g} "
            f"(rel err {rel_err:.2e} > REL_TOL_VOLUME={REL_TOL_VOLUME})"
        )


def _assert_area(actual: float, expected: float, label: str = "") -> None:
    """Assert surface area matches analytic expectation within ABS_TOL_AREA or REL_TOL_AREA."""
    __tracebackhide__ = True
    abs_err = abs(actual - expected)
    rel_err = abs_err / max(abs(expected), 1.0)
    if abs(expected) < 1.0:
        assert abs_err < ABS_TOL_AREA, (
            f"{label}: area {actual:.10g} != expected {expected:.10g} "
            f"(abs err {abs_err:.2e} > ABS_TOL_AREA={ABS_TOL_AREA})"
        )
    else:
        assert rel_err < REL_TOL_AREA, (
            f"{label}: area {actual:.10g} != expected {expected:.10g} "
            f"(rel err {rel_err:.2e} > REL_TOL_AREA={REL_TOL_AREA})"
        )


def _assert_centroid(actual: list, expected: list, label: str = "") -> None:
    """Assert centroid matches analytic value within ABS_TOL_CENTROID (1e-6 mm)."""
    __tracebackhide__ = True
    for i, (a, e) in enumerate(zip(actual, expected)):
        err = abs(a - e)
        assert err < ABS_TOL_CENTROID, (
            f"{label}: centroid[{i}]={a:.10g} != expected {e:.10g} "
            f"(err {err:.2e} > ABS_TOL_CENTROID={ABS_TOL_CENTROID})"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — Box
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_box_volume_unit(session):
    """1×1×1 box: volume = 1.0 ± ABS_TOL_VOLUME."""
    bid = session.create_box(1.0, 1.0, 1.0)["id"]
    assert abs(_vol(session, bid) - 1.0) < ABS_TOL_VOLUME, (
        f"unit box volume {_vol(session, bid)} != 1.0"
    )


@pytest.mark.analytical
def test_box_volume_rectangle(session):
    """3×4×5 box: volume = 60.0 (REL_TOL)."""
    bid = session.create_box(3.0, 4.0, 5.0)["id"]
    _assert_vol(_vol(session, bid), 60.0, "3×4×5 box")


@pytest.mark.analytical
def test_box_surface_area(session):
    """3×4×5 box: surface area = 2*(12+15+20) = 94.0 (REL_TOL_AREA)."""
    bid  = session.create_box(3.0, 4.0, 5.0)["id"]
    _assert_area(_area(session, bid), 94.0, "3×4×5 box SA")


@pytest.mark.analytical
def test_box_volume_large(session):
    """100×200×300 box: volume = 6,000,000 (REL_TOL)."""
    bid = session.create_box(100.0, 200.0, 300.0)["id"]
    _assert_vol(_vol(session, bid), 6_000_000.0, "100×200×300 box")


@pytest.mark.analytical
def test_box_volume_tiny(session):
    """0.1×0.1×0.1 box: volume = 0.001 ± 1e-6."""
    bid = session.create_box(0.1, 0.1, 0.1)["id"]
    assert abs(_vol(session, bid) - 0.001) < 1e-6, (
        f"tiny box volume {_vol(session, bid)} != 0.001"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — Cylinder
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_cylinder_volume_r1_h1(session):
    """r=1, h=1: volume = π (REL_TOL). Requires analytic_primitives."""
    bid = session.create_cylinder(1.0, 1.0)["id"]
    _assert_vol(_vol(session, bid), math.pi, "cyl r=1 h=1")


@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_cylinder_volume_r5_h10(session):
    """r=5, h=10: volume = 250π (REL_TOL). Requires analytic_primitives."""
    bid = session.create_cylinder(10.0, 5.0)["id"]
    expected = 250.0 * math.pi
    _assert_vol(_vol(session, bid), expected, "cyl r=5 h=10")


@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_cylinder_surface_area(session):
    """r=3, h=7: total area = 2π*3*(3+7) = 60π (REL_TOL_AREA). Requires analytic_primitives."""
    bid      = session.create_cylinder(7.0, 3.0)["id"]
    expected = 2.0 * math.pi * 3.0 * (3.0 + 7.0)
    _assert_area(_area(session, bid), expected, "cyl r=3 h=7 SA")


@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_cylinder_volume_thin_tall(session):
    """r=0.5, h=100: thin-tall cylinder, volume = 25π (REL_TOL). Requires analytic_primitives."""
    bid = session.create_cylinder(100.0, 0.5)["id"]
    _assert_vol(_vol(session, bid), 25.0 * math.pi, "cyl r=0.5 h=100")


@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_cylinder_volume_fat_flat(session):
    """r=50, h=1: wide flat disk, volume = 2500π (REL_TOL). Requires analytic_primitives."""
    bid = session.create_cylinder(1.0, 50.0)["id"]
    _assert_vol(_vol(session, bid), 2500.0 * math.pi, "cyl r=50 h=1")


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — Sphere
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_sphere_volume_r1(session):
    """r=1: volume = (4/3)π (REL_TOL). Requires analytic_primitives."""
    bid = session.create_sphere(1.0)["id"]
    _assert_vol(_vol(session, bid), (4.0 / 3.0) * math.pi, "sphere r=1")


@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_sphere_volume_r10(session):
    """r=10: volume = (4000/3)π (REL_TOL). Requires analytic_primitives."""
    bid = session.create_sphere(10.0)["id"]
    _assert_vol(_vol(session, bid), (4000.0 / 3.0) * math.pi, "sphere r=10")


@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_sphere_surface_area_r1(session):
    """r=1: surface area = 4π (REL_TOL_AREA). Requires analytic_primitives."""
    bid = session.create_sphere(1.0)["id"]
    _assert_area(_area(session, bid), 4.0 * math.pi, "sphere r=1 SA")


@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_sphere_surface_area_r5(session):
    """r=5: surface area = 100π (REL_TOL_AREA). Requires analytic_primitives."""
    bid = session.create_sphere(5.0)["id"]
    _assert_area(_area(session, bid), 100.0 * math.pi, "sphere r=5 SA")


@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_sphere_volume_relative_precision(session):
    """r=7: |computed - analytical| / analytical < 0.001 (0.1%). Requires analytic_primitives."""
    r   = 7.0
    bid = session.create_sphere(r)["id"]
    expected = (4.0 / 3.0) * math.pi * r ** 3
    computed = _vol(session, bid)
    rel_err  = abs(computed - expected) / expected
    assert rel_err < 0.001, (
        f"sphere r=7 relative error {rel_err:.4f} > 0.001; "
        f"computed={computed:.6f} expected={expected:.6f}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — Cone
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_cone_volume_r5_h10(session):
    """r=5, h=10: volume = (1/3)π*25*10 = 250π/3 (REL_TOL). Requires analytic_primitives."""
    bid      = session.create_cone(10.0, 5.0)["id"]
    expected = (1.0 / 3.0) * math.pi * 25.0 * 10.0
    _assert_vol(_vol(session, bid), expected, "cone r=5 h=10")


@pytest.mark.analytical
def test_cone_volume_half_cylinder(session):
    """Cone with same r,h as a cylinder: cone_vol = cylinder_vol / 3."""
    r, h = 6.0, 12.0
    cyl_id  = session.create_cylinder(h, r)["id"]
    cone_id = session.create_cone(h, r)["id"]
    cyl_vol  = _vol(session, cyl_id)
    cone_vol = _vol(session, cone_id)
    err = abs(cone_vol - cyl_vol / 3.0) / (cyl_vol / 3.0)
    assert err < REL_TOL_VOLUME, (
        f"cone/cylinder volume ratio: cone={cone_vol:.6f}, cyl/3={cyl_vol/3:.6f}, "
        f"rel_err={err:.2e}"
    )


@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_cone_total_area(session):
    """r=3, h=4 (3-4-5 triangle): lateral=15π, base=9π, total=24π (REL_TOL_AREA). Requires analytic_primitives."""
    r, h     = 3.0, 4.0
    slant    = math.sqrt(r * r + h * h)   # = 5.0
    lateral  = math.pi * r * slant
    base     = math.pi * r * r
    expected = lateral + base              # = 24π
    bid      = session.create_cone(h, r)["id"]
    _assert_area(_area(session, bid), expected, "cone r=3 h=4 SA")


# ══════════════════════════════════════════════════════════════════════════════
# Group 5 — Torus
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_torus_volume_R10_r2(session):
    """R=10, r=2: volume = 2π²*10*4 = 80π² (REL_TOL). Requires analytic_primitives."""
    R, r     = 10.0, 2.0
    expected = 2.0 * math.pi ** 2 * R * r ** 2
    bid      = session.create_torus(R, r)["id"]
    _assert_vol(_vol(session, bid), expected, "torus R=10 r=2")


@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_torus_surface_area_R10_r2(session):
    """R=10, r=2: surface area = 4π²*10*2 = 80π² (REL_TOL_AREA). Requires analytic_primitives."""
    R, r     = 10.0, 2.0
    expected = 4.0 * math.pi ** 2 * R * r
    bid      = session.create_torus(R, r)["id"]
    _assert_area(_area(session, bid), expected, "torus R=10 r=2 SA")


@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_torus_volume_thin(session):
    """R=20, r=0.5: volume = 2π²*20*0.25 = 10π² (REL_TOL). Requires analytic_primitives."""
    R, r     = 20.0, 0.5
    expected = 2.0 * math.pi ** 2 * R * r ** 2
    bid      = session.create_torus(R, r)["id"]
    _assert_vol(_vol(session, bid), expected, "torus R=20 r=0.5")


# ══════════════════════════════════════════════════════════════════════════════
# Group 6 — Boolean volume arithmetic
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_union_volume_disjoint(session):
    """Two disjoint boxes: union volume = sum of individual volumes ± ABS_TOL_VOLUME."""
    a_id = session.create_box(5.0, 5.0, 5.0)["id"]
    b_id = session.create_box(3.0, 4.0, 5.0)["id"]
    # Translate b far away so there is no overlap
    b_moved = session.translate(b_id, 100.0, 0.0, 0.0)["id"]
    va = _vol(session, a_id)
    vb = _vol(session, b_moved)
    union_id  = session.boolean_union(a_id, b_moved)["id"]
    vu        = _vol(session, union_id)
    assert abs(vu - (va + vb)) < ABS_TOL_VOLUME, (
        f"disjoint union volume {vu:.6f} != {va+vb:.6f} (diff {abs(vu-(va+vb)):.2e})"
    )


@pytest.mark.analytical
def test_subtract_halfbox(session):
    """
    Box(2,4,4) subtract Box(2,4,4) translated +X by 1 (its full half).

    After subtracting a body that covers exactly the right half of the original
    box, the result should have volume = original/2.
    """
    # 2×4×4 box, volume = 32
    a_id = session.create_box(2.0, 4.0, 4.0)["id"]
    # A second identical box shifted right by 1 unit covers the x=[1..2] half
    b_id      = session.create_box(1.0, 4.0, 4.0)["id"]
    b_shifted = session.translate(b_id, 1.0, 0.0, 0.0)["id"]
    va   = _vol(session, a_id)
    res_id  = session.boolean_subtract(a_id, b_shifted)["id"]
    vres    = _vol(session, res_id)
    expected = va / 2.0
    err = abs(vres - expected) / expected
    assert err < REL_TOL_VOLUME, (
        f"half-box subtract: vol={vres:.6f} expected={expected:.6f} rel_err={err:.2e}"
    )


@pytest.mark.analytical
def test_inclusion_exclusion_precise(session):
    """
    Inclusion-exclusion identity: |A∪B| + |A∩B| = |A| + |B|, to within 0.1%.

    A = 10×10×10 box
    B = cylinder h=10 r=4, overlapping A from its centre
    All four volumes are read from the kernel; no analytic values used.
    """
    a_id = session.create_box(10.0, 10.0, 10.0)["id"]
    b_id = session.create_cylinder(10.0, 4.0)["id"]
    # Centre B inside A: A is at [0..10], centre at (5,5,5); translate B by (5,5,0)
    b_inside = session.translate(b_id, 5.0, 5.0, 0.0)["id"]

    va   = _vol(session, a_id)
    vb   = _vol(session, b_inside)
    u_id = session.boolean_union(a_id, b_inside)["id"]
    i_id = session.boolean_intersect(a_id, b_inside)["id"]
    vu   = _vol(session, u_id)
    vi   = _vol(session, i_id)

    lhs = vu + vi
    rhs = va + vb
    err = abs(lhs - rhs) / max(rhs, 1.0)
    assert err < 0.001, (
        f"inclusion-exclusion failed: |A∪B|+|A∩B|={lhs:.6f} != |A|+|B|={rhs:.6f} "
        f"(rel_err={err:.4f})"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 7 — Centroid (all analytic primitives)
# ══════════════════════════════════════════════════════════════════════════════
#
# The kernel's ``get_body()["centroid"]`` field is populated by the analytic
# closed-form formula for each primitive type:
#
#   box(w,h,d)         → (w/2, h/2, d/2)
#   sphere(r)          → (0, 0, 0)
#   cylinder(h, r)     → (0, 0, h/2)
#   cone(h, r)         → (0, 0, h/4)
#   torus(R, r)        → (0, 0, 0)
#
# All five are tested here against the exact analytic expectation using the
# tight ABS_TOL_CENTROID = 1e-6 mm tolerance from conftest.py.

@pytest.mark.analytical
def test_centroid_box_at_origin(session):
    """Box(6,8,10): centroid = (3, 4, 5) exactly (analytic path, ±1e-6 mm)."""
    w, h, d = 6.0, 8.0, 10.0
    bid     = session.create_box(w, h, d)["id"]
    c       = _centroid(session, bid)
    _assert_centroid(c, [w / 2, h / 2, d / 2], "box(6,8,10) centroid")


@pytest.mark.analytical
def test_centroid_sphere_at_origin(session):
    """Sphere(r=5) centred at origin: centroid = (0, 0, 0) (analytic, ±1e-6 mm)."""
    bid = session.create_sphere(5.0)["id"]
    c   = _centroid(session, bid)
    _assert_centroid(c, [0.0, 0.0, 0.0], "sphere(r=5) centroid")


@pytest.mark.analytical
def test_centroid_cylinder(session):
    """Cylinder(h=20, r=5): centroid = (0, 0, h/2) = (0, 0, 10) (analytic, ±1e-6 mm).

    A right circular cylinder with its base at z=0 and axis along +Z has its
    centroid at the geometric midpoint of the axis.
    """
    h, r = 20.0, 5.0
    bid  = session.create_cylinder(h, r)["id"]
    c    = _centroid(session, bid)
    _assert_centroid(c, [0.0, 0.0, h / 2.0], f"cylinder(h={h}, r={r}) centroid")


@pytest.mark.analytical
def test_centroid_cone(session):
    """Cone(h=12, r=4): centroid = (0, 0, h/4) = (0, 0, 3) (analytic, ±1e-6 mm).

    A right circular cone with base at z=0 and apex at z=h has its centroid
    at h/4 above the base — a standard result from integration by thin disks.
    """
    h, r = 12.0, 4.0
    bid  = session.create_cone(h, r)["id"]
    c    = _centroid(session, bid)
    _assert_centroid(c, [0.0, 0.0, h / 4.0], f"cone(h={h}, r={r}) centroid")


@pytest.mark.analytical
def test_centroid_torus(session):
    """Torus(R=10, r=2): centroid = (0, 0, 0) (analytic, ±1e-6 mm).

    A torus is symmetric about the xy-plane and about both x- and y-axes,
    so its centroid is at the origin.
    """
    bid = session.create_torus(10.0, 2.0)["id"]
    c   = _centroid(session, bid)
    _assert_centroid(c, [0.0, 0.0, 0.0], "torus(R=10, r=2) centroid")
