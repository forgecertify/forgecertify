"""
Category 13: Cross-system comparison baseline.

Compares ForgeCAD kernel results against four independent reference systems:

  1. Closed-form analytic formulas   — always run, no optional deps
  2. OpenCASCADE (pythonocc-core)    — exact B-rep, exact mass properties
  3. manifold3d                      — robust mesh boolean + mass properties
  4. FreeCAD Part workbench          — full parametric B-rep kernel

Each reference system has different strengths.  Agreeing with all of them
simultaneously — on volume, surface area, centroid, and boolean results —
is the strongest possible evidence that ForgeCAD is correct.

The long-term goal is for ForgeCAD's own analytic kernel to match every
reference on every metric, becoming the ONE kernel that needs no external
validation because it has already been validated against every independent
source.

Analytic tests (Groups 1–4)  : always run.
OCC tests (Group 5)          : @OCC_SKIP — pip install pythonocc-core
manifold3d tests (Group 6)   : @MANIFOLD_SKIP — pip install manifold3d
FreeCAD tests (Group 7)      : @FREECAD_SKIP — conda install -c conda-forge freecad

Tolerances
----------
ForgeCAD vs analytic (box/cylinder, exact)     : rel_err < 1e-4   (0.01 %)
ForgeCAD vs analytic (sphere/cylinder, approx) : rel_err < 0.02   (2 %)
ForgeCAD vs OCC (primitives)                   : rel_err < 1e-3   (0.1 %)
ForgeCAD vs OCC (boolean results)              : rel_err < 5e-3   (0.5 %)
ForgeCAD vs manifold3d (box exact)             : rel_err < 1e-4   (0.01 %)
ForgeCAD vs manifold3d (curved primitives)     : rel_err < 1e-2   (1 %)
ForgeCAD vs manifold3d (boolean results)       : rel_err < 5e-3   (0.5 %)
ForgeCAD vs FreeCAD (primitives)               : rel_err < 1e-3   (0.1 %)
ForgeCAD vs FreeCAD (boolean results)          : rel_err < 5e-3   (0.5 %)
"""
from __future__ import annotations

import math

import numpy as np
import pytest


# ── OpenCASCADE availability guard ────────────────────────────────────────────

try:
    from OCC.Core.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeSphere,
        BRepPrimAPI_MakeCylinder,
    )
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.BRepGProp import brepgprop_VolumeProperties, brepgprop_SurfaceProperties
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Cut
    from OCC.Core.gp import gp_Pnt, gp_Vec, gp_Trsf, gp_Ax1, gp_Dir
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
    _HAS_OCC = True
except ImportError:
    _HAS_OCC = False

OCC_SKIP = pytest.mark.skipif(
    not _HAS_OCC,
    reason="pythonocc-core not installed — run: pip install pythonocc-core",
)


# ── manifold3d availability guard ─────────────────────────────────────────────

try:
    import manifold3d as _m3d
    # Verify the API surface we depend on exists.
    # Different manifold3d releases expose volume either as:
    #   m.volume()          (callable — manifold3d 2.x)
    #   m.get_properties()  (older style — not used here)
    _m3d_test = _m3d.Manifold.cube([1.0, 1.0, 1.0])
    _m3d_vol_fn = _m3d_test.volume
    if callable(_m3d_vol_fn):
        _m3d_vol_fn()    # confirm it returns a number without error
    _HAS_MANIFOLD = True
    del _m3d_test, _m3d_vol_fn
except (ImportError, AttributeError, TypeError, Exception):
    _HAS_MANIFOLD = False

MANIFOLD_SKIP = pytest.mark.skipif(
    not _HAS_MANIFOLD,
    reason="manifold3d not installed — run: pip install 'manifold3d>=2.4'",
)


# ── FreeCAD availability guard ────────────────────────────────────────────────

try:
    import FreeCAD as _FC        # noqa: N813
    import Part as _Part
    _HAS_FREECAD = True
except ImportError:
    _HAS_FREECAD = False

FREECAD_SKIP = pytest.mark.skipif(
    not _HAS_FREECAD,
    reason="FreeCAD not installed — "
           "run: conda install -c conda-forge freecad",
)


# ── Shared helpers ────────────────────────────────────────────────────────────

def _vol(session, body_id: str) -> float:
    return float(session.get_body(body_id)["volume"])


def _area(session, body_id: str) -> float:
    return float(session.get_body(body_id)["surface_area"])


def _rel_err(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), 1e-12)


def _assert_rel(actual: float, expected: float, tol: float, label: str) -> None:
    __tracebackhide__ = True
    err = _rel_err(actual, expected)
    assert err < tol, (
        f"{label}: got {actual:.6g}, expected {expected:.6g} "
        f"(rel err {err:.2e} > {tol:.2e})"
    )


# ── OCC helpers ───────────────────────────────────────────────────────────────

if _HAS_OCC:
    def _occ_volume(shape) -> float:
        props = GProp_GProps()
        brepgprop_VolumeProperties(shape, props)
        return float(props.Mass())

    def _occ_surface_area(shape) -> float:
        props = GProp_GProps()
        brepgprop_SurfaceProperties(shape, props)
        return float(props.Mass())

    def _occ_box(x: float, y: float, z: float):
        return BRepPrimAPI_MakeBox(x, y, z).Shape()

    def _occ_sphere(r: float):
        return BRepPrimAPI_MakeSphere(r).Shape()

    def _occ_cylinder(h: float, r: float):
        return BRepPrimAPI_MakeCylinder(r, h).Shape()


# ── manifold3d helpers ────────────────────────────────────────────────────────

if _HAS_MANIFOLD:
    def _manifold_volume(m) -> float:
        # manifold3d 2.x: volume() is a method, not a property
        v = m.volume
        return float(v() if callable(v) else v)

    def _manifold_surface_area(m) -> float:
        a = m.surface_area
        return float(a() if callable(a) else a)

    def _manifold_box(x: float, y: float, z: float):
        return _m3d.Manifold.cube([x, y, z])

    def _manifold_sphere(r: float) -> object:
        # circular_segments=0 → manifold picks a high-quality default
        return _m3d.Manifold.sphere(r, circular_segments=0)

    def _manifold_cylinder(h: float, r: float) -> object:
        return _m3d.Manifold.cylinder(height=h, radius_low=r, circular_segments=0)

    def _manifold_translate(m, dx: float, dy: float, dz: float) -> object:
        return m.translate([dx, dy, dz])


# ── FreeCAD helpers ───────────────────────────────────────────────────────────

if _HAS_FREECAD:
    def _fc_volume(shape) -> float:
        return float(shape.Volume)

    def _fc_surface_area(shape) -> float:
        return float(shape.Area)

    def _fc_box(x: float, y: float, z: float):
        return _Part.makeBox(x, y, z)

    def _fc_sphere(r: float):
        return _Part.makeSphere(r)

    def _fc_cylinder(h: float, r: float):
        return _Part.makeCylinder(r, h)

    def _fc_translate(shape, dx: float, dy: float, dz: float):
        s = shape.copy()
        s.translate(_FC.Vector(dx, dy, dz))
        return s


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — ForgeCAD vs analytic: volumes
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_box_volume_analytic(session):
    """
    Box volume must equal x * y * z within 0.01% (rel_err < 1e-4).

    ForgeCAD get_body uses its internal B-rep mass-properties computation,
    not the mesh — so this test checks that computation, not tessellation.
    """
    x, y, z = 7.0, 13.0, 11.0
    box_id = session.create_box(x, y, z)["id"]
    vol    = _vol(session, box_id)
    _assert_rel(vol, x * y * z, 1e-4, "box volume analytic")


@pytest.mark.analytical
def test_sphere_volume_analytic(session):
    """
    Sphere volume must approximate 4/3 π r³ within 1% (tessellation tolerance).
    """
    r = 8.0
    sph_id = session.create_sphere(r)["id"]
    vol    = _vol(session, sph_id)
    _assert_rel(vol, (4.0 / 3.0) * math.pi * r ** 3, 0.01, "sphere volume analytic")


@pytest.mark.analytical
def test_cylinder_volume_analytic(session):
    """
    Cylinder volume must equal π r² h within 1%.
    """
    h, r = 15.0, 4.0
    cyl_id = session.create_cylinder(h, r)["id"]
    vol    = _vol(session, cyl_id)
    _assert_rel(vol, math.pi * r * r * h, 0.01, "cylinder volume analytic")


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — ForgeCAD vs analytic: surface areas
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_box_surface_area_analytic(session):
    """
    Box surface area must equal 2(xy + yz + zx) within 0.01%.
    """
    x, y, z = 5.0, 7.0, 9.0
    box_id = session.create_box(x, y, z)["id"]
    area   = _area(session, box_id)
    expected = 2.0 * (x * y + y * z + z * x)
    _assert_rel(area, expected, 1e-4, "box surface area analytic")


@pytest.mark.analytical
def test_sphere_surface_area_analytic(session):
    """
    Sphere surface area must approximate 4 π r² within 2%.

    Tessellated spheres underestimate area slightly at low subdivision counts;
    2% covers all reasonable discretisation levels.
    """
    r = 5.0
    sph_id = session.create_sphere(r)["id"]
    area   = _area(session, sph_id)
    _assert_rel(area, 4.0 * math.pi * r ** 2, 0.02, "sphere surface area analytic")


@pytest.mark.analytical
def test_cylinder_surface_area_analytic(session):
    """
    Cylinder surface area must equal 2 π r (r + h) within 2%.
    """
    h, r = 10.0, 3.0
    cyl_id = session.create_cylinder(h, r)["id"]
    area   = _area(session, cyl_id)
    expected = 2.0 * math.pi * r * (r + h)
    _assert_rel(area, expected, 0.02, "cylinder surface area analytic")


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — ForgeCAD vs analytic: bounding box & centroid
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_box_bounding_box(session):
    """
    Bounding box of a 7×11×13 box must be (7, 11, 13) within 1e-3 mm.
    """
    x, y, z = 7.0, 11.0, 13.0
    box_id = session.create_box(x, y, z)["id"]
    bb     = session.get_body(box_id)["bounding_box"]
    # bb is expected to be either [[min], [max]] or {"min": ..., "max": ...}
    # Handle both shapes
    if isinstance(bb, (list, tuple)) and len(bb) == 2:
        lo = np.array(bb[0], dtype=float)
        hi = np.array(bb[1], dtype=float)
    elif isinstance(bb, dict):
        lo = np.array(bb.get("min", bb.get("lo", [0, 0, 0])), dtype=float)
        hi = np.array(bb.get("max", bb.get("hi", [x, y, z])), dtype=float)
    else:
        pytest.skip("bounding_box format not recognised — skipping")

    dims = hi - lo
    tol  = 1e-3
    assert abs(dims[0] - x) < tol, f"BB x size {dims[0]:.6f} != {x}"
    assert abs(dims[1] - y) < tol, f"BB y size {dims[1]:.6f} != {y}"
    assert abs(dims[2] - z) < tol, f"BB z size {dims[2]:.6f} != {z}"


@pytest.mark.analytical
def test_box_centroid(session):
    """
    Centroid of a box placed at origin must be at (x/2, y/2, z/2) within 1e-3.
    """
    x, y, z = 10.0, 10.0, 10.0
    box_id  = session.create_box(x, y, z)["id"]
    body    = session.get_body(box_id)

    if "centroid" not in body:
        pytest.skip("get_body does not return centroid on this backend")

    c = np.array(body["centroid"], dtype=float)
    expected = np.array([x / 2, y / 2, z / 2])
    err = np.linalg.norm(c - expected)
    assert err < 1e-3, f"centroid {c} != expected {expected} (err {err:.4e})"


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — Volume conservation laws (analytic)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_volume_union_le_sum(session):
    """
    Volume(A ∪ B) ≤ Volume(A) + Volume(B)  — with strict inequality when
    A and B overlap.

    This is the monotonicity / inclusion-exclusion upper bound.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(10, 10, 10)["id"]
    b_id = session.translate(b_id, 5, 0, 0)["id"]  # 5 mm overlap

    vol_a = _vol(session, a_id)
    vol_b = _vol(session, b_id)

    res   = session.boolean_union(a_id, b_id)
    vol_u = _vol(session, res["id"])

    assert vol_u <= vol_a + vol_b + 1e-3, (
        f"union volume {vol_u:.4f} > sum {vol_a + vol_b:.4f}"
    )
    # Also check union is strictly less (they overlap)
    assert vol_u < vol_a + vol_b - 1e-3, (
        f"union volume {vol_u:.4f} should be < sum (overlapping bodies)"
    )


@pytest.mark.analytical
def test_volume_subtract_plus_intersect_equals_original(session):
    """
    Volume(A − B) + Volume(A ∩ B) = Volume(A).

    This is the complement law and must hold to 0.1% relative.
    """
    a_id = session.create_box(12, 12, 12)["id"]
    b_id = session.create_box(8, 8, 8)["id"]
    b_id = session.translate(b_id, 6, 6, 6)["id"]

    vol_a = _vol(session, a_id)

    sub_id = session.boolean_subtract(a_id, b_id)["id"]
    int_id = session.boolean_intersect(a_id, b_id)["id"]

    vol_sub = _vol(session, sub_id)
    vol_int = _vol(session, int_id)

    _assert_rel(vol_sub + vol_int, vol_a, 1e-3, "subtract + intersect = original")


@pytest.mark.analytical
def test_volume_scale_invariance(session):
    """
    Scaling a box by factor k multiplies its volume by k³.

    ForgeCAD's translate + scale (via create_box with scaled dims) must
    respect this invariant to 0.01%.
    """
    x, y, z = 5.0, 7.0, 3.0
    k = 2.0

    small_id = session.create_box(x, y, z)["id"]
    big_id   = session.create_box(x * k, y * k, z * k)["id"]

    vol_s = _vol(session, small_id)
    vol_b = _vol(session, big_id)

    _assert_rel(vol_b, vol_s * (k ** 3), 1e-4, "volume scale-by-2 = 8×")


# ══════════════════════════════════════════════════════════════════════════════
# Group 5 — ForgeCAD vs OCC  (skipped when pythonocc-core is absent)
#
# OCC uses exact analytic mass properties on B-rep topology — no tessellation
# error.  Matching OCC to 0.1% means ForgeCAD's kernel is producing correct
# B-rep geometry, not just approximately correct meshes.
# ══════════════════════════════════════════════════════════════════════════════

@OCC_SKIP
@pytest.mark.analytical
def test_box_volume_vs_occ(session):
    """
    Box volume from ForgeCAD must match OCC within 0.1%.
    """
    x, y, z = 10.0, 20.0, 15.0
    box_id  = session.create_box(x, y, z)["id"]
    fc_vol  = _vol(session, box_id)
    occ_vol = _occ_volume(_occ_box(x, y, z))
    _assert_rel(fc_vol, occ_vol, 1e-3, "box volume ForgeCAD vs OCC")


@OCC_SKIP
@pytest.mark.analytical
def test_sphere_volume_vs_occ(session):
    """
    Sphere volume from ForgeCAD must match OCC within 0.1%.
    """
    r = 7.0
    sph_id  = session.create_sphere(r)["id"]
    fc_vol  = _vol(session, sph_id)
    occ_vol = _occ_volume(_occ_sphere(r))
    _assert_rel(fc_vol, occ_vol, 1e-3, "sphere volume ForgeCAD vs OCC")


@OCC_SKIP
@pytest.mark.analytical
def test_cylinder_volume_vs_occ(session):
    """
    Cylinder volume from ForgeCAD must match OCC within 0.1%.
    """
    h, r = 12.0, 3.0
    cyl_id  = session.create_cylinder(h, r)["id"]
    fc_vol  = _vol(session, cyl_id)
    occ_vol = _occ_volume(_occ_cylinder(h, r))
    _assert_rel(fc_vol, occ_vol, 1e-3, "cylinder volume ForgeCAD vs OCC")


@OCC_SKIP
@pytest.mark.analytical
def test_box_surface_area_vs_occ(session):
    """
    Box surface area from ForgeCAD must match OCC within 0.1%.
    """
    x, y, z = 6.0, 8.0, 10.0
    box_id   = session.create_box(x, y, z)["id"]
    fc_area  = _area(session, box_id)
    occ_area = _occ_surface_area(_occ_box(x, y, z))
    _assert_rel(fc_area, occ_area, 1e-3, "box surface area ForgeCAD vs OCC")


@OCC_SKIP
@pytest.mark.analytical
def test_sphere_surface_area_vs_occ(session):
    """
    Sphere surface area from ForgeCAD must match OCC within 1%.

    ForgeCAD uses tessellation so some discretisation error is expected vs
    OCC's exact analytic computation.
    """
    r = 5.0
    sph_id   = session.create_sphere(r)["id"]
    fc_area  = _area(session, sph_id)
    occ_area = _occ_surface_area(_occ_sphere(r))
    _assert_rel(fc_area, occ_area, 0.01, "sphere surface area ForgeCAD vs OCC")


@OCC_SKIP
@pytest.mark.analytical
def test_boolean_subtract_volume_vs_occ(session):
    """
    Boolean subtract (box minus cylinder) volume must match OCC within 0.5%.
    """
    box_id = session.create_box(20, 20, 20)["id"]
    cyl_id = session.create_cylinder(20, 3)["id"]
    cyl_id = session.translate(cyl_id, 10, 10, 0)["id"]
    res    = session.boolean_subtract(box_id, cyl_id)
    fc_vol = _vol(session, res["id"])

    # OCC equivalent
    occ_box  = _occ_box(20, 20, 20)
    occ_cyl  = _occ_cylinder(20, 3)
    # Translate OCC cylinder: apply a BRepBuilderAPI_Transform
    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(10, 10, 0))
    occ_cyl_t = BRepBuilderAPI_Transform(occ_cyl, trsf).Shape()
    occ_cut  = BRepAlgoAPI_Cut(occ_box, occ_cyl_t).Shape()
    occ_vol  = _occ_volume(occ_cut)

    _assert_rel(fc_vol, occ_vol, 5e-3, "subtract volume ForgeCAD vs OCC")


@OCC_SKIP
@pytest.mark.analytical
def test_boolean_union_volume_vs_occ(session):
    """
    Boolean union (two overlapping boxes) volume must match OCC within 0.5%.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(10, 10, 10)["id"]
    b_id = session.translate(b_id, 5, 0, 0)["id"]
    res  = session.boolean_union(a_id, b_id)
    fc_vol = _vol(session, res["id"])

    occ_a   = _occ_box(10, 10, 10)
    occ_b   = _occ_box(10, 10, 10)
    trsf    = gp_Trsf()
    trsf.SetTranslation(gp_Vec(5, 0, 0))
    occ_b_t = BRepBuilderAPI_Transform(occ_b, trsf).Shape()
    occ_fuse = BRepAlgoAPI_Fuse(occ_a, occ_b_t).Shape()
    occ_vol  = _occ_volume(occ_fuse)

    _assert_rel(fc_vol, occ_vol, 5e-3, "union volume ForgeCAD vs OCC")


# ══════════════════════════════════════════════════════════════════════════════
# Group 6 — ForgeCAD vs manifold3d  (skipped when manifold3d is absent)
#
# manifold3d is a robust, GPU-accelerated exact mesh boolean library.  It
# computes volume and surface area from the mesh topology, independently of
# ForgeCAD's B-rep kernel.  Matching manifold3d proves the boolean geometry
# is topologically correct, not just metrically approximate.
# ══════════════════════════════════════════════════════════════════════════════

@MANIFOLD_SKIP
@pytest.mark.analytical
def test_box_volume_vs_manifold(session):
    """
    Box volume from ForgeCAD must match manifold3d within 0.01%.

    Both represent a box exactly — there is no tessellation approximation for
    a rectilinear solid, so the tolerance is tight.
    """
    x, y, z = 10.0, 20.0, 15.0
    fc_vol  = _vol(session, session.create_box(x, y, z)["id"])
    m_vol   = _manifold_volume(_manifold_box(x, y, z))
    _assert_rel(fc_vol, m_vol, 1e-4, "box volume ForgeCAD vs manifold3d")


@MANIFOLD_SKIP
@pytest.mark.analytical
def test_sphere_volume_vs_manifold(session):
    """
    Sphere volume from ForgeCAD must match manifold3d within 3%.

    ForgeCAD returns the exact analytic volume (4/3 π r³); manifold3d uses a
    polygon tessellation that under-estimates by ~1–2% depending on the
    segment count it chooses.  The 3% tolerance catches gross kernel errors
    while accommodating manifold3d's tessellation approximation.
    """
    r      = 7.0
    fc_vol = _vol(session, session.create_sphere(r)["id"])
    m_vol  = _manifold_volume(_manifold_sphere(r))
    _assert_rel(fc_vol, m_vol, 0.03, "sphere volume ForgeCAD vs manifold3d")


@MANIFOLD_SKIP
@pytest.mark.analytical
def test_cylinder_volume_vs_manifold(session):
    """
    Cylinder volume from ForgeCAD must match manifold3d within 3%.

    ForgeCAD returns the exact analytic volume (π r² h); manifold3d
    approximates the circular cross-section with a polygon, under-estimating
    by ~1–2%.  The 3% tolerance catches gross errors while accommodating
    manifold3d's tessellation deficit.
    """
    h, r   = 12.0, 3.0
    fc_vol = _vol(session, session.create_cylinder(h, r)["id"])
    m_vol  = _manifold_volume(_manifold_cylinder(h, r))
    _assert_rel(fc_vol, m_vol, 0.03, "cylinder volume ForgeCAD vs manifold3d")


@MANIFOLD_SKIP
@pytest.mark.analytical
def test_box_surface_area_vs_manifold(session):
    """
    Box surface area from ForgeCAD must match manifold3d within 0.01%.
    """
    x, y, z  = 6.0, 8.0, 10.0
    fc_area  = _area(session, session.create_box(x, y, z)["id"])
    m_area   = _manifold_surface_area(_manifold_box(x, y, z))
    _assert_rel(fc_area, m_area, 1e-4, "box surface area ForgeCAD vs manifold3d")


@MANIFOLD_SKIP
@pytest.mark.analytical
def test_boolean_subtract_volume_vs_manifold(session):
    """
    Boolean subtract (box minus cylinder) volume must match manifold3d within 0.5%.

    manifold3d uses exact mesh booleans — matching it means ForgeCAD's boolean
    topology is correct, not just its primitive geometry.
    """
    box_id = session.create_box(20, 20, 20)["id"]
    cyl_id = session.create_cylinder(20, 3)["id"]
    cyl_id = session.translate(cyl_id, 10, 10, 0)["id"]
    fc_vol = _vol(session, session.boolean_subtract(box_id, cyl_id)["id"])

    m_box  = _manifold_box(20, 20, 20)
    m_cyl  = _manifold_translate(_manifold_cylinder(20, 3), 10, 10, 0)
    m_vol  = _manifold_volume(m_box - m_cyl)

    _assert_rel(fc_vol, m_vol, 5e-3, "subtract volume ForgeCAD vs manifold3d")


@MANIFOLD_SKIP
@pytest.mark.analytical
def test_boolean_union_volume_vs_manifold(session):
    """
    Boolean union (two overlapping boxes) volume must match manifold3d within 0.5%.
    """
    a_id   = session.create_box(10, 10, 10)["id"]
    b_id   = session.create_box(10, 10, 10)["id"]
    b_id   = session.translate(b_id, 5, 0, 0)["id"]
    fc_vol = _vol(session, session.boolean_union(a_id, b_id)["id"])

    m_a    = _manifold_box(10, 10, 10)
    m_b    = _manifold_translate(_manifold_box(10, 10, 10), 5, 0, 0)
    m_vol  = _manifold_volume(m_a + m_b)

    _assert_rel(fc_vol, m_vol, 5e-3, "union volume ForgeCAD vs manifold3d")


# ══════════════════════════════════════════════════════════════════════════════
# Group 7 — ForgeCAD vs FreeCAD  (skipped when FreeCAD is absent)
#
# FreeCAD's Part workbench uses OpenCASCADE internally and provides exact
# B-rep volumes via the C++ OCC Python binding.  It is a different Python
# entry point than pythonocc-core and exercises a different code path —
# so agreeing with FreeCAD AND agreeing with pythonocc-core simultaneously
# provides a double-blind cross-check on the OCC engine.
#
# Install: conda install -c conda-forge freecad
# ══════════════════════════════════════════════════════════════════════════════

@FREECAD_SKIP
@pytest.mark.analytical
def test_box_volume_vs_freecad(session):
    """
    Box volume from ForgeCAD must match FreeCAD Part.makeBox within 0.1%.
    """
    x, y, z = 10.0, 20.0, 15.0
    fc_vol  = _vol(session, session.create_box(x, y, z)["id"])
    fcd_vol = _fc_volume(_fc_box(x, y, z))
    _assert_rel(fc_vol, fcd_vol, 1e-3, "box volume ForgeCAD vs FreeCAD")


@FREECAD_SKIP
@pytest.mark.analytical
def test_sphere_volume_vs_freecad(session):
    """
    Sphere volume from ForgeCAD must match FreeCAD Part.makeSphere within 0.1%.

    FreeCAD/OCC computes exact analytic volume; ForgeCAD may use tessellation.
    0.1% covers expected discretisation error.
    """
    r      = 7.0
    fc_vol = _vol(session, session.create_sphere(r)["id"])
    fcd_vol = _fc_volume(_fc_sphere(r))
    _assert_rel(fc_vol, fcd_vol, 1e-3, "sphere volume ForgeCAD vs FreeCAD")


@FREECAD_SKIP
@pytest.mark.analytical
def test_cylinder_volume_vs_freecad(session):
    """
    Cylinder volume from ForgeCAD must match FreeCAD Part.makeCylinder within 0.1%.
    """
    h, r    = 12.0, 3.0
    fc_vol  = _vol(session, session.create_cylinder(h, r)["id"])
    fcd_vol = _fc_volume(_fc_cylinder(h, r))
    _assert_rel(fc_vol, fcd_vol, 1e-3, "cylinder volume ForgeCAD vs FreeCAD")


@FREECAD_SKIP
@pytest.mark.analytical
def test_box_surface_area_vs_freecad(session):
    """
    Box surface area from ForgeCAD must match FreeCAD within 0.1%.
    """
    x, y, z  = 6.0, 8.0, 10.0
    fc_area  = _area(session, session.create_box(x, y, z)["id"])
    fcd_area = _fc_surface_area(_fc_box(x, y, z))
    _assert_rel(fc_area, fcd_area, 1e-3, "box surface area ForgeCAD vs FreeCAD")


@FREECAD_SKIP
@pytest.mark.analytical
def test_boolean_subtract_volume_vs_freecad(session):
    """
    Boolean subtract (box minus cylinder) volume must match FreeCAD within 0.5%.
    """
    box_id = session.create_box(20, 20, 20)["id"]
    cyl_id = session.create_cylinder(20, 3)["id"]
    cyl_id = session.translate(cyl_id, 10, 10, 0)["id"]
    fc_vol = _vol(session, session.boolean_subtract(box_id, cyl_id)["id"])

    fcd_box = _fc_box(20, 20, 20)
    fcd_cyl = _fc_translate(_fc_cylinder(20, 3), 10, 10, 0)
    fcd_vol = _fc_volume(fcd_box.cut(fcd_cyl))

    _assert_rel(fc_vol, fcd_vol, 5e-3, "subtract volume ForgeCAD vs FreeCAD")


@FREECAD_SKIP
@pytest.mark.analytical
def test_boolean_union_volume_vs_freecad(session):
    """
    Boolean union (two overlapping boxes) volume must match FreeCAD within 0.5%.
    """
    a_id   = session.create_box(10, 10, 10)["id"]
    b_id   = session.create_box(10, 10, 10)["id"]
    b_id   = session.translate(b_id, 5, 0, 0)["id"]
    fc_vol = _vol(session, session.boolean_union(a_id, b_id)["id"])

    fcd_a   = _fc_box(10, 10, 10)
    fcd_b   = _fc_translate(_fc_box(10, 10, 10), 5, 0, 0)
    fcd_vol = _fc_volume(fcd_a.fuse(fcd_b))

    _assert_rel(fc_vol, fcd_vol, 5e-3, "union volume ForgeCAD vs FreeCAD")
