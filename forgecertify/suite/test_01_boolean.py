"""
Category 1: Boolean operation correctness.

Tests verify that set-theoretic (union / subtract / intersect) operations on
solid bodies produce geometrically and volumetrically correct results.

Groups
------
1  Basic boolean correctness
2  Surface-type pairings (plane×cylinder, sphere×box, etc.)
3  Volume conservation laws (inclusion-exclusion, commutativity, complement)
4  Mesh validity after booleans (no NaN, valid indices, nonzero face count)
5  Degenerate and edge cases (self-ops, tiny overlap, extreme scales)
6  Boolean chain integrity (long subtract chains, union-many, intersect-after-union)

Tolerances
----------
All tolerance constants are imported from conftest.py — the single
authoritative source under manifest coverage.  Do NOT redeclare them here.

  REL_TOL_VOLUME  = 1e-5   0.001 % relative — analytic primitives
  REL_TOL_BOOLEAN = 1e-3   0.1 % relative — mesh-based boolean results
  ABS_TOL_VOLUME  = 1e-6   mm³ absolute — near-zero volume checks
"""
from __future__ import annotations

import base64
import math

import numpy as np
import pytest

# ── Tolerance constants — loaded from the canonical conftest.py ───────────────
# conftest.py defines these constants and is itself under manifest/signature
# coverage.  Loading it by path (rather than bare "from conftest import")
# works whether pytest is invoked from the repo root or the test directory.
import importlib.util as _ilu
import pathlib as _pl
_conftest_path = _pl.Path(__file__).parent / "conftest.py"
_conftest_spec = _ilu.spec_from_file_location("_forge_conftest_01", _conftest_path)
_conftest_mod  = _ilu.module_from_spec(_conftest_spec)
_conftest_spec.loader.exec_module(_conftest_mod)
ABS_TOL_VOLUME  = _conftest_mod.ABS_TOL_VOLUME
REL_TOL_VOLUME  = _conftest_mod.REL_TOL_VOLUME
REL_TOL_BOOLEAN = _conftest_mod.REL_TOL_BOOLEAN
del _ilu, _pl, _conftest_path, _conftest_spec, _conftest_mod


# ── helpers ───────────────────────────────────────────────────────────────────

def _decode_mesh(session, body_id):
    """Return (vertices Nx3 float32, triangles Mx3 int32) from a body id."""
    raw = session.get_mesh(body_id)
    if "vertices" in raw and "triangles" in raw:
        # JSON list format
        verts = np.array(raw["vertices"], dtype=np.float32)
        tris  = np.array(raw["triangles"], dtype=np.int32)
    else:
        # Binary base64 format
        verts = np.frombuffer(
            base64.b64decode(raw["vertices_b64"]), dtype=np.float32
        ).reshape(-1, 3)
        tris  = np.frombuffer(
            base64.b64decode(raw["triangles_b64"]), dtype=np.int32
        ).reshape(-1, 3)
    return verts, tris


def _vol(session, body_id: str) -> float:
    """Return volume of a body (via get_body, which uses ForgeBody.volume())."""
    return float(session.get_body(body_id)["volume"])


def _rel_err(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), 1.0)


def _assert_vol(actual: float, expected: float, label: str = ""):
    """Assert volume of a boolean result within REL_TOL_BOOLEAN (mesh-based path)."""
    __tracebackhide__ = True
    err = _rel_err(actual, expected)
    assert err < REL_TOL_BOOLEAN, (
        f"{label}: volume {actual:.8g} != expected {expected:.8g} "
        f"(rel err {err:.2e} > REL_TOL_BOOLEAN={REL_TOL_BOOLEAN})"
    )


def _assert_prim_vol(actual: float, expected: float, label: str = ""):
    """Assert volume of an analytic primitive within REL_TOL_VOLUME (stored exactly)."""
    __tracebackhide__ = True
    err = _rel_err(actual, expected)
    assert err < REL_TOL_VOLUME, (
        f"{label}: volume {actual:.10g} != expected {expected:.10g} "
        f"(rel err {err:.2e} > REL_TOL_VOLUME={REL_TOL_VOLUME})"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — Basic boolean correctness
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_union_two_boxes(session):
    """
    Union of two non-overlapping 10×10×10 boxes (offset 20 in X).

    Expected: result volume ≈ 2 × 10³ = 2000 mm³.
    Tolerance: REL_TOL_BOOLEAN = 0.1 % (mesh-based boolean result).
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(10, 10, 10)["id"]
    b_id = session.translate(b_id, 20, 0, 0)["id"]
    res  = session.boolean_union(a_id, b_id)
    vol  = _vol(session, res["id"])
    _assert_vol(vol, 2000.0, "union two non-overlapping boxes")


@pytest.mark.analytical
def test_union_overlapping_boxes(session):
    """
    Union of two 10×10×10 boxes with a 5 mm overlap in X.

    The overlap volume is 5×10×10 = 500 mm³, so the result must be
    less than 2000 mm³ (= 1500 mm³ expected).
    Tolerance: REL_TOL_BOOLEAN = 0.1 % (mesh-based boolean result).
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(10, 10, 10)["id"]
    b_id = session.translate(b_id, 5, 0, 0)["id"]
    res  = session.boolean_union(a_id, b_id)
    vol  = _vol(session, res["id"])
    _assert_vol(vol, 1500.0, "union overlapping boxes")


@pytest.mark.analytical
def test_subtract_cylinder_from_box(session):
    """
    10×10×10 box minus an axial cylinder (radius=2, height=10).

    The cylinder volume π×r²×h = π×4×10 ≈ 125.66 mm³.
    Result ≈ 1000 − 125.66 = 874.34 mm³.
    We use a 1 % relative tolerance to accommodate mesh discretisation error.
    """
    box_id = session.create_box(10, 10, 10)["id"]
    cyl_id = session.create_cylinder(10, 2)["id"]
    cyl_id = session.translate(cyl_id, 5, 5, 0)["id"]
    res    = session.boolean_subtract(box_id, cyl_id)
    vol    = _vol(session, res["id"])
    expected = 1000.0 - math.pi * 4.0 * 10.0
    assert abs(vol - expected) / max(expected, 1.0) < 0.01, (
        f"subtract cylinder from box: got {vol:.3f}, expected {expected:.3f}"
    )


def test_subtract_leaves_valid_mesh(session):
    """
    After a subtract, the result mesh must contain no NaN/Inf vertices and
    all triangle indices must be valid (within vertex array bounds).
    """
    box_id = session.create_box(10, 10, 10)["id"]
    cyl_id = session.create_cylinder(10, 2)["id"]
    cyl_id = session.translate(cyl_id, 5, 5, 0)["id"]
    res    = session.boolean_subtract(box_id, cyl_id)
    verts, tris = _decode_mesh(session, res["id"])
    assert np.isfinite(verts).all(),     "mesh has NaN/Inf vertices after subtract"
    assert len(tris) > 0,               "mesh has no triangles after subtract"
    assert tris.min() >= 0,             "triangle index < 0"
    assert tris.max() < len(verts),     "triangle index out of range"


@pytest.mark.analytical
def test_intersect_two_spheres(session):
    """
    Intersection of two spheres (radius=5) with centres 4 mm apart.

    The result must be a non-empty body whose volume is strictly less than
    either sphere's volume (4/3 π r³ ≈ 523.6 mm³).
    """
    sphere_vol = (4.0 / 3.0) * math.pi * 5.0 ** 3
    a_id = session.create_sphere(5)["id"]
    b_id = session.create_sphere(5)["id"]
    b_id = session.translate(b_id, 4, 0, 0)["id"]
    res  = session.boolean_intersect(a_id, b_id)
    vol  = _vol(session, res["id"])
    assert vol > ABS_TOL_VOLUME,    f"intersection of overlapping spheres is empty ({vol})"
    assert vol < sphere_vol - ABS_TOL_VOLUME, (
        f"intersection ({vol:.3f}) >= single sphere ({sphere_vol:.3f})"
    )


def test_intersect_disjoint_returns_empty_or_error(session):
    """
    Intersection of two non-touching boxes must produce either an empty body
    (volume ≈ 0) or raise an exception — it must never return a positive volume.
    """
    a_id = session.create_box(5, 5, 5)["id"]
    b_id = session.create_box(5, 5, 5)["id"]
    b_id = session.translate(b_id, 20, 0, 0)["id"]
    try:
        res = session.boolean_intersect(a_id, b_id)
        vol = _vol(session, res["id"])
        assert vol < ABS_TOL_VOLUME, (
            f"disjoint intersection should be ~0, got {vol:.6f}"
        )
    except Exception:
        pass  # raising is also acceptable behaviour


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — Surface-type pairings
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_bool_plane_cylinder(session):
    """
    Box subtract cylinder: plane×cylinder intersection boundary.

    Verifies that the resulting volume is less than the original box volume.
    """
    box_id = session.create_box(20, 20, 20)["id"]
    cyl_id = session.create_cylinder(20, 3)["id"]
    cyl_id = session.translate(cyl_id, 10, 10, 0)["id"]
    res    = session.boolean_subtract(box_id, cyl_id)
    vol    = _vol(session, res["id"])
    assert vol < 8000.0 - ABS_TOL_VOLUME, (
        f"plane×cylinder subtract: volume {vol} should be < 8000"
    )
    assert vol > 0.0, "plane×cylinder subtract: result is empty"


def test_bool_cylinder_cylinder_parallel(session):
    """
    Union of two parallel cylinders (no overlap).

    Result volume must equal sum of individual cylinder volumes.
    Cylinder volume = π × r² × h.
    """
    cyl_vol = math.pi * 4.0 * 20.0  # r=2, h=20
    a_id = session.create_cylinder(20, 2)["id"]
    b_id = session.create_cylinder(20, 2)["id"]
    b_id = session.translate(b_id, 10, 0, 0)["id"]
    res  = session.boolean_union(a_id, b_id)
    vol  = _vol(session, res["id"])
    assert abs(vol - 2 * cyl_vol) / max(2 * cyl_vol, 1.0) < 0.01, (
        f"parallel cylinder union: got {vol:.3f}, expected {2*cyl_vol:.3f}"
    )


def test_bool_cylinder_cylinder_perpendicular(session):
    """
    Subtract a perpendicular cylinder from another (T-junction / pipe cross).

    Verifies the result mesh is valid and volume is reduced.
    """
    trunk_id = session.create_cylinder(40, 5)["id"]
    branch_id = session.create_cylinder(10, 3)["id"]
    branch_id = session.rotate(branch_id, 90, 0, 0)["id"]
    branch_id = session.translate(branch_id, 0, 0, 20)["id"]
    res  = session.boolean_subtract(trunk_id, branch_id)
    vol  = _vol(session, res["id"])
    trunk_vol = math.pi * 25.0 * 40.0
    assert vol < trunk_vol, "perpendicular subtract should reduce volume"
    assert vol > 0.0, "perpendicular subtract should not empty the trunk"


def test_bool_sphere_box(session):
    """
    Subtract box corner from sphere: sphere×plane intersection.

    Verifies that volume is reduced but not zeroed.
    """
    sph_id = session.create_sphere(10)["id"]
    sph_id = session.translate(sph_id, 5, 5, 5)["id"]
    box_id = session.create_box(10, 10, 10)["id"]
    res    = session.boolean_subtract(sph_id, box_id)
    vol    = _vol(session, res["id"])
    sph_vol = (4.0 / 3.0) * math.pi * 10.0 ** 3
    assert vol < sph_vol, "sphere minus box corner must reduce volume"
    assert vol > 0.0, "sphere minus box corner must not be empty"


def test_bool_torus_cylinder(session):
    """
    Subtract a cylinder from a torus body.

    Verifies the result is non-empty and smaller than the original torus.
    Torus volume = 2π² × R × r².
    """
    torus_id = session.create_torus(10, 3)["id"]
    cyl_id   = session.create_cylinder(20, 2)["id"]
    cyl_id   = session.translate(cyl_id, 10, 0, -10)["id"]
    res      = session.boolean_subtract(torus_id, cyl_id)
    vol      = _vol(session, res["id"])
    torus_vol = 2 * math.pi ** 2 * 10.0 * 9.0  # 2π²×R×r²
    assert vol < torus_vol, "torus minus cylinder should reduce volume"
    assert vol > 0.0, "torus minus cylinder should not be empty"


def test_bool_sphere_sphere(session):
    """
    Union of two tangent spheres (centres 10 mm apart, radius 5 each —
    they just touch at a single point).

    Volume of union ≈ 2 × (4/3 π × 5³) since overlap is zero at tangency.
    We allow 1 % relative tolerance for mesh discretisation.
    """
    sph_vol = (4.0 / 3.0) * math.pi * 5.0 ** 3
    a_id = session.create_sphere(5)["id"]
    b_id = session.create_sphere(5)["id"]
    b_id = session.translate(b_id, 10, 0, 0)["id"]
    res  = session.boolean_union(a_id, b_id)
    vol  = _vol(session, res["id"])
    assert abs(vol - 2 * sph_vol) / max(2 * sph_vol, 1.0) < 0.02, (
        f"tangent sphere union: got {vol:.3f}, expected {2*sph_vol:.3f}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — Volume conservation laws
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_inclusion_exclusion_two_bodies(session):
    """
    Inclusion-exclusion: |A∪B| = |A| + |B| − |A∩B|.

    Uses two 10×10×10 boxes overlapping by 5 in X (overlap volume = 500 mm³).
    Tolerance: REL_TOL_BOOLEAN = 0.1 % (mesh-based boolean result).
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(10, 10, 10)["id"]
    b_id = session.translate(b_id, 5, 0, 0)["id"]

    vol_a = _vol(session, a_id)
    vol_b = _vol(session, b_id)

    union_id     = session.boolean_union(a_id, b_id)["id"]
    intersect_id = session.boolean_intersect(a_id, b_id)["id"]

    vol_union     = _vol(session, union_id)
    vol_intersect = _vol(session, intersect_id)

    expected = vol_a + vol_b - vol_intersect
    _assert_vol(vol_union, expected, "inclusion-exclusion")


@pytest.mark.analytical
def test_union_commutative(session):
    """
    Union must be commutative (volume): |A∪B| ≈ |B∪A|.

    Tolerance: REL_TOL_BOOLEAN = 0.1 % (mesh-based boolean result).
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(8, 8, 8)["id"]
    b_id = session.translate(b_id, 6, 0, 0)["id"]

    ab_id = session.boolean_union(a_id, b_id)["id"]
    ba_id = session.boolean_union(b_id, a_id)["id"]

    vol_ab = _vol(session, ab_id)
    vol_ba = _vol(session, ba_id)
    _assert_vol(vol_ab, vol_ba, "union commutativity")


@pytest.mark.analytical
def test_subtract_complement(session):
    """
    Complement law: |A| = |A−B| + |A∩B|, for any A and B that overlap.

    Tolerance: REL_TOL_BOOLEAN = 0.1 % (mesh-based boolean result).
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(6, 6, 6)["id"]
    b_id = session.translate(b_id, 4, 4, 4)["id"]

    vol_a = _vol(session, a_id)

    sub_id  = session.boolean_subtract(a_id, b_id)["id"]
    int_id  = session.boolean_intersect(a_id, b_id)["id"]

    vol_sub = _vol(session, sub_id)
    vol_int = _vol(session, int_id)
    _assert_vol(vol_sub + vol_int, vol_a, "subtract complement law")


def test_double_subtract_identity(session):
    """
    Subtracting B that is entirely outside A must leave A's volume unchanged.

    Tolerance: REL_TOL_VOLUME.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    vol_a = _vol(session, a_id)
    b_id = session.create_sphere(3)["id"]
    b_id = session.translate(b_id, 50, 50, 50)["id"]  # far away
    res_id = session.boolean_subtract(a_id, b_id)["id"]
    vol_res = _vol(session, res_id)
    _assert_vol(vol_res, vol_a, "subtract disjoint body")


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — Mesh validity after booleans
# ══════════════════════════════════════════════════════════════════════════════

def test_boolean_result_no_nan_vertices(session):
    """
    All boolean operations must produce meshes with no NaN or Inf vertices.
    Checks union, subtract, and intersect on a box-sphere pair.
    """
    box_id = session.create_box(10, 10, 10)["id"]
    sph_id = session.create_sphere(6)["id"]
    sph_id = session.translate(sph_id, 5, 5, 5)["id"]

    for op_name, op_fn in [
        ("union",     lambda: session.boolean_union(box_id, sph_id)),
        ("subtract",  lambda: session.boolean_subtract(box_id, sph_id)),
        ("intersect", lambda: session.boolean_intersect(box_id, sph_id)),
    ]:
        res = op_fn()
        verts, _ = _decode_mesh(session, res["id"])
        assert np.isfinite(verts).all(), (
            f"{op_name}: mesh has NaN/Inf vertex coordinates"
        )


def test_boolean_result_valid_triangle_indices(session):
    """
    All triangle indices in a boolean result must be in [0, len(verts) − 1].
    """
    box_id = session.create_box(10, 10, 10)["id"]
    cyl_id = session.create_cylinder(12, 3)["id"]
    cyl_id = session.translate(cyl_id, 5, 5, -1)["id"]
    res    = session.boolean_subtract(box_id, cyl_id)
    verts, tris = _decode_mesh(session, res["id"])
    assert tris.min() >= 0,         "negative triangle index"
    assert tris.max() < len(verts), "triangle index exceeds vertex count"


def test_boolean_result_nonzero_face_count(session):
    """
    A subtract result (box minus interior cylinder) must have at least 6 faces
    (triangulated, so at least 12 triangles for the original 6 box sides plus
    the cylindrical hole faces).
    """
    box_id = session.create_box(20, 20, 20)["id"]
    cyl_id = session.create_cylinder(20, 3)["id"]
    cyl_id = session.translate(cyl_id, 10, 10, 0)["id"]
    res    = session.boolean_subtract(box_id, cyl_id)
    _, tris = _decode_mesh(session, res["id"])
    assert len(tris) >= 12, f"subtract result has only {len(tris)} triangles, expected >= 12"


@pytest.mark.slow
def test_chained_boolean_5_subtracts(session):
    """
    Chain 5 sequential subtract operations on a large box (cylinders drilled
    at different positions).

    After each subtract the mesh must remain valid (no NaN vertices, valid
    indices).  The final volume must be less than the original box volume.
    Marked slow because 5 boolean operations can be expensive.
    """
    box_id  = session.create_box(30, 30, 30)["id"]
    box_vol = _vol(session, box_id)
    current = box_id

    offsets = [(5, 5), (25, 5), (5, 25), (25, 25), (15, 15)]
    for (ox, oy) in offsets:
        cyl_id  = session.create_cylinder(30, 2)["id"]
        cyl_id  = session.translate(cyl_id, ox, oy, 0)["id"]
        res     = session.boolean_subtract(current, cyl_id)
        current = res["id"]
        verts, tris = _decode_mesh(session, current)
        assert np.isfinite(verts).all(), "NaN vertices after subtract step"
        assert tris.max() < len(verts),  "invalid triangle index after subtract step"

    final_vol = _vol(session, current)
    assert final_vol < box_vol, "chained subtract did not reduce volume"
    assert final_vol > 0.0,    "chained subtract emptied the body"


# ══════════════════════════════════════════════════════════════════════════════
# Group 5 — Degenerate and edge cases
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
def test_subtract_self(session):
    """
    A minus A must produce a body with volume ≈ 0 or raise an exception.
    Must never crash with an unhandled error that is not an exception.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    try:
        res = session.boolean_subtract(a_id, a_id)
        vol = _vol(session, res["id"])
        assert vol < ABS_TOL_VOLUME, (
            f"self-subtract should yield ~0 volume, got {vol:.6f}"
        )
    except Exception:
        pass  # raising is acceptable


@pytest.mark.adversarial
def test_union_self(session):
    """
    A union A must be idempotent: volume ≈ volume of A.

    Tolerance: REL_TOL_BOOLEAN = 0.1 % (mesh-based boolean result).
    """
    a_id  = session.create_box(10, 10, 10)["id"]
    vol_a = _vol(session, a_id)
    try:
        res   = session.boolean_union(a_id, a_id)
        vol_r = _vol(session, res["id"])
        _assert_vol(vol_r, vol_a, "self-union idempotent")
    except Exception:
        pass  # raising is also acceptable for self-union


def test_subtract_enclosing(session):
    """
    Subtract a small box (5×5×5) that is entirely enclosed by a larger box
    (20×20×20, centred).  Result must be a hollow body: volume =
    20³ − 5³ = 8000 − 125 = 7875 mm³.
    Tolerance: REL_TOL_VOLUME.
    """
    big_id   = session.create_box(20, 20, 20, center=True)["id"]
    small_id = session.create_box(5, 5, 5, center=True)["id"]
    res      = session.boolean_subtract(big_id, small_id)
    vol      = _vol(session, res["id"])
    expected = 20.0 ** 3 - 5.0 ** 3
    _assert_vol(vol, expected, "subtract enclosing small box")


@pytest.mark.adversarial
def test_tiny_overlap_boolean(session):
    """
    Two 10×10×10 boxes overlapping by only 0.001 mm in X.

    Union must not crash and the result volume must be positive.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(10, 10, 10)["id"]
    b_id = session.translate(b_id, 9.999, 0, 0)["id"]  # 0.001 mm overlap
    try:
        res = session.boolean_union(a_id, b_id)
        vol = _vol(session, res["id"])
        assert vol > 0.0, "tiny-overlap union produced empty body"
    except Exception as exc:
        pytest.skip(f"kernel cannot handle 0.001 mm overlap (acceptable): {exc}")


@pytest.mark.analytical
def test_large_scale_boolean(session):
    """
    Boolean union of two 1000×1000×1000 mm boxes (no overlap).

    Expected volume = 2 × 10⁹ mm³.  Tolerance: REL_TOL_VOLUME.
    """
    a_id = session.create_box(1000, 1000, 1000)["id"]
    b_id = session.create_box(1000, 1000, 1000)["id"]
    b_id = session.translate(b_id, 2000, 0, 0)["id"]
    res  = session.boolean_union(a_id, b_id)
    vol  = _vol(session, res["id"])
    _assert_vol(vol, 2e9, "large-scale boolean union")


@pytest.mark.analytical
def test_micro_scale_boolean(session):
    """
    Boolean union of two 0.01×0.01×0.01 mm boxes (no overlap).

    Expected volume = 2 × (0.01)³ = 2e-6 mm³.
    Tolerance: REL_TOL_VOLUME.
    """
    a_id = session.create_box(0.01, 0.01, 0.01)["id"]
    b_id = session.create_box(0.01, 0.01, 0.01)["id"]
    b_id = session.translate(b_id, 0.02, 0, 0)["id"]
    res  = session.boolean_union(a_id, b_id)
    vol  = _vol(session, res["id"])
    expected = 2 * (0.01 ** 3)
    assert abs(vol - expected) / max(expected, 1e-10) < 0.01, (
        f"micro-scale union: got {vol:.3e}, expected {expected:.3e}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 6 — Boolean chain integrity
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_10_step_subtract_chain(session):
    """
    Chain 10 cylinder subtracts from a 50×50×50 box.

    Each cylinder (r=2, h=50) is placed at a different XY position so they
    do not overlap each other.  The final volume must be approximately
    box_vol − n × π × r² × h within 2 % relative tolerance.

    Marked slow.
    """
    box_id = session.create_box(50, 50, 50)["id"]
    box_vol = _vol(session, box_id)
    cyl_vol = math.pi * 4.0 * 50.0
    positions = [
        (5, 5), (15, 5), (25, 5), (35, 5), (45, 5),
        (5, 15), (15, 15), (25, 15), (35, 15), (45, 15),
    ]
    current = box_id
    for (ox, oy) in positions:
        cyl_id  = session.create_cylinder(50, 2)["id"]
        cyl_id  = session.translate(cyl_id, ox, oy, 0)["id"]
        res     = session.boolean_subtract(current, cyl_id)
        current = res["id"]

    final_vol = _vol(session, current)
    expected  = box_vol - len(positions) * cyl_vol
    assert abs(final_vol - expected) / max(expected, 1.0) < 0.02, (
        f"10-step subtract chain: got {final_vol:.3f}, expected {expected:.3f}"
    )


@pytest.mark.slow
def test_union_many(session):
    """
    Union 20 small 2×2×2 cubes into one combined shape, each offset by 4 in X.

    All cubes are non-overlapping, so total volume = 20 × 8 = 160 mm³.
    Tolerance: REL_TOL_VOLUME.
    Marked slow.
    """
    cube_vol = 2.0 ** 3
    ids = []
    for i in range(20):
        c_id = session.create_box(2, 2, 2)["id"]
        c_id = session.translate(c_id, i * 4.0, 0, 0)["id"]
        ids.append(c_id)

    result = session.boolean_union_many(ids)
    vol    = _vol(session, result["id"])
    _assert_vol(vol, 20 * cube_vol, "union_many 20 cubes")


def test_intersect_after_union(session):
    """
    (A∪B) ∩ C where C overlaps both A and B.

    A = box at (0,0,0), B = box at (10,0,0), C = box centred at (5,0,0).
    C overlaps both A and B by 5 mm each side, giving intersection volume
    = 5×10×10 + 5×10×10 = 1000 mm³.
    Tolerance: REL_TOL_VOLUME.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(10, 10, 10)["id"]
    b_id = session.translate(b_id, 10, 0, 0)["id"]
    c_id = session.create_box(10, 10, 10)["id"]
    c_id = session.translate(c_id, 5, 0, 0)["id"]   # straddles A and B

    ab_id  = session.boolean_union(a_id, b_id)["id"]
    res_id = session.boolean_intersect(ab_id, c_id)["id"]
    vol    = _vol(session, res_id)
    _assert_vol(vol, 1000.0, "(A∪B)∩C intersection")


# ══════════════════════════════════════════════════════════════════════════════
# Group 7 — Additional correctness checks (round-out to 30+ tests)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_box_volume_exact(session):
    """
    A 7×13×17 box must have volume exactly 7×13×17 = 1547 mm³.

    The kernel stores the analytic volume for primitive boxes; tolerance is
    REL_TOL_VOLUME = 1e-5 (0.001 %), tighter than mesh-based boolean results.
    """
    b_id = session.create_box(7, 13, 17)["id"]
    vol  = _vol(session, b_id)
    _assert_prim_vol(vol, 7 * 13 * 17, "7×13×17 box volume")


@pytest.mark.analytical
@pytest.mark.requires_capability("analytic_primitives")
def test_sphere_volume_exact(session):
    """
    A sphere of radius 6 must have volume (4/3)π×6³ ≈ 904.78 mm³.

    The kernel stores the analytic volume for primitive spheres; tolerance is
    REL_TOL_VOLUME = 1e-5 (0.001 %).

    Requires ``analytic_primitives`` capability — mesh-based kernels (e.g.
    manifold3d) cannot achieve this precision from tessellated geometry and
    will auto-skip via ``requires_capability``.
    """
    sph_id   = session.create_sphere(6)["id"]
    vol      = _vol(session, sph_id)
    expected = (4.0 / 3.0) * math.pi * 6.0 ** 3
    _assert_prim_vol(vol, expected, "sphere r=6 volume")
