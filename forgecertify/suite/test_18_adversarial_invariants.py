"""
Category 18: Adversarial geometric invariant attacks.

Geometric transformations must preserve certain quantities exactly.  These
invariants are not approximations — they are mathematical facts.  A kernel
that violates them is producing incorrect geometry.

Invariants tested
-----------------
  Volume
    V(rotate(A, θ))    = V(A)   for any θ, any axis
    V(translate(A, d)) = V(A)   for any d
    V(mirror(A, n))    = V(A)   for any unit normal n
    V(scale(A, k,k,k)) = k³·V(A)

  Surface area
    A(rotate(A, θ))    = A(A)
    A(translate(A, d)) = A(A)
    A(mirror(A, n))    = A(A)
    A(scale(A, k,k,k)) = k²·A(A)

  Centroid
    centroid(translate(A, d)) = centroid(A) + d
    centroid(scale(A, k,k,k)) ≈ k · centroid(A)  [when origin-centred]

  Boolean invariance under global translation
    V(translate(A,d) ∪ translate(B,d)) = V(A ∪ B)

Why these tests break real kernels
------------------------------------
Many kernels cache geometry in world space and recompute properties lazily.
When a body is rotated by an irrational angle (e.g. 47.3°), the world-space
bounding box changes; if mass properties are recomputed from the bounding box
rather than the local geometry, the result changes with the orientation.

Mirror is especially dangerous: some kernels flip the winding order of faces
and don't invert the surface normal, producing an "inside-out" body with
correct volume but inverted surface area convention.

Scaling near zero is a special case: scale(A, 1e-6, 1e-6, 1e-6) must produce
a geometrically valid (non-degenerate) body, not a collapsed point.
"""
from __future__ import annotations

import importlib.util as _ilu
import pathlib as _pl

import pytest

# ── Load tolerance constants from conftest ────────────────────────────────────
_conftest_path = _pl.Path(__file__).parent / "conftest.py"
_conftest_spec = _ilu.spec_from_file_location("_forge_conftest_18", _conftest_path)
_conftest_mod  = _ilu.module_from_spec(_conftest_spec)
_conftest_spec.loader.exec_module(_conftest_mod)
REL_TOL_VOLUME  = _conftest_mod.REL_TOL_VOLUME
REL_TOL_BOOLEAN = _conftest_mod.REL_TOL_BOOLEAN
ABS_TOL_VOLUME  = _conftest_mod.ABS_TOL_VOLUME
ABS_TOL_CENTROID = _conftest_mod.ABS_TOL_CENTROID
del _ilu, _pl, _conftest_path, _conftest_spec, _conftest_mod


# ── Helpers ───────────────────────────────────────────────────────────────────

def _vol(session, body_id: str) -> float:
    return float(session.get_body(body_id)["volume"])


def _area(session, body_id: str) -> float:
    return float(session.get_body(body_id)["surface_area"])


def _centroid(session, body_id: str) -> list:
    return list(session.get_body(body_id)["centroid"])


def _assert_rel(actual: float, expected: float, tol: float, label: str) -> None:
    __tracebackhide__ = True
    err = abs(actual - expected) / max(abs(expected), 1e-30)
    assert err < tol, (
        f"{label}: got {actual:.8g}, expected {expected:.8g} "
        f"(rel err {err:.2e} > {tol:.2e})"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — Rotation invariance
# Volume and surface area must be independent of orientation.
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_volume_invariant_rotate_x(session):
    """
    Volume must be unchanged after rotating 47.3° around X.

    47.3° is irrational in units of π, ensuring the bounding box is never
    axis-aligned — a maximally adversarial angle for AABB-based kernels.
    """
    b = session.create_box(5.0, 8.0, 13.0)["id"]
    vol_orig = _vol(session, b)
    r = session.rotate(b, 47.3, 0.0, 0.0)["id"]
    _assert_rel(_vol(session, r), vol_orig, REL_TOL_VOLUME,
                "volume after rotate(47.3°, 0, 0)")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_volume_invariant_rotate_y(session):
    """Volume must be unchanged after rotating 123.7° around Y."""
    b = session.create_box(5.0, 8.0, 13.0)["id"]
    vol_orig = _vol(session, b)
    r = session.rotate(b, 0.0, 123.7, 0.0)["id"]
    _assert_rel(_vol(session, r), vol_orig, REL_TOL_VOLUME,
                "volume after rotate(0, 123.7°, 0)")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_volume_invariant_rotate_z(session):
    """Volume must be unchanged after rotating 271.9° around Z."""
    b = session.create_box(5.0, 8.0, 13.0)["id"]
    vol_orig = _vol(session, b)
    r = session.rotate(b, 0.0, 0.0, 271.9)["id"]
    _assert_rel(_vol(session, r), vol_orig, REL_TOL_VOLUME,
                "volume after rotate(0, 0, 271.9°)")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_volume_invariant_rotate_all_axes(session):
    """Volume must be unchanged after a compound rotation about all three axes."""
    b = session.create_box(7.0, 11.0, 3.0)["id"]
    vol_orig = _vol(session, b)
    r = session.rotate(b, 37.1, 82.5, 151.3)["id"]
    _assert_rel(_vol(session, r), vol_orig, REL_TOL_VOLUME,
                "volume after compound rotation (37.1°, 82.5°, 151.3°)")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_surface_area_invariant_under_rotation(session):
    """
    Surface area must be unchanged after rotation.

    A kernel that recomputes surface area from a post-rotation AABB instead
    of from the face geometry will return a different value for a rotated box
    (the bounding box grows, but the face areas are identical).
    """
    b = session.create_box(4.0, 9.0, 16.0)["id"]
    area_orig = _area(session, b)
    r = session.rotate(b, 45.0, 30.0, 0.0)["id"]
    _assert_rel(_area(session, r), area_orig, REL_TOL_VOLUME,
                "surface area after rotate(45°, 30°, 0)")


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — Translation invariance
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_volume_invariant_under_translation(session):
    """Volume must be unchanged after translate to (500, -300, 1e6)."""
    b = session.create_box(6.0, 9.0, 4.0)["id"]
    vol_orig = _vol(session, b)
    t = session.translate(b, 500.0, -300.0, 1e6)["id"]
    _assert_rel(_vol(session, t), vol_orig, REL_TOL_VOLUME,
                "volume after translate(500, -300, 1e6)")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_surface_area_invariant_under_translation(session):
    """Surface area must be unchanged after translation."""
    b = session.create_sphere(7.0)["id"]
    area_orig = _area(session, b)
    t = session.translate(b, 1e5, 1e5, 1e5)["id"]
    _assert_rel(_area(session, t), area_orig, REL_TOL_VOLUME,
                "sphere surface area after translate(1e5, 1e5, 1e5)")


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — Mirror invariance
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_volume_invariant_under_mirror_x(session):
    """Volume must be unchanged after mirror through YZ plane (normal=(1,0,0))."""
    b = session.create_box(5.0, 7.0, 9.0)["id"]
    vol_orig = _vol(session, b)
    m = session.mirror(b, (1, 0, 0))["id"]
    _assert_rel(_vol(session, m), vol_orig, REL_TOL_VOLUME,
                "volume after mirror(normal=(1,0,0))")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_volume_invariant_under_mirror_diagonal(session):
    """
    Volume must be unchanged after mirror through a diagonal plane
    (normal = (1/√3, 1/√3, 1/√3)).

    Failure mode: kernel normalises the mirror normal using only integer
    arithmetic and rounds it to (1,0,0), producing the wrong mirror.
    """
    import math
    n = 1.0 / math.sqrt(3.0)
    b = session.create_box(5.0, 7.0, 9.0)["id"]
    vol_orig = _vol(session, b)
    m = session.mirror(b, (n, n, n))["id"]
    _assert_rel(_vol(session, m), vol_orig, REL_TOL_VOLUME,
                "volume after mirror(diagonal normal)")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_surface_area_invariant_under_mirror(session):
    """Surface area must be unchanged after mirror (reflection is isometric)."""
    b = session.create_box(4.0, 6.0, 8.0)["id"]
    area_orig = _area(session, b)
    m = session.mirror(b, (0, 1, 0))["id"]
    _assert_rel(_area(session, m), area_orig, REL_TOL_VOLUME,
                "surface area after mirror(normal=(0,1,0))")


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — Scale laws  V(kA) = k³ V(A),  A(kA) = k² A(A)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_scale_law_volume_k2(session):
    """V(2A) = 8 V(A)."""
    b = session.create_box(5.0, 7.0, 3.0)["id"]
    v0 = _vol(session, b)
    s = session.scale_body(b, 2, 2, 2)["id"]
    _assert_rel(_vol(session, s), v0 * 8.0, REL_TOL_VOLUME,
                "scale k=2: V should be 8×")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_scale_law_volume_k10(session):
    """V(10A) = 1000 V(A)."""
    b = session.create_box(5.0, 7.0, 3.0)["id"]
    v0 = _vol(session, b)
    s = session.scale_body(b, 10, 10, 10)["id"]
    _assert_rel(_vol(session, s), v0 * 1000.0, REL_TOL_VOLUME,
                "scale k=10: V should be 1000×")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_scale_law_area_k2(session):
    """A(2A) = 4 A(A)."""
    b = session.create_box(5.0, 7.0, 3.0)["id"]
    a0 = _area(session, b)
    s = session.scale_body(b, 2, 2, 2)["id"]
    _assert_rel(_area(session, s), a0 * 4.0, REL_TOL_VOLUME,
                "scale k=2: surface area should be 4×")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_scale_law_area_k10(session):
    """A(10A) = 100 A(A)."""
    b = session.create_box(5.0, 7.0, 3.0)["id"]
    a0 = _area(session, b)
    s = session.scale_body(b, 10, 10, 10)["id"]
    _assert_rel(_area(session, s), a0 * 100.0, REL_TOL_VOLUME,
                "scale k=10: surface area should be 100×")


# ══════════════════════════════════════════════════════════════════════════════
# Group 5 — Centroid transform laws
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_centroid_shifts_by_translation_vector(session):
    """
    centroid(translate(A, d)) = centroid(A) + d, component-wise.

    Failure mode: centroid is cached before translation and not invalidated;
    or is recomputed from the old bounding box.
    """
    b = session.create_box(10.0, 20.0, 30.0)["id"]
    cx0, cy0, cz0 = _centroid(session, b)

    dx, dy, dz = 17.3, -8.5, 42.0
    t = session.translate(b, dx, dy, dz)["id"]
    cx1, cy1, cz1 = _centroid(session, t)

    tol = max(ABS_TOL_CENTROID, 1e-4)
    assert abs(cx1 - (cx0 + dx)) < tol, (
        f"centroid x after translate: {cx1:.8g} != {cx0+dx:.8g} "
        f"(err {abs(cx1-(cx0+dx)):.2e})"
    )
    assert abs(cy1 - (cy0 + dy)) < tol, (
        f"centroid y after translate: {cy1:.8g} != {cy0+dy:.8g} "
        f"(err {abs(cy1-(cy0+dy)):.2e})"
    )
    assert abs(cz1 - (cz0 + dz)) < tol, (
        f"centroid z after translate: {cz1:.8g} != {cz0+dz:.8g} "
        f"(err {abs(cz1-(cz0+dz)):.2e})"
    )


@pytest.mark.adversarial
@pytest.mark.analytical
def test_centroid_of_symmetric_body_is_at_centre(session):
    """
    A sphere created at the origin has centroid at (0, 0, 0).
    After translating to (p, p, p), centroid must be at (p, p, p).

    Tests that the centroid tracks rigid body motion correctly.
    """
    p = 37.5
    b = session.create_sphere(10.0)["id"]
    t = session.translate(b, p, p, p)["id"]
    cx, cy, cz = _centroid(session, t)

    tol = 1e-4  # mm
    assert abs(cx - p) < tol, f"sphere centroid x={cx:.6g} != {p} after translate"
    assert abs(cy - p) < tol, f"sphere centroid y={cy:.6g} != {p} after translate"
    assert abs(cz - p) < tol, f"sphere centroid z={cz:.6g} != {p} after translate"


# ══════════════════════════════════════════════════════════════════════════════
# Group 6 — Boolean invariance under global translation
# V(A∪B) must be the same whether A,B are at the origin or at (1e6, 1e6, 1e6).
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_boolean_union_invariant_under_global_translate(session):
    """
    Translating both A and B by the same vector d must not change V(A ∪ B).

    Failure mode: boolean intersection test uses world-space coordinates with
    an absolute epsilon; at large d, the epsilon becomes large relative to the
    overlap dimension, and the operation reports no intersection.
    """
    # At origin
    a0 = session.create_box(10, 10, 10)["id"]
    b0 = session.create_box(10, 10, 10)["id"]
    b0 = session.translate(b0, 5, 0, 0)["id"]
    vol_origin = _vol(session, session.boolean_union(a0, b0)["id"])

    # At (1e6, 1e6, 1e6)
    d = 1e6
    a1 = session.create_box(10, 10, 10)["id"]
    a1 = session.translate(a1, d, d, d)["id"]
    b1 = session.create_box(10, 10, 10)["id"]
    b1 = session.translate(b1, d + 5, d, d)["id"]
    vol_far = _vol(session, session.boolean_union(a1, b1)["id"])

    _assert_rel(vol_far, vol_origin, REL_TOL_BOOLEAN,
                f"union volume: at origin={vol_origin:.4g}, at d={d:.0e}:{vol_far:.4g}")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_boolean_subtract_invariant_under_global_translate(session):
    """V(A-B) must be the same at origin and at (1e6, 1e6, 1e6)."""
    # At origin
    a0 = session.create_box(20, 20, 20)["id"]
    b0 = session.create_box(10, 10, 10)["id"]
    b0 = session.translate(b0, 5, 5, 5)["id"]
    vol_origin = _vol(session, session.boolean_subtract(a0, b0)["id"])

    # At (1e6, 1e6, 1e6)
    d = 1e6
    a1 = session.create_box(20, 20, 20)["id"]
    a1 = session.translate(a1, d, d, d)["id"]
    b1 = session.create_box(10, 10, 10)["id"]
    b1 = session.translate(b1, d + 5, d + 5, d + 5)["id"]
    vol_far = _vol(session, session.boolean_subtract(a1, b1)["id"])

    _assert_rel(vol_far, vol_origin, REL_TOL_BOOLEAN,
                f"subtract volume: at origin={vol_origin:.4g}, at d={d:.0e}:{vol_far:.4g}")


# ══════════════════════════════════════════════════════════════════════════════
# Group 7 — Accumulated rotation identity
# 10 × 36° = 360° must return the body to its original orientation.
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.slow
def test_volume_stable_after_full_rotation_cycle(session):
    """
    Applying rotate(36°, 0, 0) ten times = one full revolution.
    Volume must equal original within 0.001%.

    Failure mode: each step accumulates a small orientation error; after 10
    steps the AABB has drifted and mass properties reflect the wrong shape.
    """
    b = session.create_box(5.0, 8.0, 13.0)["id"]
    vol_orig = _vol(session, b)
    for _ in range(10):
        b = session.rotate(b, 36.0, 0.0, 0.0)["id"]
    _assert_rel(_vol(session, b), vol_orig, REL_TOL_VOLUME,
                "volume after 10 × 36° = 360° rotation cycle")


@pytest.mark.adversarial
@pytest.mark.slow
def test_surface_area_stable_after_full_rotation_cycle(session):
    """Surface area must be unchanged after ten 36° rotations (360° total)."""
    b = session.create_box(5.0, 8.0, 13.0)["id"]
    area_orig = _area(session, b)
    for _ in range(10):
        b = session.rotate(b, 36.0, 0.0, 0.0)["id"]
    _assert_rel(_area(session, b), area_orig, REL_TOL_VOLUME,
                "surface area after 10 × 36° rotation cycle")
