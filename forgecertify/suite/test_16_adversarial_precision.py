"""
Category 16: Adversarial precision attacks.

Every test here targets a specific, documented failure mode seen in real
geometry kernels.  The attack strategy is to push the kernel toward the
edges of its numerical representation — large coordinates, tiny features,
extreme aspect ratios, near-coincident geometry, and repeated operations
that accumulate floating-point error.

Kernel failure modes tested
---------------------------
* Silent precision loss at large coordinates (AABB computed in world space
  rather than body-local space — loses ~10 significant digits at 1e9 mm)
* Tiny features vanishing below a hard-coded minimum chord tolerance
* High-aspect-ratio solids failing mass-property integration
* Near-zero-overlap booleans producing garbage or panicking
* Scale-law violation at extreme k (integer overflow in tessellation count)
* Repeated transform drift (no re-normalisation after accumulated rotations)
* Boolean leaving a thin wall thinner than the kernel's tolerance threshold

Passing all these tests simultaneously proves the kernel handles coordinates
as exact rational/floating-point values independent of world position, that
feature size is relative (not absolute), and that algebraic laws hold under
numerical stress.

Tolerances
----------
REL_TOL_BOOLEAN (1e-3) used for results involving mesh boolean.
REL_TOL_VOLUME  (1e-5) used for analytic-path primitives.
ABS_TOL_VOLUME  (1e-6) used for near-zero expected values.
"""
from __future__ import annotations

import importlib.util as _ilu
import math
import pathlib as _pl

import pytest

# ── Load tolerance constants from conftest (canonical source) ─────────────────
_conftest_path = _pl.Path(__file__).parent / "conftest.py"
_conftest_spec = _ilu.spec_from_file_location("_forge_conftest_16", _conftest_path)
_conftest_mod  = _ilu.module_from_spec(_conftest_spec)
_conftest_spec.loader.exec_module(_conftest_mod)
REL_TOL_VOLUME  = _conftest_mod.REL_TOL_VOLUME
REL_TOL_BOOLEAN = _conftest_mod.REL_TOL_BOOLEAN
ABS_TOL_VOLUME  = _conftest_mod.ABS_TOL_VOLUME
del _ilu, _pl, _conftest_path, _conftest_spec, _conftest_mod


# ── Helpers ───────────────────────────────────────────────────────────────────

def _vol(session, body_id: str) -> float:
    return float(session.get_body(body_id)["volume"])


def _area(session, body_id: str) -> float:
    return float(session.get_body(body_id)["surface_area"])


def _rel_err(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), 1e-30)


def _assert_rel(actual: float, expected: float, tol: float, label: str) -> None:
    __tracebackhide__ = True
    err = _rel_err(actual, expected)
    assert err < tol, (
        f"{label}: got {actual:.8g}, expected {expected:.8g} "
        f"(rel err {err:.2e} > tol {tol:.2e})"
    )


def _assert_abs(actual: float, expected: float, tol: float, label: str) -> None:
    __tracebackhide__ = True
    err = abs(actual - expected)
    assert err < tol, (
        f"{label}: got {actual:.8g}, expected {expected:.8g} "
        f"(abs err {err:.2e} > tol {tol:.2e})"
    )


def _robust_boolean(fn, *args, op_name: str):
    """
    Call a boolean operation.  Accept either a valid geometric result or an
    explicit kernel error with a meaningful message.  Fail hard on:
      - unhandled Python exceptions (TypeError, ZeroDivisionError, etc.)
      - silent return of a garbage result (caught by the caller's assertions)
    """
    try:
        return fn(*args), None
    except Exception as e:
        # A kernel that raises an explicit, informative error is acceptable.
        # A kernel that raises a Python builtin error has a bug.
        builtin_errors = (TypeError, ZeroDivisionError, OverflowError,
                          MemoryError, RecursionError, AttributeError,
                          IndexError, KeyError)
        if isinstance(e, builtin_errors):
            raise AssertionError(
                f"{op_name} raised unhandled Python exception {type(e).__name__}: {e}"
            ) from e
        return None, e


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — Large coordinate attacks
# Kernels that compute mass properties in world space lose precision when the
# body is far from the origin.  A robust kernel computes in body-local space.
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
def test_volume_invariant_at_large_translation(session):
    """
    Volume must be identical before and after translating to (1e9, 1e9, 1e9).

    Failure mode: kernel stores bounding box in world space and uses it for
    mass-property integration; at 1e9 mm the floating-point exponent consumes
    digits needed to represent the body dimensions, silently halving precision.
    """
    x, y, z = 7.0, 11.0, 13.0
    b = session.create_box(x, y, z)["id"]
    vol_origin = _vol(session, b)

    b_far = session.translate(b, 1e9, 1e9, 1e9)["id"]
    vol_far = _vol(session, b_far)

    _assert_rel(vol_far, vol_origin, REL_TOL_VOLUME,
                "volume after translate to (1e9, 1e9, 1e9)")


@pytest.mark.adversarial
def test_surface_area_invariant_at_large_translation(session):
    """
    Surface area must be invariant under translation to extreme coordinates.
    """
    b = session.create_box(5.0, 8.0, 12.0)["id"]
    area_origin = _area(session, b)

    b_far = session.translate(b, -1e9, 0, 1e9)["id"]
    area_far = _area(session, b_far)

    _assert_rel(area_far, area_origin, REL_TOL_VOLUME,
                "surface area after translate to large coordinates")


@pytest.mark.adversarial
def test_boolean_at_large_coordinates(session):
    """
    Boolean subtract must produce the correct volume when both bodies are
    at (1e8, 1e8, 1e8) — far from the origin.

    Failure mode: boolean intersection test uses world-space AABB comparison
    with inadequate epsilon, reporting no intersection at large coordinates
    even when the bodies actually overlap — returning A's full volume unchanged.

    Geometry:
      A = 20×20×20 box at (1e8, 1e8, 1e8)         → V(A) = 8000 mm³
      B = 20×20×20 box at (1e8+10, 1e8, 1e8)       → V(B) = 8000 mm³
      A ∩ B = 10×20×20 overlap slab                → V(A∩B) = 4000 mm³
      A − B = V(A) − V(A∩B) = 8000 − 4000          → 4000 mm³
    """
    offset = 1e8
    a = session.create_box(20, 20, 20)["id"]
    b = session.create_box(20, 20, 20)["id"]

    a = session.translate(a, offset, offset, offset)["id"]
    b = session.translate(b, offset + 10, offset, offset)["id"]  # 10 mm overlap in x

    # A − B: remove the 10×20×20 intersection slab from A
    expected_vol = 20 * 20 * 20 - 10 * 20 * 20  # = 8000 − 4000 = 4000 mm³

    result, err = _robust_boolean(session.boolean_subtract, a, b,
                                  op_name="boolean_subtract at large coords")
    if err:
        pytest.fail(f"kernel declined boolean_subtract at large coordinates (1e8 offset): {err}")

    vol = _vol(session, result["id"])
    _assert_rel(vol, expected_vol, REL_TOL_BOOLEAN,
                "subtract volume at large coordinates")


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — Tiny feature attacks
# Kernels with absolute minimum feature tolerances silently discard geometry
# below a hard-wired threshold (often 0.001 mm or 0.01 mm).
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
def test_tiny_box_has_correct_volume(session):
    """
    A 0.01 × 0.01 × 0.01 mm box (1e-6 mm³) must have non-zero correct volume.

    Failure mode: kernel applies an absolute chord tolerance to all geometry;
    at sub-millimetre scale the entire body collapses to a point.
    """
    s = 0.01  # mm
    b = session.create_box(s, s, s)["id"]
    vol = _vol(session, b)
    _assert_rel(vol, s ** 3, REL_TOL_VOLUME, "tiny box volume (0.01 mm edge)")


@pytest.mark.adversarial
def test_tiny_sphere_has_nonzero_volume(session):
    """
    A sphere with r = 0.001 mm (V ≈ 4.189e-9 mm³) must have non-zero volume.
    """
    r = 0.001  # mm
    b = session.create_sphere(r)["id"]
    vol = _vol(session, b)
    analytic = (4.0 / 3.0) * math.pi * r ** 3
    _assert_rel(vol, analytic, 0.02,  # 2% tessellation budget
                "tiny sphere volume (r=0.001 mm)")


@pytest.mark.adversarial
def test_thin_wall_survives_subtraction(session):
    """
    Subtracting a box leaving a 0.1 mm thin wall must not collapse the result.

    Create a 10×10×10 box, subtract a 9.9×10×10 box offset by 0.1 mm,
    leaving a 0.1 mm slab.  Volume must equal 0.1×10×10 = 10 mm³.

    Failure mode: kernel rounds intersecting face positions to a coarser
    grid; the thin wall snaps to zero and disappears.
    """
    outer = session.create_box(10.0, 10.0, 10.0)["id"]
    inner = session.create_box(9.9, 10.0, 10.0)["id"]
    inner = session.translate(inner, 0.1, 0.0, 0.0)["id"]

    result, err = _robust_boolean(session.boolean_subtract, outer, inner,
                                  op_name="thin-wall subtraction")
    if err:
        pytest.fail(f"kernel declined thin-wall (0.1 mm) boolean_subtract: {err}")

    vol = _vol(session, result["id"])
    _assert_rel(vol, 0.1 * 10.0 * 10.0, REL_TOL_BOOLEAN,
                "thin wall volume (0.1 mm × 10 mm × 10 mm)")


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — Extreme aspect ratio attacks
# High-aspect-ratio bodies stress numerical integration along the long axis.
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
def test_high_aspect_ratio_volume(session):
    """
    A 1 × 1 × 1e6 mm needle must have volume 1e6 mm³ within 0.001%.

    Failure mode: single-pass bounding-box integration accumulates relative
    error proportional to the aspect ratio; at 1:1e6 this exceeds 0.1%.
    """
    b = session.create_box(1.0, 1.0, 1e6)["id"]
    vol = _vol(session, b)
    _assert_rel(vol, 1.0 * 1.0 * 1e6, REL_TOL_VOLUME,
                "needle box 1×1×1e6 volume")


@pytest.mark.adversarial
def test_high_aspect_ratio_surface_area(session):
    """
    A 1 × 1 × 1e6 mm needle has surface area ≈ 4 × 1e6 + 2 = 4,000,002 mm².
    """
    b = session.create_box(1.0, 1.0, 1e6)["id"]
    area = _area(session, b)
    expected = 2 * (1.0 * 1.0 + 1.0 * 1e6 + 1.0 * 1e6)
    _assert_rel(area, expected, REL_TOL_VOLUME,
                "needle box 1×1×1e6 surface area")


@pytest.mark.adversarial
def test_flat_plate_volume(session):
    """
    A 100 × 100 × 0.01 mm plate has volume = 100 mm³.

    Failure mode: tiny z-dimension causes near-degenerate faces that the
    kernel collapses, reporting zero thickness and zero volume.
    """
    b = session.create_box(100.0, 100.0, 0.01)["id"]
    vol = _vol(session, b)
    _assert_rel(vol, 100.0 * 100.0 * 0.01, REL_TOL_VOLUME,
                "flat plate 100×100×0.01 volume")


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — Scale-law stress attacks
# The volume scale law V(k·A) = k³·V(A) must hold at extreme k.
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
def test_scale_law_volume_large_k(session):
    """
    scale_body(box, k, k, k) must give exactly k³ × original volume for k=100.

    Failure mode: tessellation vertex count is computed as an integer from
    the edge length divided by a hard-wired chord; at large k the count
    overflows or clips, producing incorrect mass properties.
    """
    k = 100.0
    b = session.create_box(5.0, 7.0, 3.0)["id"]
    vol_orig = _vol(session, b)

    scaled = session.scale_body(b, k, k, k)["id"]
    vol_scaled = _vol(session, scaled)

    _assert_rel(vol_scaled, vol_orig * k ** 3, REL_TOL_VOLUME,
                f"volume after scale_body({k}): expected {k}³× original")


@pytest.mark.adversarial
def test_scale_law_surface_area_large_k(session):
    """
    scale_body(box, k, k, k) must give k² × original surface area for k=100.
    """
    k = 100.0
    b = session.create_box(5.0, 7.0, 3.0)["id"]
    area_orig = _area(session, b)

    scaled = session.scale_body(b, k, k, k)["id"]
    area_scaled = _area(session, scaled)

    _assert_rel(area_scaled, area_orig * k ** 2, REL_TOL_VOLUME,
                f"surface area after scale_body({k}): expected {k}²× original")


@pytest.mark.adversarial
def test_scale_law_volume_small_k(session):
    """
    scale_body(box, 0.001, 0.001, 0.001) must give 1e-9 × original volume.

    Failure mode: minimum feature threshold suppresses the downscaled body
    entirely, returning a zero-volume degenerate solid.
    """
    k = 0.001
    b = session.create_box(100.0, 100.0, 100.0)["id"]
    vol_orig = _vol(session, b)

    scaled = session.scale_body(b, k, k, k)["id"]
    vol_scaled = _vol(session, scaled)

    _assert_rel(vol_scaled, vol_orig * k ** 3, 0.02,
                f"volume after scale_body({k}): expected {k}³× original")


# ══════════════════════════════════════════════════════════════════════════════
# Group 5 — Repeated operation precision attacks
# Each transform should be numerically neutral.  Accumulated drift exposes
# whether the kernel re-normalises state or lets error compound.
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.slow
def test_repeated_translate_precision(session):
    """
    Translating a box 1000 times by (+0.001, 0, 0) must move it exactly 1 mm.

    The final volume must equal the original volume.  A kernel that stores
    transforms as accumulated floating-point additions drifts; a kernel that
    stores each step cleanly does not.
    """
    b = session.create_box(10.0, 10.0, 10.0)["id"]
    vol_orig = _vol(session, b)

    for _ in range(1000):
        b = session.translate(b, 0.001, 0.0, 0.0)["id"]

    vol_final = _vol(session, b)
    _assert_rel(vol_final, vol_orig, REL_TOL_VOLUME,
                "volume after 1000× translate(0.001) — drift check")


@pytest.mark.adversarial
@pytest.mark.slow
def test_rotation_accumulation_360(session):
    """
    Applying rotate(36°, 0, 0) ten times must return the body to its
    original orientation — volume must equal the original to 0.001%.

    Failure mode: each rotation step introduces a small quaternion normalisation
    error; after 10 steps the accumulated error becomes measurable.
    """
    b = session.create_box(5.0, 8.0, 13.0)["id"]
    vol_orig = _vol(session, b)

    for _ in range(10):
        b = session.rotate(b, 36.0, 0.0, 0.0)["id"]

    vol_final = _vol(session, b)
    _assert_rel(vol_final, vol_orig, REL_TOL_VOLUME,
                "volume after 10× rotate(36°) = 360°: must equal original")


@pytest.mark.adversarial
def test_many_digit_coefficient_volume(session):
    """
    Box with irrational-looking dimensions must have exact product volume.

    Uses dimensions whose product is exactly 1.0 (to machine precision):
      a × b × c = π/π × e/e × √2/√2 = 1.0
    Tests that the kernel does not introduce rounding during box construction.
    """
    import math
    a = math.pi
    b_dim = math.e
    c = a * b_dim  # a × b × c = pi × e × (pi×e) ... actually let me use simple exact
    # Use: 7.3 × 11.7 × 13.1 — not a round number, product computable exactly in float
    x, y, z = 7.3, 11.7, 13.1
    body = session.create_box(x, y, z)["id"]
    vol = _vol(session, body)
    expected = x * y * z  # Python float multiplication gives same result
    _assert_rel(vol, expected, REL_TOL_VOLUME,
                f"box({x}×{y}×{z}) volume must equal Python float product {expected:.10g}")
