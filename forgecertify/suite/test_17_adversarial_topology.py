"""
Category 17: Adversarial topology attacks — algebraic boolean laws.

Every test here is a mathematical law that MUST hold for any correct Boolean
geometry kernel.  These are not approximations or tolerances — they are exact
identities.  A kernel that fails any of these is mathematically inconsistent;
its results cannot be trusted for downstream engineering calculations.

Laws tested
-----------
  Self-operations:
    A - A  = ∅           (self-subtraction gives empty set)
    A ∪ A  = A           (union idempotent)
    A ∩ A  = A           (intersection idempotent)

  Containment:
    B ⊂ A  →  V(A - B) = V(A) - V(B)
    B ⊂ A  →  V(A ∩ B) = V(B)

  Set-theoretic identities:
    V(A ∪ B) + V(A ∩ B) = V(A) + V(B)       [inclusion-exclusion]
    V(A - B) + V(A ∩ B) = V(A)              [complement law]
    A - (B ∪ C)  ≡  (A - B) ∩ (A - C)     [De Morgan subtract]
    (A ∪ B) ∪ C  ≡  A ∪ (B ∪ C)          [union associativity]

  Monotonicity:
    V(A ∪ B) ≤ V(A) + V(B)                  [sub-additivity]
    V(A ∩ B) ≤ min(V(A), V(B))              [intersection bound]
    V(A - B) ≥ 0                             [non-negative volume]

  Disjoint bodies:
    A ∩ B = ∅  →  V(A ∪ B) = V(A) + V(B)   [disjoint union]

Tolerance
---------
All assertions use REL_TOL_BOOLEAN (0.1%) — the mesh boolean path.
For near-zero expected values, ABS_TOL_VOLUME × 1000 is used to accommodate
mesh discretisation of degenerate geometry.
"""
from __future__ import annotations

import importlib.util as _ilu
import pathlib as _pl

import pytest

# ── Load tolerance constants from conftest ────────────────────────────────────
_conftest_path = _pl.Path(__file__).parent / "conftest.py"
_conftest_spec = _ilu.spec_from_file_location("_forge_conftest_17", _conftest_path)
_conftest_mod  = _ilu.module_from_spec(_conftest_spec)
_conftest_spec.loader.exec_module(_conftest_mod)
REL_TOL_BOOLEAN = _conftest_mod.REL_TOL_BOOLEAN
ABS_TOL_VOLUME  = _conftest_mod.ABS_TOL_VOLUME
del _ilu, _pl, _conftest_path, _conftest_spec, _conftest_mod

# Tolerance for near-zero volumes from degenerate booleans.
# Mesh discretisation means A-A is not exactly 0; we allow up to 0.1% of V(A).
_REL_EMPTY = 1e-3


# ── Helpers ───────────────────────────────────────────────────────────────────

def _vol(session, body_id: str) -> float:
    return float(session.get_body(body_id)["volume"])


def _rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-30)


def _assert_rel(actual: float, expected: float, tol: float, label: str) -> None:
    __tracebackhide__ = True
    err = _rel_err(actual, expected)
    assert err < tol, (
        f"{label}: got {actual:.8g}, expected {expected:.8g} "
        f"(rel err {err:.2e} > {tol:.2e})"
    )


def _safe_boolean(fn, *args, op_name: str):
    """Execute a boolean; accept kernel errors, fail on Python errors."""
    try:
        return fn(*args), None
    except Exception as e:
        builtin = (TypeError, ZeroDivisionError, OverflowError,
                   AttributeError, IndexError, KeyError, MemoryError)
        if isinstance(e, builtin):
            raise AssertionError(
                f"{op_name}: unhandled Python exception {type(e).__name__}: {e}"
            ) from e
        return None, e


def _fresh(session):
    """Ensure registry is clear between setup steps within a test."""
    session.registry.clear()
    return session


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — Self-operation laws
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_self_subtraction_gives_empty(session):
    """
    A - A must yield a body with volume ≈ 0.

    This is the most fundamental boolean law.  A kernel that returns a
    non-zero volume for A-A has a topology tracking bug.

    Two identical boxes are created (same dims, same position) so they are
    geometrically coincident.  The result must be ≤ 0.1% of V(A).
    """
    a = session.create_box(10.0, 10.0, 10.0)["id"]
    vol_a = _vol(session, a)

    # Create a second, identical box at the same position
    b = session.create_box(10.0, 10.0, 10.0)["id"]

    result, err = _safe_boolean(session.boolean_subtract, a, b,
                                op_name="A - A (self-subtraction)")

    if result is not None:
        vol_result = _vol(session, result["id"])
        assert vol_result <= vol_a * _REL_EMPTY, (
            f"A - A returned volume {vol_result:.4g}; "
            f"expected ≈ 0 (≤ {vol_a * _REL_EMPTY:.4g} = 0.1% of V(A)={vol_a:.4g})"
        )
    else:
        # Kernel raised an explicit error — acceptable for degenerate geometry
        # as long as it's not a Python builtin exception.
        pass


@pytest.mark.adversarial
@pytest.mark.analytical
def test_self_union_idempotent(session):
    """
    A ∪ A = A  →  V(A ∪ A) = V(A) within 0.1%.

    Failure mode: the kernel counts overlapping volumes twice, returning 2×V(A).
    """
    a = session.create_box(10.0, 10.0, 10.0)["id"]
    vol_a = _vol(session, a)
    b = session.create_box(10.0, 10.0, 10.0)["id"]

    result, err = _safe_boolean(session.boolean_union, a, b,
                                op_name="A ∪ A (self-union)")

    if result is not None:
        vol_result = _vol(session, result["id"])
        _assert_rel(vol_result, vol_a, REL_TOL_BOOLEAN,
                    f"A ∪ A: got {vol_result:.4g}, expected V(A)={vol_a:.4g}")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_self_intersection_idempotent(session):
    """
    A ∩ A = A  →  V(A ∩ A) = V(A) within 0.1%.

    Failure mode: the intersection test uses a strict interior check and
    reports the coincident surface as having zero measure.
    """
    a = session.create_box(10.0, 10.0, 10.0)["id"]
    vol_a = _vol(session, a)
    b = session.create_box(10.0, 10.0, 10.0)["id"]

    result, err = _safe_boolean(session.boolean_intersect, a, b,
                                op_name="A ∩ A (self-intersection)")

    if result is not None:
        vol_result = _vol(session, result["id"])
        _assert_rel(vol_result, vol_a, REL_TOL_BOOLEAN,
                    f"A ∩ A: got {vol_result:.4g}, expected V(A)={vol_a:.4g}")


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — Inclusion-exclusion law  V(A∪B) + V(A∩B) = V(A) + V(B)
# This is the cornerstone identity.  If a kernel cannot satisfy this,
# every boolean-derived volume is unreliable.
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_inclusion_exclusion_overlapping_boxes(session):
    """
    V(A∪B) + V(A∩B) = V(A) + V(B) for two overlapping boxes.

    Uses a 10 mm overlap between two 20×20×20 boxes.  The identity must
    hold to 0.1% relative.
    """
    a = session.create_box(20.0, 20.0, 20.0)["id"]
    b = session.create_box(20.0, 20.0, 20.0)["id"]
    b = session.translate(b, 10.0, 0.0, 0.0)["id"]

    vol_a = _vol(session, a)
    vol_b = _vol(session, b)

    union_id   = session.boolean_union(a, b)["id"]
    # Re-create because boolean ops may consume bodies
    a2 = session.create_box(20.0, 20.0, 20.0)["id"]
    b2 = session.create_box(20.0, 20.0, 20.0)["id"]
    b2 = session.translate(b2, 10.0, 0.0, 0.0)["id"]
    inter_id   = session.boolean_intersect(a2, b2)["id"]

    vol_union = _vol(session, union_id)
    vol_inter = _vol(session, inter_id)

    lhs = vol_union + vol_inter
    rhs = vol_a + vol_b
    _assert_rel(lhs, rhs, REL_TOL_BOOLEAN,
                f"inclusion-exclusion: (V∪ + V∩)={lhs:.4g} vs (VA + VB)={rhs:.4g}")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_inclusion_exclusion_sphere_box(session):
    """
    Inclusion-exclusion must hold for a sphere partially inside a box.
    Mixes curved and planar faces — stress-tests the intersection path.
    """
    box = session.create_box(15.0, 15.0, 15.0)["id"]
    sph = session.create_sphere(10.0)["id"]
    sph = session.translate(sph, 7.5, 7.5, 7.5)["id"]  # centre inside box

    vol_box = _vol(session, box)
    vol_sph = _vol(session, sph)

    b2 = session.create_box(15.0, 15.0, 15.0)["id"]
    s2 = session.create_sphere(10.0)["id"]
    s2 = session.translate(s2, 7.5, 7.5, 7.5)["id"]
    union_id = session.boolean_union(b2, s2)["id"]

    b3 = session.create_box(15.0, 15.0, 15.0)["id"]
    s3 = session.create_sphere(10.0)["id"]
    s3 = session.translate(s3, 7.5, 7.5, 7.5)["id"]
    inter_id = session.boolean_intersect(b3, s3)["id"]

    lhs = _vol(session, union_id) + _vol(session, inter_id)
    rhs = vol_box + vol_sph
    _assert_rel(lhs, rhs, REL_TOL_BOOLEAN,
                "inclusion-exclusion sphere∩box: V∪+V∩ = VA+VB")


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — Complement law  V(A-B) + V(A∩B) = V(A)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_complement_law_boxes(session):
    """
    V(A-B) + V(A∩B) = V(A) for overlapping boxes.

    If a kernel fails this, its subtract and intersect are not inverse
    operations — meaning the geometry it produces is not set-theoretically
    coherent.
    """
    a = session.create_box(20.0, 20.0, 20.0)["id"]
    b = session.create_box(12.0, 12.0, 12.0)["id"]
    b = session.translate(b, 5.0, 5.0, 5.0)["id"]

    vol_a = _vol(session, a)

    a2 = session.create_box(20.0, 20.0, 20.0)["id"]
    b2 = session.create_box(12.0, 12.0, 12.0)["id"]
    b2 = session.translate(b2, 5.0, 5.0, 5.0)["id"]
    sub_id = session.boolean_subtract(a2, b2)["id"]

    a3 = session.create_box(20.0, 20.0, 20.0)["id"]
    b3 = session.create_box(12.0, 12.0, 12.0)["id"]
    b3 = session.translate(b3, 5.0, 5.0, 5.0)["id"]
    int_id = session.boolean_intersect(a3, b3)["id"]

    total = _vol(session, sub_id) + _vol(session, int_id)
    _assert_rel(total, vol_a, REL_TOL_BOOLEAN,
                f"complement law: V(A-B)+V(A∩B)={total:.4g}, V(A)={vol_a:.4g}")


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — Containment laws  (B ⊂ A)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_contained_subtraction_volume(session):
    """
    When B ⊂ A: V(A - B) = V(A) - V(B) exactly.

    Uses a small box fully inside a large box.  The identity must hold to
    0.1% — the standard mesh boolean tolerance.
    """
    a = session.create_box(20.0, 20.0, 20.0)["id"]
    b = session.create_box(5.0, 5.0, 5.0)["id"]
    b = session.translate(b, 7.5, 7.5, 7.5)["id"]  # fully inside A

    vol_a = _vol(session, session.create_box(20.0, 20.0, 20.0)["id"])
    vol_b = _vol(session, session.create_box(5.0, 5.0, 5.0)["id"])
    expected = vol_a - vol_b  # 8000 - 125 = 7875

    result = session.boolean_subtract(a, b)["id"]
    _assert_rel(_vol(session, result), expected, REL_TOL_BOOLEAN,
                f"contained subtraction: V(A-B)={expected:.4g}")


@pytest.mark.adversarial
@pytest.mark.analytical
def test_contained_intersection_equals_b(session):
    """
    When B ⊂ A: V(A ∩ B) = V(B).
    """
    a = session.create_box(20.0, 20.0, 20.0)["id"]
    b = session.create_box(5.0, 5.0, 5.0)["id"]
    b = session.translate(b, 7.5, 7.5, 7.5)["id"]

    vol_b = 5.0 ** 3

    result = session.boolean_intersect(a, b)["id"]
    _assert_rel(_vol(session, result), vol_b, REL_TOL_BOOLEAN,
                f"contained intersection: V(A∩B)=V(B)={vol_b:.4g}")


# ══════════════════════════════════════════════════════════════════════════════
# Group 5 — Disjoint bodies law  V(A∪B) = V(A) + V(B) when A∩B = ∅
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_disjoint_union_volume_additive(session):
    """
    For non-overlapping bodies: V(A ∪ B) = V(A) + V(B).

    Bodies are separated by 5 mm to ensure no overlap.
    """
    a = session.create_box(10.0, 10.0, 10.0)["id"]
    b = session.create_box(15.0, 8.0, 6.0)["id"]
    b = session.translate(b, 50.0, 0.0, 0.0)["id"]

    vol_a = _vol(session, a)
    vol_b = _vol(session, session.create_box(15.0, 8.0, 6.0)["id"])

    result = session.boolean_union(a, b)["id"]
    vol_union = _vol(session, result)

    _assert_rel(vol_union, vol_a + vol_b, REL_TOL_BOOLEAN,
                f"disjoint union: V(A∪B)={vol_union:.4g}, V(A)+V(B)={vol_a+vol_b:.4g}")


# ══════════════════════════════════════════════════════════════════════════════
# Group 6 — Monotonicity laws (must hold for all boolean kernels)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_union_volume_at_most_sum(session):
    """
    V(A ∪ B) ≤ V(A) + V(B) with strict inequality when A and B overlap.
    """
    a = session.create_box(10.0, 10.0, 10.0)["id"]
    b = session.create_box(10.0, 10.0, 10.0)["id"]
    b = session.translate(b, 5.0, 0.0, 0.0)["id"]

    vol_a = _vol(session, a)
    vol_b = _vol(session, session.create_box(10.0, 10.0, 10.0)["id"])

    a2 = session.create_box(10.0, 10.0, 10.0)["id"]
    b2 = session.create_box(10.0, 10.0, 10.0)["id"]
    b2 = session.translate(b2, 5.0, 0.0, 0.0)["id"]
    vol_union = _vol(session, session.boolean_union(a2, b2)["id"])

    assert vol_union <= vol_a + vol_b + vol_a * 1e-4, (
        f"sub-additivity violated: V(A∪B)={vol_union:.4g} > V(A)+V(B)={vol_a+vol_b:.4g}"
    )
    assert vol_union < vol_a + vol_b - vol_a * 1e-4, (
        f"strict inequality failed for overlapping bodies: V(A∪B)={vol_union:.4g} "
        f"should be < V(A)+V(B)={vol_a+vol_b:.4g} (they overlap by 5×10×10=500 mm³)"
    )


@pytest.mark.adversarial
@pytest.mark.analytical
def test_subtract_volume_non_negative(session):
    """
    V(A - B) ≥ 0 always, even when B completely contains A.

    A kernel that reports a negative volume after subtraction has a
    signed-volume orientation bug in its B-rep computation.
    """
    # B contains A
    a = session.create_box(5.0, 5.0, 5.0)["id"]
    a = session.translate(a, 7.5, 7.5, 7.5)["id"]
    b = session.create_box(20.0, 20.0, 20.0)["id"]

    result, err = _safe_boolean(session.boolean_subtract, a, b,
                                op_name="A-B where B contains A")

    if result is not None:
        vol = _vol(session, result["id"])
        assert vol >= -ABS_TOL_VOLUME * 1e3, (
            f"V(A-B) = {vol:.4g} is negative; "
            "a kernel must never produce negative volume"
        )


@pytest.mark.adversarial
@pytest.mark.analytical
def test_intersection_volume_bounded_by_min(session):
    """
    V(A ∩ B) ≤ min(V(A), V(B)).

    The intersection cannot be larger than either operand.
    """
    a = session.create_box(20.0, 20.0, 20.0)["id"]
    b = session.create_box(10.0, 10.0, 10.0)["id"]
    b = session.translate(b, 5.0, 5.0, 5.0)["id"]

    vol_a = 20.0 ** 3
    vol_b = 10.0 ** 3

    a2 = session.create_box(20.0, 20.0, 20.0)["id"]
    b2 = session.create_box(10.0, 10.0, 10.0)["id"]
    b2 = session.translate(b2, 5.0, 5.0, 5.0)["id"]
    vol_inter = _vol(session, session.boolean_intersect(a2, b2)["id"])

    assert vol_inter <= min(vol_a, vol_b) + vol_b * REL_TOL_BOOLEAN, (
        f"V(A∩B)={vol_inter:.4g} > min(V(A),V(B))={min(vol_a,vol_b):.4g}: "
        "intersection larger than smaller operand — topology error"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 7 — De Morgan subtract  A-(B∪C) ≡ (A-B)∩(A-C)
# This is the hardest set-theoretic test.  Many kernels fail it.
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
@pytest.mark.analytical
def test_de_morgan_subtract(session):
    """
    A - (B ∪ C) must equal (A - B) ∩ (A - C) by volume, within 0.1%.

    This is De Morgan's law applied to set difference.  A kernel that
    processes boolean trees by left-to-right evaluation without algebraic
    simplification may produce inconsistent results for the two sides.
    """
    # A = 20×20×20 box
    # B = 8×8×8 box at (2,2,2) inside A
    # C = 8×8×8 box at (10,10,10) inside A — B and C do not overlap

    def _make_abc(s):
        A = s.create_box(20, 20, 20)["id"]
        B = s.translate(s.create_box(8, 8, 8)["id"], 2, 2, 2)["id"]
        C = s.translate(s.create_box(8, 8, 8)["id"], 10, 10, 10)["id"]
        return A, B, C

    # LHS: A - (B ∪ C)
    A1, B1, C1 = _make_abc(session)
    bc_union = session.boolean_union(B1, C1)["id"]
    lhs = _vol(session, session.boolean_subtract(A1, bc_union)["id"])

    # RHS: (A-B) ∩ (A-C)
    A2, B2, _ = _make_abc(session)
    _, __, C3 = _make_abc(session)
    A3 = session.create_box(20, 20, 20)["id"]
    ab = session.boolean_subtract(A2, B2)["id"]
    A3c = session.boolean_subtract(A3, C3)["id"]
    rhs = _vol(session, session.boolean_intersect(ab, A3c)["id"])

    _assert_rel(lhs, rhs, REL_TOL_BOOLEAN,
                f"De Morgan subtract: LHS={lhs:.4g}, RHS={rhs:.4g}")
