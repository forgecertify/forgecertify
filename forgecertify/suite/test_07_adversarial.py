"""
Category 7: Adversarial / robustness tests.

The kernel must never crash on bad or extreme inputs.  Acceptable outcomes:
  • Returns a valid result dict (ok=True or ok=False)
  • Raises ValueError, RuntimeError, OverflowError, or ZeroDivisionError
  • Returns a result with volume=0 or an empty body

NOT acceptable:
  • Segfault
  • Unhandled TypeError / AttributeError / KeyError from internal code
  • Registry state corruption after a failed operation

Groups
------
1  Zero and negative dimensions
2  Extreme scales (very large / very small / extreme aspect ratio)
3  Degenerate boolean inputs (non-overlapping, invalid IDs, self-union)
4  Near-degenerate geometry (near-touching, thin-wall)
5  Fillet adversarial (oversized radius, zero, negative, no edges)
6  State-corruption checks (failed op → original still accessible, clear/rebuild)
"""
from __future__ import annotations

import math
import pytest

pytestmark = [pytest.mark.forgekernel_only]
# ── helper ────────────────────────────────────────────────────────────────────

def assert_graceful(fn, *args, **kwargs):
    """
    Call fn(*args, **kwargs).  Accept any return value OR
    ValueError / RuntimeError / OverflowError / ZeroDivisionError.
    Fail only on unexpected exception types (TypeError, AttributeError, etc.).
    """
    try:
        result = fn(*args, **kwargs)
        # If returns a dict it may carry ok=False — that is fine
        return result
    except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
        pass  # graceful failure
    except Exception as e:
        pytest.fail(f"Unexpected exception type {type(e).__name__}: {e}")


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def session():
    from forgecad.kernel.forge_kernel_boolean import get_session
    s = get_session()
    s.registry.clear()
    return s


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — Zero and negative dimensions
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
def test_zero_dimension_box(session):
    """create_box(0, 10, 10) must not raise an unexpected exception."""
    assert_graceful(session.create_box, 0, 10, 10)


@pytest.mark.adversarial
def test_negative_dimension_box(session):
    """create_box(-5, 10, 10) must be handled gracefully."""
    assert_graceful(session.create_box, -5, 10, 10)


@pytest.mark.adversarial
def test_zero_radius_sphere(session):
    """create_sphere(0) — zero-radius sphere must not crash."""
    assert_graceful(session.create_sphere, 0)


@pytest.mark.adversarial
def test_negative_radius_sphere(session):
    """create_sphere(-1) — negative radius must be handled gracefully."""
    assert_graceful(session.create_sphere, -1)


@pytest.mark.adversarial
def test_zero_radius_cylinder(session):
    """create_cylinder(10, 0) — zero radius cylinder must not crash."""
    assert_graceful(session.create_cylinder, 10, 0)


@pytest.mark.adversarial
def test_zero_height_cylinder(session):
    """create_cylinder(0, 5) — zero height cylinder must not crash."""
    assert_graceful(session.create_cylinder, 0, 5)


@pytest.mark.adversarial
def test_zero_major_radius_torus(session):
    """create_torus(0, 1) — degenerate torus must not crash."""
    assert_graceful(session.create_torus, 0, 1)


@pytest.mark.adversarial
def test_negative_height_cylinder(session):
    """create_cylinder(-10, 5) — negative height must be graceful."""
    assert_graceful(session.create_cylinder, -10, 5)


@pytest.mark.adversarial
def test_both_radii_zero_torus(session):
    """create_torus(0, 0) — fully degenerate torus must not crash."""
    assert_graceful(session.create_torus, 0, 0)


@pytest.mark.adversarial
def test_minor_exceeds_major_torus(session):
    """create_torus(2, 5) — minor > major is geometrically degenerate but must not crash."""
    assert_graceful(session.create_torus, 2, 5)


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — Extreme scales
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
def test_very_large_box(session):
    """create_box(1e6, 1e6, 1e6) — must not crash; if ok, volume ≈ 1e18."""
    result = assert_graceful(session.create_box, 1e6, 1e6, 1e6)
    if result is not None and isinstance(result, dict) and "id" in result:
        body = session.get_body(result["id"])
        vol = body["volume"]
        assert vol == pytest.approx(1e18, rel=1e-2), (
            f"create_box(1e6, 1e6, 1e6): volume={vol:.4g}; expected ≈ 1e18 (±1%)"
        )


@pytest.mark.adversarial
def test_very_small_box(session):
    """create_box(1e-6, 1e-6, 1e-6) — must not crash; if ok, volume ≈ 1e-18."""
    result = assert_graceful(session.create_box, 1e-6, 1e-6, 1e-6)
    if result is not None and isinstance(result, dict) and "id" in result:
        body = session.get_body(result["id"])
        vol = body["volume"]
        assert vol == pytest.approx(1e-18, rel=1e-1), (
            f"create_box(1e-6, 1e-6, 1e-6): volume={vol:.4g}; expected ≈ 1e-18 (±10%)"
        )


@pytest.mark.adversarial
def test_extreme_aspect_ratio(session):
    """create_box(1e4, 1, 1) — extreme aspect ratio must not crash."""
    assert_graceful(session.create_box, 1e4, 1, 1)


@pytest.mark.adversarial
def test_very_large_sphere(session):
    """create_sphere(1e5) — enormous sphere must not crash."""
    assert_graceful(session.create_sphere, 1e5)


@pytest.mark.adversarial
def test_very_small_sphere(session):
    """create_sphere(1e-5) — sub-micron sphere must not crash."""
    assert_graceful(session.create_sphere, 1e-5)


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — Degenerate boolean inputs
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
def test_subtract_non_overlapping(session):
    """
    Two boxes that don't touch: subtract B from A.
    Result should be the full volume of A (±1 %) or an error dict — not a crash.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b = session.create_box(10, 10, 10)
    b_id = b["id"]
    session.translate(b_id, 100, 0, 0)   # far away

    result = assert_graceful(session.boolean_subtract, a_id, b_id)
    if result is not None and isinstance(result, dict) and result.get("ok") is not False:
        res_id = result.get("id") or result.get("body_id")
        if res_id:
            vol = float(session.get_body(res_id)["volume"])
            assert vol == pytest.approx(1000.0, rel=0.01), (
                f"subtract of disjoint body: result volume={vol:.6g}; "
                f"expected ≈ 1000.0 (original box unchanged, ±1%)"
            )


@pytest.mark.adversarial
def test_intersect_non_overlapping(session):
    """
    Two non-touching boxes: intersect → volume ≈ 0 or error dict — not a crash.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(10, 10, 10)["id"]
    session.translate(b_id, 100, 0, 0)

    result = assert_graceful(session.boolean_intersect, a_id, b_id)
    if result is not None and isinstance(result, dict) and result.get("ok") is not False:
        res_id = result.get("id") or result.get("body_id")
        if res_id:
            try:
                vol = float(session.get_body(res_id)["volume"])
                assert vol < 1.0, (  # near-zero
                    f"intersect of non-overlapping boxes: volume={vol:.6g}; "
                    f"expected < 1.0 mm³ (empty intersection)"
                )
            except (KeyError, RuntimeError, ValueError):
                pass  # empty result body — graceful


@pytest.mark.adversarial
def test_subtract_with_invalid_id(session):
    """boolean_subtract with a bad body ID must be graceful."""
    box_id = session.create_box(10, 10, 10)["id"]
    assert_graceful(session.boolean_subtract, "bad_id_xyz", box_id)


@pytest.mark.adversarial
def test_subtract_target_invalid_id(session):
    """boolean_subtract(valid, bad_id) — bad tool ID must be graceful."""
    box_id = session.create_box(10, 10, 10)["id"]
    assert_graceful(session.boolean_subtract, box_id, "bad_id_xyz")


@pytest.mark.adversarial
def test_union_same_id_twice(session):
    """boolean_union(box, box) — self-union must be graceful."""
    box_id = session.create_box(10, 10, 10)["id"]
    assert_graceful(session.boolean_union, box_id, box_id)


@pytest.mark.adversarial
def test_boolean_deleted_body(session):
    """Delete a body then attempt a boolean with it — must not crash."""
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(5, 5, 5)["id"]
    session.registry.delete(b_id)
    assert_graceful(session.boolean_subtract, a_id, b_id)


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — Near-degenerate geometry
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
def test_near_coincident_faces_boolean(session):
    """
    Two 10×10×10 boxes offset by 1e-9 in X (nearly coincident face) → union must not crash.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(10, 10, 10)["id"]
    session.translate(b_id, 1e-9, 0, 0)
    assert_graceful(session.boolean_union, a_id, b_id)


@pytest.mark.adversarial
def test_near_zero_volume_intersect(session):
    """
    Two 10-wide boxes offset by 9.999 → ~0.001 mm overlap → intersect must not crash.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(10, 10, 10)["id"]
    session.translate(b_id, 9.999, 0, 0)
    assert_graceful(session.boolean_intersect, a_id, b_id)


@pytest.mark.adversarial
def test_thin_wall_subtract(session):
    """
    10×10×10 box minus 9.9×9.9×9.9 inner box → 0.05 mm wall.
    If successful, volume > 0.
    """
    outer_id = session.create_box(10, 10, 10)["id"]
    inner_id = session.create_box(9.9, 9.9, 9.9)["id"]
    # centre the inner box
    session.translate(inner_id, 0.05, 0.05, 0.05)

    result = assert_graceful(session.boolean_subtract, outer_id, inner_id)
    if result is not None and isinstance(result, dict) and result.get("ok") is not False:
        res_id = result.get("id") or result.get("body_id")
        if res_id:
            try:
                vol = float(session.get_body(res_id)["volume"])
                assert vol > 0.0, (
                    f"thin-wall subtract: result volume={vol:.6g}; "
                    f"expected > 0.0 (thin shell must have positive volume)"
                )
            except (KeyError, RuntimeError, ValueError):
                pass


# ══════════════════════════════════════════════════════════════════════════════
# Group 5 — Fillet adversarial
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
def test_fillet_radius_larger_than_edge(session):
    """Fillet radius bigger than the edge length must not crash."""
    box_id = session.create_box(10, 10, 10)["id"]
    assert_graceful(session.fillet, box_id, radius=20.0)


@pytest.mark.adversarial
def test_fillet_zero_radius(session):
    """fillet(radius=0) must not crash."""
    box_id = session.create_box(10, 10, 10)["id"]
    assert_graceful(session.fillet, box_id, radius=0.0)


@pytest.mark.adversarial
def test_fillet_negative_radius(session):
    """fillet(radius=-1) must be graceful."""
    box_id = session.create_box(10, 10, 10)["id"]
    assert_graceful(session.fillet, box_id, radius=-1.0)


@pytest.mark.adversarial
def test_fillet_no_edges(session):
    """fillet(edge_indices=[]) should leave shape unchanged or be graceful."""
    box_id = session.create_box(10, 10, 10)["id"]
    vol_before = float(session.get_body(box_id)["volume"])
    result = assert_graceful(session.fillet, box_id, radius=1.0)
    # Shape must still be accessible
    vol_after = float(session.get_body(box_id)["volume"])
    assert vol_after == pytest.approx(vol_before, rel=1e-3), (
        f"fillet_no_edges: box volume changed from {vol_before:.6g} to {vol_after:.6g}; "
        f"fillet must not corrupt the original body"
    )


@pytest.mark.adversarial
def test_fillet_on_sphere(session):
    """Fillet on a smooth sphere (no sharp edges) must not crash."""
    sph_id = session.create_sphere(10)["id"]
    assert_graceful(session.fillet, sph_id, radius=1.0)


# ══════════════════════════════════════════════════════════════════════════════
# Group 6 — State corruption checks
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
def test_failed_boolean_doesnt_corrupt_registry(session):
    """
    Attempt a boolean with an invalid id — the original box must still be
    accessible in the registry with its volume intact.
    """
    box_id = session.create_box(10, 10, 10)["id"]
    vol_before = float(session.get_body(box_id)["volume"])

    # Attempt bad boolean (should fail gracefully)
    assert_graceful(session.boolean_subtract, "nonexistent_abc", box_id)

    # Original body must still be intact
    vol_after = float(session.get_body(box_id)["volume"])
    assert vol_after == pytest.approx(vol_before, rel=1e-6), (
        f"failed_boolean_doesnt_corrupt_registry: box volume changed "
        f"from {vol_before:.10g} to {vol_after:.10g} after a failed boolean; "
        f"the original body must be completely unaffected"
    )


@pytest.mark.adversarial
def test_clear_then_rebuild(session):
    """
    Clear the registry, then create new primitives and run a boolean.
    Operations must work normally after a clear.
    """
    # Create some bodies
    for _ in range(5):
        session.create_box(10, 10, 10)

    # Clear
    session.registry.clear()
    remaining = session.list_bodies()
    assert remaining == [], (
        f"list_bodies() after registry.clear() returned {remaining!r}; expected []"
    )

    # Rebuild
    a_id = session.create_box(20, 20, 20)["id"]
    b_id = session.create_cylinder(25, 5)["id"]
    result = session.boolean_subtract(a_id, b_id)
    assert result.get("ok") is not False, (
        f"boolean_subtract after registry clear returned ok=False or error; "
        f"result={result!r} — kernel must be fully functional after a clear"
    )
    res_id = result.get("id") or result.get("body_id")
    assert res_id is not None, (
        f"boolean_subtract after clear: result has no 'id' or 'body_id'; "
        f"result={result!r}"
    )
    vol = float(session.get_body(res_id)["volume"])
    assert vol > 0, (
        f"boolean_subtract after clear: result volume={vol:.6g}; "
        f"expected > 0 (box with cylinder removed must be non-empty)"
    )


@pytest.mark.adversarial
def test_double_delete_graceful(session):
    """Deleting the same body twice must not crash."""
    box_id = session.create_box(10, 10, 10)["id"]
    session.registry.delete(box_id)
    # Second delete — should be a no-op, not an exception
    try:
        session.registry.delete(box_id)
    except (KeyError, ValueError, RuntimeError):
        pass  # graceful
    except Exception as e:
        pytest.fail(f"Unexpected exception on double-delete: {type(e).__name__}: {e}")


@pytest.mark.adversarial
def test_get_body_invalid_id(session):
    """get_body('invalid') must raise KeyError or return an error dict — not crash."""
    try:
        result = session.get_body("totally_invalid_id")
        # If it returns a dict, it should indicate failure
        if isinstance(result, dict):
            assert result.get("ok") is False or result.get("error") is not None, (
                f"get_body('totally_invalid_id') returned a success dict: {result!r}; "
                f"an invalid id must yield ok=False or an 'error' key"
            )
    except (KeyError, ValueError, RuntimeError):
        pass  # graceful
    except Exception as e:
        pytest.fail(f"Unexpected exception type {type(e).__name__}: {e}")


@pytest.mark.adversarial
def test_get_mesh_invalid_id(session):
    """get_mesh('invalid') must be graceful."""
    assert_graceful(session.get_mesh, "nonexistent_body_id")


@pytest.mark.adversarial
def test_export_step_invalid_id(session, tmp_path):
    """export_step with an invalid body ID must be graceful."""
    out = str(tmp_path / "bad.step")
    assert_graceful(session.export_step, "bad_id", out)


# ══════════════════════════════════════════════════════════════════════════════
# Group 7 — Mid-operation failure recovery
# After any failed or errored operation the session must still be fully
# usable: registry intact, subsequent ops succeed, no zombie IDs.
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.adversarial
def test_failed_op_then_successful_op(session):
    """
    After a gracefully-failed boolean (bad id), a fresh valid boolean must still
    produce a correct result.  No session-level poison from the first failure.
    """
    # Trigger a graceful failure
    assert_graceful(session.boolean_subtract, "ghost_id_aaa", "ghost_id_bbb")

    # Now do a real operation — must work normally
    a_id = session.create_box(20.0, 20.0, 20.0)["id"]
    b_id = session.create_cylinder(25.0, 4.0)["id"]
    result = session.boolean_subtract(a_id, b_id)
    assert result is not None, "boolean_subtract returned None after prior failure"
    res_id = result.get("id") or result.get("body_id")
    assert res_id is not None, "boolean_subtract returned no id after prior failure"
    vol = float(session.get_body(res_id)["volume"])
    assert vol > 0, "Result body has zero volume after prior failure"


@pytest.mark.adversarial
def test_translate_invalid_id_then_valid(session):
    """translate('bad_id') must not crash, and translate on a valid body must still work."""
    assert_graceful(session.translate, "nonexistent_xyz", 5.0, 0.0, 0.0)

    box_id = session.create_box(10.0, 10.0, 10.0)["id"]
    vol_before = float(session.get_body(box_id)["volume"])
    # Valid translate — must not raise
    try:
        session.translate(box_id, 100.0, 0.0, 0.0)
    except (ValueError, RuntimeError):
        pass
    # Volume must be preserved regardless
    vol_after = float(session.get_body(box_id)["volume"])
    assert vol_after == pytest.approx(vol_before, rel=1e-5), (
        f"Volume changed after translate: {vol_before} → {vol_after}"
    )


@pytest.mark.adversarial
def test_fillet_invalid_id_then_valid(session):
    """fillet('bad_id') must be graceful; subsequent fillet on valid body must work."""
    assert_graceful(session.fillet, "bad_id_fillet", radius=2.0)

    box_id = session.create_box(10.0, 10.0, 10.0)["id"]
    vol_before = float(session.get_body(box_id)["volume"])
    # Fillet on valid body — may change volume (rounded corners reduce material)
    result = assert_graceful(session.fillet, box_id, radius=0.5)
    # Original body must still be accessible regardless
    vol_check = float(session.get_body(box_id)["volume"])
    assert vol_check > 0, "Body volume became zero/negative after fillet attempt"
    assert vol_check <= vol_before * 1.001, (
        f"Volume grew after fillet — should stay ≤ original: {vol_check} vs {vol_before}"
    )


@pytest.mark.adversarial
def test_chained_failures_dont_exhaust_registry(session):
    """
    50 consecutive operations with invalid IDs must not leave orphan entries
    in the registry or otherwise bloat it.
    """
    count_before = len(session.list_bodies())

    for i in range(50):
        assert_graceful(session.boolean_subtract, f"ghost_{i}", f"ghost_{i}_b")

    count_after = len(session.list_bodies())
    assert count_after == count_before, (
        f"Registry grew from {count_before} to {count_after} entries "
        f"after 50 failed operations — orphan bodies being created"
    )


@pytest.mark.adversarial
def test_get_body_after_failed_boolean_still_works(session):
    """
    After a failed boolean (bad input id), get_body on a pre-existing valid body
    must still return the correct volume.
    """
    valid_id = session.create_box(15.0, 15.0, 15.0)["id"]
    expected_vol = 15.0 ** 3

    # Provoke a failure
    assert_graceful(session.boolean_union, "nope_1", "nope_2")

    # Pre-existing body must still be correct
    body = session.get_body(valid_id)
    assert body is not None, "get_body returned None after an unrelated failure"
    vol = float(body["volume"])
    assert vol == pytest.approx(expected_vol, rel=1e-3), (
        f"get_body returned wrong volume after unrelated failure: {vol} vs {expected_vol}"
    )
