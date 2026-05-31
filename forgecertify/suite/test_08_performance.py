"""
Category 8 — Performance contracts.
Verifies that kernel operations meet timing SLAs and scale correctly.
Every test here is a hard contract — if ForgeKernel is production-ready,
these must pass.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

from forgecad.kernel.forge_kernel_boolean import get_session

pytestmark = [pytest.mark.forgekernel_only]


def time_op(fn, *args, **kwargs):
    """Return (elapsed_seconds, result)."""
    t0 = time.perf_counter()
    r = fn(*args, **kwargs)
    return time.perf_counter() - t0, r


# ── local fixture — fresh session per test ─────────────────────────────────

@pytest.fixture
def session():
    s = get_session()
    s.registry.clear()
    return s


# ══════════════════════════════════════════════════════════════════════════════
# Absolute SLA contracts
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_box_creation_under_1s(session):
    """create_box must complete in under 1.0 s."""
    elapsed, result = time_op(session.create_box, 10.0, 10.0, 10.0)
    assert result and result.get("id"), "create_box returned no id"
    assert elapsed < 1.0, f"create_box took {elapsed:.3f}s — SLA is 1.0s"


@pytest.mark.slow
def test_sphere_creation_under_1s(session):
    """create_sphere must complete in under 1.0 s."""
    elapsed, result = time_op(session.create_sphere, 10.0)
    assert result and result.get("id"), "create_sphere returned no id"
    assert elapsed < 1.0, f"create_sphere took {elapsed:.3f}s — SLA is 1.0s"


@pytest.mark.slow
def test_cylinder_creation_under_1s(session):
    """create_cylinder must complete in under 1.0 s."""
    elapsed, result = time_op(session.create_cylinder, 20.0, 5.0)
    assert result and result.get("id"), "create_cylinder returned no id"
    assert elapsed < 1.0, f"create_cylinder took {elapsed:.3f}s — SLA is 1.0s"


@pytest.mark.slow
def test_simple_union_under_10s(session):
    """boolean_union of two boxes must complete in under 10.0 s."""
    a_id = session.create_box(10.0, 10.0, 10.0)["id"]
    b_id = session.create_box(10.0, 10.0, 10.0)["id"]
    session.translate(b_id, 5.0, 0.0, 0.0)
    elapsed, result = time_op(session.boolean_union, a_id, b_id)
    assert result is not None, "boolean_union returned None"
    assert elapsed < 10.0, f"boolean_union took {elapsed:.3f}s — SLA is 10.0s"


@pytest.mark.slow
def test_simple_subtract_under_10s(session):
    """boolean_subtract of cylinder from box must complete in under 10.0 s."""
    box_id = session.create_box(20.0, 20.0, 20.0)["id"]
    cyl_id = session.create_cylinder(25.0, 3.0)["id"]
    elapsed, result = time_op(session.boolean_subtract, box_id, cyl_id)
    assert result is not None, "boolean_subtract returned None"
    assert elapsed < 10.0, f"boolean_subtract took {elapsed:.3f}s — SLA is 10.0s"


@pytest.mark.slow
def test_get_mesh_under_10s(session):
    """get_mesh on a sphere must complete in under 10.0 s."""
    sph_id = session.create_sphere(10.0)["id"]
    elapsed, mesh = time_op(session.get_mesh, sph_id)
    assert mesh is not None, "get_mesh returned None"
    assert elapsed < 10.0, f"get_mesh took {elapsed:.3f}s — SLA is 10.0s"


@pytest.mark.slow
def test_volume_query_under_1s(session):
    """get_body (volume query) on a box must complete in under 1.0 s."""
    box_id = session.create_box(10.0, 10.0, 10.0)["id"]
    elapsed, body = time_op(session.get_body, box_id)
    assert body is not None, "get_body returned None"
    assert elapsed < 1.0, f"get_body took {elapsed:.3f}s — SLA is 1.0s"


# ══════════════════════════════════════════════════════════════════════════════
# Scaling contracts
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_primitive_creation_scales_linearly(session):
    """
    Time for 50 box creations must be < 200× the time for 1 creation.
    Allows per-call overhead but rejects exponential growth.
    """
    # Warm up
    session.create_box(1.0, 1.0, 1.0)

    # Time single creation
    t_single, _ = time_op(session.create_box, 5.0, 5.0, 5.0)
    # Avoid divide-by-zero / noise floor
    t_single = max(t_single, 1e-6)

    # Time 50 creations
    t0 = time.perf_counter()
    for _ in range(50):
        session.create_box(5.0, 5.0, 5.0)
    t_fifty = time.perf_counter() - t0

    ratio = t_fifty / t_single
    assert ratio < 200, (
        f"50 box creations took {ratio:.1f}× a single creation — "
        f"suggests super-linear scaling (single={t_single*1000:.2f}ms, "
        f"fifty={t_fifty*1000:.2f}ms)"
    )


@pytest.mark.slow
def test_volume_query_constant_time(session):
    """
    Volume query should be O(1) — querying 1 body vs 50 different bodies
    should not scale worse than 100×.
    """
    # Create 50 bodies
    ids = [session.create_box(float(i + 1), float(i + 1), float(i + 1))["id"]
           for i in range(50)]

    # Time a single query
    t_single, _ = time_op(session.get_body, ids[0])
    t_single = max(t_single, 1e-6)

    # Time 50 queries (one per different body)
    t0 = time.perf_counter()
    for body_id in ids:
        session.get_body(body_id)
    t_fifty = time.perf_counter() - t0

    ratio = t_fifty / t_single
    assert ratio < 100, (
        f"50 volume queries took {ratio:.1f}× a single query — "
        f"volume should be O(1) from stored property"
    )


@pytest.mark.slow
def test_sequential_booleans_sublinear(session):
    """
    5 sequential boolean_subtract ops should not degrade exponentially.
    Total time must be < 5 × single_subtract_time × 2 (2× safety margin).
    """
    # Measure a single subtract
    a = session.create_box(30.0, 30.0, 30.0)["id"]
    c0 = session.create_cylinder(35.0, 2.0)["id"]
    session.translate(c0, 5.0, 0.0, 0.0)
    t_single, result = time_op(session.boolean_subtract, a, c0)
    t_single = max(t_single, 0.01)  # floor at 10 ms to avoid noise

    # Now do 5 sequential subtracts from a fresh base body
    base_id = session.create_box(60.0, 60.0, 60.0)["id"]
    offsets = [(8, 0, 0), (-8, 0, 0), (0, 8, 0), (0, -8, 0), (0, 0, 8)]
    t0 = time.perf_counter()
    for dx, dy, dz in offsets:
        cyl = session.create_cylinder(70.0, 2.5)["id"]
        session.translate(cyl, float(dx), float(dy), float(dz))
        r = session.boolean_subtract(base_id, cyl)
        if r and r.get("id"):
            base_id = r["id"]
    t_total = time.perf_counter() - t0

    limit = t_single * 5 * 2
    assert t_total < limit, (
        f"5 sequential subtracts took {t_total:.3f}s, "
        f"limit is {limit:.3f}s (5 × {t_single:.3f}s × 2)"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Determinism contracts
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_repeated_volume_identical(session):
    """
    Calling get_body 20 times on the same body must return bit-identical volumes.
    Volume must be deterministic — not recomputed with floating-point variance.
    """
    box_id = session.create_box(7.0, 11.0, 13.0)["id"]
    volumes = []
    for _ in range(20):
        body = session.get_body(box_id)
        assert body is not None, "get_body returned None"
        volumes.append(body.get("volume") or body.get("Volume"))

    assert all(v is not None for v in volumes), "Some volume queries returned None"
    assert len(set(volumes)) == 1, (
        f"Volume not bit-identical across 20 calls — "
        f"got {len(set(volumes))} distinct values: {set(volumes)}"
    )


@pytest.mark.slow
def test_repeated_boolean_deterministic(session):
    """
    Create same box+cylinder geometry 3 times from scratch and subtract.
    All result volumes must be within 0.001% of each other.
    """
    volumes = []
    for _ in range(3):
        session.registry.clear()
        box_id = session.create_box(20.0, 20.0, 20.0)["id"]
        cyl_id = session.create_cylinder(25.0, 3.0)["id"]
        result = session.boolean_subtract(box_id, cyl_id)
        if result and result.get("id"):
            body = session.get_body(result["id"])
            if body:
                v = body.get("volume") or body.get("Volume")
                if v is not None:
                    volumes.append(float(v))

    assert len(volumes) >= 2, (
        f"Could not get enough volume readings for determinism check — got {len(volumes)}"
    )

    vmin, vmax = min(volumes), max(volumes)
    if vmax > 0:
        rel_spread = (vmax - vmin) / vmax
        assert rel_spread < 1e-5, (
            f"Boolean subtract volumes not deterministic: "
            f"spread={rel_spread:.2e} (values: {volumes})"
        )


@pytest.mark.slow
def test_mesh_vertex_count_stable(session):
    """
    Calling get_mesh 5 times on the same body must return identical vertex counts.
    Mesh tessellation must be deterministic.
    """
    sph_id = session.create_sphere(8.0)["id"]
    counts = []
    for _ in range(5):
        mesh = session.get_mesh(sph_id)
        assert mesh is not None, "get_mesh returned None"
        # get_mesh returns binary format with vertex_count; fall back to len(vertices)
        # for implementations that still return a vertex list.
        count = mesh.get("vertex_count") or len(mesh.get("vertices") or [])
        counts.append(count)

    assert len(set(counts)) == 1, (
        f"Mesh vertex count not stable across 5 calls: {counts}"
    )
    assert counts[0] > 0, "Mesh has zero vertices"


# ══════════════════════════════════════════════════════════════════════════════
# Memory proxy contract
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_100_bodies_no_degradation(session):
    """
    Create 100 boxes to populate the registry, then time creating one more.
    That final creation must be < 5× the first creation time.
    (Detects GC explosion or O(n) registry insertion.)
    """
    # Time the very first creation
    t_first, r = time_op(session.create_box, 1.0, 1.0, 1.0)
    t_first = max(t_first, 1e-5)  # noise floor
    assert r and r.get("id"), "First create_box failed"

    # Create 99 more bodies to fill the registry
    for i in range(99):
        session.create_box(float(i % 10 + 1), float(i % 7 + 1), float(i % 5 + 1))

    # Time one final creation with a full registry
    t_final, r_final = time_op(session.create_box, 3.0, 3.0, 3.0)
    assert r_final and r_final.get("id"), "Final create_box failed"

    ratio = t_final / t_first
    assert ratio < 5.0, (
        f"Create time degraded {ratio:.1f}× after 100 bodies in registry "
        f"(first={t_first*1000:.2f}ms, final={t_final*1000:.2f}ms) — "
        f"possible O(n) registry insertion or GC pressure"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Memory bounds contracts
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_registry_no_leak_after_deletes(session):
    """
    Create 200 bodies, delete them all, then create 200 more.
    The registry length after the second batch must equal 200 (not 400).
    Detects body-ID leaks or phantom entries surviving delete().
    """
    first_batch = [
        session.create_box(float(i % 10 + 1), float(i % 7 + 1), 3.0)["id"]
        for i in range(200)
    ]
    for bid in first_batch:
        try:
            session.registry.delete(bid)
        except (KeyError, ValueError, RuntimeError):
            pass  # already deleted or no-op

    assert len(session.list_bodies()) == 0, (
        "Registry not empty after deleting all 200 bodies — phantom entries present"
    )

    # Second batch must work normally
    second_batch = [
        session.create_box(float(i % 10 + 1), float(i % 7 + 1), 3.0)["id"]
        for i in range(200)
    ]
    assert len(session.list_bodies()) == 200, (
        f"Expected 200 bodies after second batch, got {len(session.list_bodies())}"
    )
    # Spot-check: every second-batch id is accessible
    for bid in second_batch[:10]:
        body = session.get_body(bid)
        assert body is not None and body.get("volume", 0) > 0, (
            f"Body {bid} from second batch is inaccessible after delete/recreate cycle"
        )


@pytest.mark.slow
def test_rss_growth_bounded_500_bodies():
    """
    Create 500 boxes in a fresh session.
    Resident Set Size (RSS) growth must be < 256 MB.

    ForgeCAD is macOS / Linux native.  This test uses POSIX resource.getrusage
    and is skipped on Windows because ForgeCAD does not run there — Windows
    is supported only via the web UI on a macOS/Linux host.  The Windows test
    runner exists for CAD-kernel comparison purposes (e.g., vs SolidWorks),
    not for running ForgeCAD itself.
    """
    import sys
    try:
        import resource
    except ImportError:
        pytest.skip(
            "resource module not available — ForgeCAD runs on macOS/Linux only; "
            "Windows is supported via web UI only (see CLAUDE.md Platform Support)"
        )

    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    s = get_session()
    s.registry.clear()
    for i in range(500):
        s.create_box(float(i % 20 + 1), float(i % 15 + 1), float(i % 10 + 1))

    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # macOS reports in bytes; Linux in kilobytes
    if sys.platform == "darwin":
        delta_mb = (rss_after - rss_before) / (1024 * 1024)
    else:
        delta_mb = (rss_after - rss_before) / 1024  # KB → MB

    limit_mb = 256.0
    assert delta_mb < limit_mb, (
        f"RSS grew by {delta_mb:.1f} MB when creating 500 bodies — "
        f"limit is {limit_mb} MB (possible memory leak or over-allocation)"
    )
