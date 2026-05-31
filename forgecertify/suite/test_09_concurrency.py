"""
Category 9 — Concurrency safety.
Verifies the kernel is safe under concurrent access from multiple threads.
Failures here mean data races, deadlocks, or corrupted state.

Note: many kernel implementations use an internal lock — these tests verify
the lock works correctly, not that ops run in true parallel.
"""
from __future__ import annotations

import concurrent.futures
import threading
import time
from typing import Any, Callable, List

import pytest

from forgecad.kernel.forge_kernel_boolean import get_session

pytestmark = [pytest.mark.forgekernel_only]


def run_concurrent(fns: List[Callable], timeout: float = 30) -> List[Any]:
    """Run a list of callables in parallel threads. Return list of results."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(fns)) as ex:
        futures = [ex.submit(fn) for fn in fns]
        return [f.result(timeout=timeout) for f in futures]


# ── local fixture ──────────────────────────────────────────────────────────

@pytest.fixture
def session():
    s = get_session()
    s.registry.clear()
    return s


# ══════════════════════════════════════════════════════════════════════════════
# Concurrent read tests
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_concurrent_reads_same_body(session):
    """
    16 threads all call get_body on the same pre-created box.
    All 16 volumes must equal the serial volume. No exceptions.
    """
    box_id = session.create_box(10.0, 10.0, 10.0)["id"]
    reference = session.get_body(box_id)
    ref_vol = reference.get("volume") or reference.get("Volume")
    assert ref_vol is not None, "Cannot get reference volume"

    errors: List[str] = []
    lock = threading.Lock()

    def read_body():
        try:
            body = session.get_body(box_id)
            vol = body.get("volume") or body.get("Volume")
            if vol != ref_vol:
                with lock:
                    errors.append(f"Volume mismatch: got {vol}, expected {ref_vol}")
        except Exception as e:
            with lock:
                errors.append(f"Exception: {type(e).__name__}: {e}")

    fns = [read_body] * 16
    run_concurrent(fns)
    assert not errors, f"Concurrent read errors:\n" + "\n".join(errors)


@pytest.mark.slow
def test_concurrent_reads_different_bodies(session):
    """
    16 threads, each reads one of 16 different pre-created bodies.
    Each volume must match what was returned at creation (via get_body after creation).
    No exceptions.
    """
    bodies = []
    for i in range(16):
        dim = float(i + 1)
        bid = session.create_box(dim, dim, dim)["id"]
        ref = session.get_body(bid)
        ref_vol = ref.get("volume") or ref.get("Volume")
        bodies.append((bid, ref_vol))

    errors: List[str] = []
    lock = threading.Lock()

    def make_reader(body_id, expected_vol):
        def reader():
            try:
                body = session.get_body(body_id)
                vol = body.get("volume") or body.get("Volume")
                if vol != expected_vol:
                    with lock:
                        errors.append(
                            f"Body {body_id}: expected {expected_vol}, got {vol}"
                        )
            except Exception as e:
                with lock:
                    errors.append(f"Exception on {body_id}: {type(e).__name__}: {e}")
        return reader

    fns = [make_reader(bid, evol) for bid, evol in bodies]
    run_concurrent(fns)
    assert not errors, "Concurrent reads of different bodies failed:\n" + "\n".join(errors)


@pytest.mark.slow
def test_concurrent_mesh_reads(session):
    """
    8 threads each call get_mesh on different pre-created bodies.
    All must return non-empty vertex lists. No exceptions.
    """
    body_ids = []
    for i in range(8):
        dim = float(i + 2)
        bid = session.create_box(dim, dim, dim)["id"]
        body_ids.append(bid)

    errors: List[str] = []
    lock = threading.Lock()

    def make_mesh_reader(body_id):
        def reader():
            try:
                mesh = session.get_mesh(body_id)
                # Binary format uses vertex_count; list format uses vertices
                vc = 0
                if mesh:
                    vc = mesh.get("vertex_count") or len(mesh.get("vertices") or [])
                if not vc:
                    with lock:
                        errors.append(f"Empty/None mesh for body {body_id}")
            except Exception as e:
                with lock:
                    errors.append(f"Exception on {body_id}: {type(e).__name__}: {e}")
        return reader

    fns = [make_mesh_reader(bid) for bid in body_ids]
    run_concurrent(fns)
    assert not errors, "Concurrent mesh reads failed:\n" + "\n".join(errors)


# ══════════════════════════════════════════════════════════════════════════════
# Concurrent creation tests
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_concurrent_primitive_creation(session):
    """
    8 threads each create 5 boxes.
    After all done, at least 30 IDs should have been returned (no crashes).
    """
    created_ids: List[str] = []
    lock = threading.Lock()
    errors: List[str] = []

    def create_boxes():
        local_ids = []
        for j in range(5):
            try:
                r = session.create_box(float(j + 1), float(j + 1), float(j + 1))
                if r and r.get("id"):
                    local_ids.append(r["id"])
            except Exception as e:
                with lock:
                    errors.append(f"Exception: {type(e).__name__}: {e}")
        with lock:
            created_ids.extend(local_ids)

    fns = [create_boxes] * 8
    run_concurrent(fns)
    assert not errors, "Exceptions during concurrent creation:\n" + "\n".join(errors)
    assert len(created_ids) >= 30, (
        f"Expected at least 30 created IDs, got {len(created_ids)}"
    )


@pytest.mark.slow
def test_concurrent_creation_different_types(session):
    """
    4 threads simultaneously create different primitive types.
    No exceptions allowed.
    """
    errors: List[str] = []
    lock = threading.Lock()

    def create_boxes():
        for _ in range(3):
            try:
                session.create_box(5.0, 5.0, 5.0)
            except Exception as e:
                with lock:
                    errors.append(f"Box: {type(e).__name__}: {e}")

    def create_spheres():
        for _ in range(3):
            try:
                session.create_sphere(5.0)
            except Exception as e:
                with lock:
                    errors.append(f"Sphere: {type(e).__name__}: {e}")

    def create_cylinders():
        for _ in range(3):
            try:
                session.create_cylinder(10.0, 3.0)
            except Exception as e:
                with lock:
                    errors.append(f"Cylinder: {type(e).__name__}: {e}")

    def create_tori():
        for _ in range(3):
            try:
                session.create_torus(5.0, 1.5)
            except Exception as e:
                with lock:
                    errors.append(f"Torus: {type(e).__name__}: {e}")

    run_concurrent([create_boxes, create_spheres, create_cylinders, create_tori])
    assert not errors, "Exceptions during concurrent mixed creation:\n" + "\n".join(errors)


# ══════════════════════════════════════════════════════════════════════════════
# Concurrent boolean operation tests
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_concurrent_boolean_ops(session):
    """
    Pre-create 8 pairs of bodies.
    4 threads each run 2 boolean_union ops on different pairs.
    No exceptions allowed; ok=False is acceptable (graceful failure).
    """
    pairs: List[tuple] = []
    for i in range(8):
        a = session.create_box(10.0, 10.0, 10.0)["id"]
        b = session.create_box(10.0, 10.0, 10.0)["id"]
        session.translate(b, float(i * 2), 0.0, 0.0)
        pairs.append((a, b))

    errors: List[str] = []
    lock = threading.Lock()

    def make_union_worker(pair_slice):
        def worker():
            for a_id, b_id in pair_slice:
                try:
                    session.boolean_union(a_id, b_id)
                except (ValueError, RuntimeError):
                    pass  # graceful failure OK
                except Exception as e:
                    with lock:
                        errors.append(f"Unexpected exception: {type(e).__name__}: {e}")
        return worker

    # Split 8 pairs across 4 threads (2 pairs each)
    fns = [make_union_worker(pairs[i * 2:(i + 1) * 2]) for i in range(4)]
    run_concurrent(fns)
    assert not errors, "Unexpected exceptions in concurrent booleans:\n" + "\n".join(errors)


# ══════════════════════════════════════════════════════════════════════════════
# Mixed read/write tests
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_read_during_write(session):
    """
    Thread A creates 20 bodies with a small sleep between each.
    Thread B calls list_bodies() 20 times in a loop.
    No exceptions from either thread.
    """
    errors: List[str] = []
    lock = threading.Lock()

    def writer():
        for i in range(20):
            try:
                session.create_box(float(i + 1), float(i + 1), float(i + 1))
                time.sleep(0.01)
            except Exception as e:
                with lock:
                    errors.append(f"Writer exception: {type(e).__name__}: {e}")

    def reader():
        for _ in range(20):
            try:
                session.list_bodies()
                time.sleep(0.005)
            except Exception as e:
                with lock:
                    errors.append(f"Reader exception: {type(e).__name__}: {e}")

    run_concurrent([writer, reader])
    assert not errors, "Exceptions during read/write interleaving:\n" + "\n".join(errors)


@pytest.mark.slow
def test_volume_stability_during_boolean(session):
    """
    Thread A reads get_body(X) volume 50 times.
    Thread B runs 5 boolean ops on *different* bodies.
    All 50 readings of X's volume must be identical.
    """
    # Create the stable body X
    x_id = session.create_box(15.0, 15.0, 15.0)["id"]
    ref = session.get_body(x_id)
    ref_vol = ref.get("volume") or ref.get("Volume")

    volumes: List[Any] = []
    vol_lock = threading.Lock()
    errors: List[str] = []

    def volume_reader():
        for _ in range(50):
            try:
                body = session.get_body(x_id)
                v = body.get("volume") or body.get("Volume")
                with vol_lock:
                    volumes.append(v)
            except Exception as e:
                with vol_lock:
                    errors.append(f"Reader: {type(e).__name__}: {e}")

    def boolean_worker():
        for i in range(5):
            try:
                a = session.create_box(8.0, 8.0, 8.0)["id"]
                b = session.create_cylinder(10.0, 2.0)["id"]
                session.translate(b, float(i * 3), 0.0, 0.0)
                session.boolean_subtract(a, b)
            except (ValueError, RuntimeError):
                pass
            except Exception as e:
                with vol_lock:
                    errors.append(f"Worker: {type(e).__name__}: {e}")

    run_concurrent([volume_reader, boolean_worker])

    assert not errors, "Exceptions during volume stability test:\n" + "\n".join(errors)
    assert len(volumes) == 50, f"Expected 50 volume readings, got {len(volumes)}"
    distinct = set(str(v) for v in volumes)  # str to handle float edge cases
    assert len(distinct) == 1, (
        f"Body X volume changed during concurrent boolean ops on other bodies: "
        f"{distinct}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Deadlock / liveness tests
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_no_deadlock_timeout(session):
    """
    Run 4 concurrent boolean_union ops. Must complete within 30 s.
    If the kernel deadlocks, this test will timeout and fail.
    """
    pairs: List[tuple] = []
    for _ in range(4):
        a = session.create_box(10.0, 10.0, 10.0)["id"]
        b = session.create_box(10.0, 10.0, 10.0)["id"]
        session.translate(b, 5.0, 0.0, 0.0)
        pairs.append((a, b))

    def union_worker(pair):
        a_id, b_id = pair
        try:
            return session.boolean_union(a_id, b_id)
        except (ValueError, RuntimeError):
            return None

    fns = [lambda p=p: union_worker(p) for p in pairs]
    # run_concurrent has 30s timeout — will raise on deadlock
    results = run_concurrent(fns, timeout=30)
    # All futures resolved (no timeout) — test passes
    assert len(results) == 4, "Expected 4 results from concurrent unions"


# ══════════════════════════════════════════════════════════════════════════════
# Error isolation & state consistency
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_exception_isolation(session):
    """
    8 threads: 4 run valid ops (create_box), 4 run invalid ops (boolean with bad ID).
    The 4 valid threads must all succeed.
    The 4 invalid threads must raise gracefully (not crash the process).
    """
    valid_results: List[str] = []
    valid_lock = threading.Lock()
    bad_exceptions: List[type] = []
    bad_lock = threading.Lock()

    def valid_worker():
        r = session.create_box(5.0, 5.0, 5.0)
        if r and r.get("id"):
            with valid_lock:
                valid_results.append(r["id"])

    def invalid_worker():
        try:
            session.boolean_union("nonexistent_id_aaa", "nonexistent_id_bbb")
        except Exception as e:
            with bad_lock:
                bad_exceptions.append(type(e))

    fns = [valid_worker] * 4 + [invalid_worker] * 4
    run_concurrent(fns)

    assert len(valid_results) == 4, (
        f"Expected 4 valid creates, got {len(valid_results)}"
    )
    # All invalid workers should have raised something, or returned gracefully
    unacceptable = [t for t in bad_exceptions
                    if t not in (ValueError, RuntimeError, KeyError, TypeError,
                                 AttributeError, LookupError)]
    assert not unacceptable, (
        f"Invalid workers raised unacceptable exception types: {unacceptable}"
    )


@pytest.mark.slow
def test_state_consistent_after_concurrent_creates(session):
    """
    Run 8 concurrent create_box ops.
    After all finish, for each returned ID: get_body must succeed and volume > 0.
    """
    created_ids: List[str] = []
    lock = threading.Lock()

    def create_and_record():
        r = session.create_box(7.0, 7.0, 7.0)
        if r and r.get("id"):
            with lock:
                created_ids.append(r["id"])

    fns = [create_and_record] * 8
    run_concurrent(fns)

    assert len(created_ids) > 0, "No bodies were created"

    failures = []
    for body_id in created_ids:
        body = session.get_body(body_id)
        if body is None:
            failures.append(f"{body_id}: get_body returned None")
            continue
        vol = body.get("volume") or body.get("Volume") or 0
        if float(vol) <= 0:
            failures.append(f"{body_id}: volume={vol} (not positive)")

    assert not failures, "State inconsistent after concurrent creates:\n" + "\n".join(failures)


@pytest.mark.slow
def test_clear_safety(session):
    """
    Pre-create 20 bodies.
    While 4 threads are reading volumes, call clear() from the main thread.
    No unhandled exceptions (some reads may fail gracefully after clear — that's OK).
    """
    body_ids = []
    for i in range(20):
        r = session.create_box(float(i + 1), float(i + 1), float(i + 1))
        if r and r.get("id"):
            body_ids.append(r["id"])

    unhandled: List[str] = []
    lock = threading.Lock()
    stop_event = threading.Event()

    def continuous_reader():
        while not stop_event.is_set():
            for bid in body_ids:
                try:
                    session.get_body(bid)
                except (ValueError, RuntimeError, KeyError, AttributeError):
                    pass  # graceful post-clear failures are OK
                except Exception as e:
                    with lock:
                        unhandled.append(f"Unhandled: {type(e).__name__}: {e}")
            time.sleep(0.001)

    threads = [threading.Thread(target=continuous_reader, daemon=True)
               for _ in range(4)]
    for t in threads:
        t.start()

    # Let readers run briefly, then clear
    time.sleep(0.05)
    try:
        session.registry.clear()
    except Exception as e:
        unhandled.append(f"clear() itself raised: {type(e).__name__}: {e}")

    # Let readers notice the clear
    time.sleep(0.05)
    stop_event.set()
    for t in threads:
        t.join(timeout=5.0)

    assert not unhandled, (
        "Unhandled exceptions during concurrent reads + clear:\n"
        + "\n".join(unhandled)
    )
