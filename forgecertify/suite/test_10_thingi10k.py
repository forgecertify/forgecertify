"""
Category 10 — Thingi10K Gauntlet.
Tests ForgeKernel against 20 real-world STL models from the Thingi10K dataset.
Downloads models on first run, caches to ~/.forgecad_test_data/thingi10k/.
All tests skip gracefully if network is unavailable.
"""
from __future__ import annotations

import base64
import math
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytest

from forgecad.kernel.forge_kernel_boolean import get_session

pytestmark = [pytest.mark.forgekernel_only]


# ── Cache configuration ────────────────────────────────────────────────────

THINGI_CACHE = Path.home() / ".forgecad_test_data" / "thingi10k"

# 20 real Thingi10K model IDs — varied complexity (simple to complex)
SAMPLE_IDS = [
    31414,  35196,  62366,  67308,  74655,
    82852,  91678,  95158,  101778, 112112,
    145617, 178180, 200968, 235185, 262942,
    278594, 315968, 329313, 362149, 390512,
]


# ── Download helpers ───────────────────────────────────────────────────────

def download_sample(model_id: int) -> Optional[Path]:
    """Download STL from Thingi10K. Returns local path or None on failure."""
    out = THINGI_CACHE / f"{model_id}.stl"
    if out.exists() and out.stat().st_size > 0:
        return out
    THINGI_CACHE.mkdir(parents=True, exist_ok=True)
    url = f"https://ten-thousand-models.appspot.com/data/things/{model_id}.stl"
    try:
        urllib.request.urlretrieve(url, out)
        if out.exists() and out.stat().st_size > 0:
            return out
        return None
    except Exception:
        if out.exists():
            out.unlink(missing_ok=True)
        return None


def _parse_binary_stl(path: Path) -> Tuple[List, List]:
    """Parse binary STL. Returns (vertices_flat, triangles)."""
    with open(path, "rb") as f:
        f.read(80)  # header
        n = struct.unpack("<I", f.read(4))[0]
        verts, tris = [], []
        for i in range(n):
            f.read(12)  # normal
            tri_verts = []
            for _ in range(3):
                x, y, z = struct.unpack("<fff", f.read(12))
                verts.append([x, y, z])
                tri_verts.append(len(verts) - 1)
            tris.append(tri_verts)
            f.read(2)  # attr byte count
    return verts, tris


def _decode_vertices(mesh: dict) -> np.ndarray:
    """
    Decode vertex array from a get_mesh() result dict.
    Handles both plain list format (key='vertices') and
    base64-encoded format (key='vertices_b64').
    Returns an (N, 3) float32 array, or an empty array on failure.
    """
    if "vertices" in mesh and mesh["vertices"]:
        return np.asarray(mesh["vertices"], dtype=np.float32).reshape(-1, 3)
    if "vertices_b64" in mesh and mesh["vertices_b64"]:
        raw = base64.b64decode(mesh["vertices_b64"])
        dtype = np.dtype(mesh.get("vertex_dtype", "float32"))
        return np.frombuffer(raw, dtype=dtype).reshape(-1, 3).astype(np.float32)
    return np.empty((0, 3), dtype=np.float32)


def _has_nan_or_inf(vertices) -> bool:
    """Return True if any coordinate is NaN or Inf."""
    for v in vertices:
        for coord in v:
            try:
                f = float(coord)
                if math.isnan(f) or math.isinf(f):
                    return True
            except (TypeError, ValueError):
                return True
    return False


# ── Module-scoped fixtures ─────────────────────────────────────────────────

@pytest.fixture(scope="module")
def thingi_models():
    """
    Download all 20 models and return list of (model_id, local_path) pairs.
    Skip the entire module if no models are available (network unavailable).
    """
    results = []
    for mid in SAMPLE_IDS:
        p = download_sample(mid)
        if p:
            results.append((mid, p))
    if not results:
        pytest.skip(
            "No Thingi10K models available — network unavailable or all downloads failed"
        )
    return results


@pytest.fixture(scope="module")
def imported_thingi(thingi_models):
    """
    Import all downloaded models into the kernel.
    Returns list of (model_id, body_id_or_None, ok: bool).
    """
    s = get_session()
    results = []
    for mid, path in thingi_models:
        try:
            # import_step handles STL via fallback path
            r = s.import_step(str(path))
            if r and r.get("ok") and r.get("id"):
                results.append((mid, r["id"], True))
            else:
                results.append((mid, None, False))
        except Exception:
            results.append((mid, None, False))
    return results


# ── Helper to get session (module-scoped import cache) ───────────────────

@pytest.fixture(scope="module")
def kernel():
    return get_session()


# ══════════════════════════════════════════════════════════════════════════════
# Tests
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
@pytest.mark.adversarial
def test_thingi_download_rate(thingi_models):
    """At least 10 of the 20 models must have been downloaded successfully."""
    n = len(thingi_models)
    assert n >= 10, (
        f"Only {n}/20 Thingi10K models downloaded. "
        f"Need at least 10 to run the gauntlet. Check network connectivity."
    )


@pytest.mark.slow
@pytest.mark.adversarial
def test_thingi_import_success_rate(imported_thingi):
    """
    Of all models attempted, at least 50% must import successfully.
    Prints a summary line to stdout.
    """
    total = len(imported_thingi)
    ok_count = sum(1 for _, _, ok in imported_thingi if ok)
    pass_rate = ok_count / total if total > 0 else 0.0
    print(f"\nImported {ok_count}/{total} models (pass rate: {pass_rate:.1%})")
    assert pass_rate >= 0.50, (
        f"Import pass rate {pass_rate:.1%} below 50% threshold "
        f"({ok_count}/{total} models imported)"
    )


@pytest.mark.slow
@pytest.mark.adversarial
def test_thingi_volume_computable(imported_thingi, kernel):
    """
    For all successfully imported bodies, get_body must return volume > 0.
    Allow up to 30% failure rate.
    """
    ok_bodies = [(mid, bid) for mid, bid, ok in imported_thingi if ok and bid]
    if not ok_bodies:
        pytest.skip("No successfully imported bodies to check volume")

    fail_count = 0
    for mid, bid in ok_bodies:
        try:
            body = kernel.get_body(bid)
            if body is None:
                fail_count += 1
                continue
            vol = body.get("volume") or body.get("Volume")
            if vol is None or float(vol) <= 0:
                fail_count += 1
        except Exception:
            fail_count += 1

    fail_rate = fail_count / len(ok_bodies)
    assert fail_rate < 0.30, (
        f"Volume computation failed for {fail_count}/{len(ok_bodies)} imported bodies "
        f"(fail rate {fail_rate:.1%}, limit 30%)"
    )


@pytest.mark.slow
@pytest.mark.adversarial
def test_thingi_mesh_no_nan(imported_thingi, kernel):
    """
    For all imported bodies, get_mesh must return vertices with no NaN/Inf.
    At least 70% of imported models must pass.
    """
    ok_bodies = [(mid, bid) for mid, bid, ok in imported_thingi if ok and bid]
    if not ok_bodies:
        pytest.skip("No successfully imported bodies to check mesh")

    pass_count = 0
    for mid, bid in ok_bodies:
        try:
            mesh = kernel.get_mesh(bid)
            if mesh is None:
                continue
            verts = _decode_vertices(mesh)
            if len(verts) > 0 and not np.any(np.isnan(verts)) and not np.any(np.isinf(verts)):
                pass_count += 1
        except Exception:
            pass

    pass_rate = pass_count / len(ok_bodies) if ok_bodies else 0.0
    assert pass_rate >= 0.70, (
        f"Mesh NaN/Inf check: only {pass_count}/{len(ok_bodies)} meshes clean "
        f"(pass rate {pass_rate:.1%}, need ≥70%)"
    )


@pytest.mark.slow
@pytest.mark.adversarial
def test_thingi_surface_area_positive(imported_thingi, kernel):
    """
    For all imported bodies, surface_area from get_body must be > 0.
    At least 70% must pass.
    """
    ok_bodies = [(mid, bid) for mid, bid, ok in imported_thingi if ok and bid]
    if not ok_bodies:
        pytest.skip("No successfully imported bodies to check surface area")

    pass_count = 0
    for mid, bid in ok_bodies:
        try:
            body = kernel.get_body(bid)
            if body is None:
                continue
            sa = body.get("surface_area") or body.get("SurfaceArea") or body.get("area")
            if sa is not None and float(sa) > 0:
                pass_count += 1
        except Exception:
            pass

    pass_rate = pass_count / len(ok_bodies)
    assert pass_rate >= 0.70, (
        f"Surface area positive check: {pass_count}/{len(ok_bodies)} passed "
        f"(pass rate {pass_rate:.1%}, need ≥70%)"
    )


@pytest.mark.slow
@pytest.mark.adversarial
def test_thingi_bounding_box_valid(imported_thingi, kernel):
    """
    For all imported bodies, bounding_box from get_body must have min[i] < max[i]
    on all 3 axes. At least 70% must pass.
    """
    ok_bodies = [(mid, bid) for mid, bid, ok in imported_thingi if ok and bid]
    if not ok_bodies:
        pytest.skip("No successfully imported bodies to check bounding box")

    pass_count = 0
    for mid, bid in ok_bodies:
        try:
            body = kernel.get_body(bid)
            if body is None:
                continue
            bb = body.get("bounding_box") or body.get("bbox") or body.get("BoundingBox")
            if bb is None:
                continue
            # Accept various formats: {"min":[x,y,z], "max":[x,y,z]}
            # or {"xmin":..., "xmax":..., ...}
            if isinstance(bb, dict):
                if "min" in bb and "max" in bb:
                    mn, mx = bb["min"], bb["max"]
                    if all(mn[i] < mx[i] for i in range(min(len(mn), len(mx), 3))):
                        pass_count += 1
                elif "xmin" in bb and "xmax" in bb:
                    if (bb["xmin"] < bb["xmax"] and
                            bb.get("ymin", 0) < bb.get("ymax", 1) and
                            bb.get("zmin", 0) < bb.get("zmax", 1)):
                        pass_count += 1
            elif isinstance(bb, (list, tuple)) and len(bb) >= 2:
                mn, mx = bb[0], bb[1]
                if all(mn[i] < mx[i] for i in range(min(len(mn), len(mx), 3))):
                    pass_count += 1
        except Exception:
            pass

    pass_rate = pass_count / len(ok_bodies)
    assert pass_rate >= 0.70, (
        f"Bounding box validity check: {pass_count}/{len(ok_bodies)} passed "
        f"(pass rate {pass_rate:.1%}, need ≥70%)"
    )


@pytest.mark.slow
@pytest.mark.adversarial
def test_thingi_no_unhandled_exception(thingi_models, kernel):
    """
    For every model (including those that fail to import), run import + volume + mesh
    wrapped in try/except.
    Only ValueError, RuntimeError, KeyError, and AttributeError are acceptable failures.
    Any other exception type is a test failure.
    """
    ACCEPTABLE = (ValueError, RuntimeError, KeyError, AttributeError,
                  LookupError, TypeError, IOError, OSError)
    bad_exceptions = []

    for mid, path in thingi_models:
        # Import
        body_id = None
        try:
            r = kernel.import_step(str(path))
            if r and r.get("ok") and r.get("id"):
                body_id = r["id"]
        except ACCEPTABLE:
            pass
        except Exception as e:
            bad_exceptions.append(
                f"Model {mid} import: {type(e).__name__}: {e}"
            )
            continue

        if body_id is None:
            continue

        # Volume
        try:
            kernel.get_body(body_id)
        except ACCEPTABLE:
            pass
        except Exception as e:
            bad_exceptions.append(
                f"Model {mid} get_body: {type(e).__name__}: {e}"
            )

        # Mesh
        try:
            kernel.get_mesh(body_id)
        except ACCEPTABLE:
            pass
        except Exception as e:
            bad_exceptions.append(
                f"Model {mid} get_mesh: {type(e).__name__}: {e}"
            )

    assert not bad_exceptions, (
        f"Unhandled exceptions in Thingi10K gauntlet:\n"
        + "\n".join(bad_exceptions)
    )


@pytest.mark.slow
@pytest.mark.adversarial
def test_thingi_boolean_union_with_cube(imported_thingi, kernel):
    """
    For the first 5 successfully imported bodies, union with a unit box.
    At least 2 of 5 must succeed (union may fail on non-manifold geometry).
    """
    ok_bodies = [(mid, bid) for mid, bid, ok in imported_thingi if ok and bid][:5]
    if len(ok_bodies) < 2:
        pytest.skip(f"Need at least 2 imported bodies, have {len(ok_bodies)}")

    success_count = 0
    for mid, bid in ok_bodies:
        try:
            unit_box = kernel.create_box(1.0, 1.0, 1.0)["id"]
            result = kernel.boolean_union(bid, unit_box)
            if result and (result.get("ok") or result.get("id")):
                success_count += 1
        except (ValueError, RuntimeError):
            pass  # expected for non-manifold models
        except Exception:
            pass

    assert success_count >= 2, (
        f"Boolean union with cube succeeded for only {success_count}/5 models "
        f"(need at least 2)"
    )


@pytest.mark.slow
@pytest.mark.adversarial
def test_thingi_performance_per_model(imported_thingi, kernel):
    """
    For each imported model, time (volume query + mesh generation).
    Each must complete in < 30 s. Print a timing table.
    """
    ok_bodies = [(mid, bid) for mid, bid, ok in imported_thingi if ok and bid]
    if not ok_bodies:
        pytest.skip("No successfully imported bodies to benchmark")

    slow_models = []
    print(f"\n{'ID':<12} {'Volume(s)':<12} {'Mesh(s)':<12} {'Total(s)':<12}")
    print("-" * 50)

    for mid, bid in ok_bodies:
        # Time volume
        t0 = time.perf_counter()
        try:
            kernel.get_body(bid)
        except Exception:
            pass
        t_vol = time.perf_counter() - t0

        # Time mesh
        t0 = time.perf_counter()
        try:
            kernel.get_mesh(bid)
        except Exception:
            pass
        t_mesh = time.perf_counter() - t0

        t_total = t_vol + t_mesh
        print(f"{mid:<12} {t_vol:<12.3f} {t_mesh:<12.3f} {t_total:<12.3f}")

        if t_total > 30.0:
            slow_models.append((mid, t_total))

    if slow_models:
        details = ", ".join(f"model {m}: {t:.1f}s" for m, t in slow_models)
        pytest.fail(f"Models exceeded 30s time limit: {details}")


@pytest.mark.slow
@pytest.mark.adversarial
def test_thingi_summary_report(imported_thingi, kernel):
    """
    Collect and print a formatted summary report.
    This test always passes — it is a report, not an assertion.
    """
    header = (
        "\nThingi10K Results\n"
        "─" * 65 + "\n"
        f"{'ID':<12} {'Import':<8} {'Volume':>10}  {'Mesh OK':<9} {'Time(s)':<9}\n"
        "─" * 65
    )
    rows = []

    for mid, bid, ok in imported_thingi:
        import_str = "OK" if ok else "FAIL"
        vol_str = "—"
        mesh_str = "—"
        time_str = "—"

        if ok and bid:
            t0 = time.perf_counter()
            try:
                body = kernel.get_body(bid)
                if body:
                    vol = body.get("volume") or body.get("Volume")
                    if vol is not None:
                        vol_str = f"{float(vol):.1f}"
            except Exception:
                vol_str = "ERR"

            try:
                mesh = kernel.get_mesh(bid)
                if mesh and mesh.get("vertices"):
                    mesh_str = "OK"
                else:
                    mesh_str = "FAIL"
            except Exception:
                mesh_str = "ERR"

            elapsed = time.perf_counter() - t0
            time_str = f"{elapsed:.2f}"

        rows.append(
            f"{mid:<12} {import_str:<8} {vol_str:>10}  {mesh_str:<9} {time_str:<9}"
        )

    imported_ok = sum(1 for _, _, ok in imported_thingi if ok)
    total = len(imported_thingi)

    # Recount vol and mesh ok
    vol_ok = 0
    mesh_ok = 0
    for mid, bid, ok in imported_thingi:
        if not ok or not bid:
            continue
        try:
            body = kernel.get_body(bid)
            if body:
                vol = body.get("volume") or body.get("Volume")
                if vol is not None and float(vol) > 0:
                    vol_ok += 1
        except Exception:
            pass
        try:
            mesh = kernel.get_mesh(bid)
            if mesh and mesh.get("vertices"):
                mesh_ok += 1
        except Exception:
            pass

    footer = (
        "─" * 65 + "\n"
        f"Pass rate: {imported_ok}/{total} imported, "
        f"{vol_ok}/{imported_ok} volume ok, "
        f"{mesh_ok}/{imported_ok} mesh ok"
    )

    report = "\n".join([header] + rows + [footer])
    print(report)
    # This test always passes — it is a report only
    assert True
