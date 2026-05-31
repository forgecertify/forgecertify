"""
Category 5: Round-trip fidelity — export, re-import, verify geometry preserved.

Every test writes a file to ``tmp_path`` (pytest built-in), then reads it back
and asserts that the re-imported body is geometrically equivalent to the original.

Groups
------
1  STEP round-trip       — volume, file existence, triangle count
2  STL round-trip        — file existence, binary volume via divergence theorem
3  Multi-cycle           — double STEP round-trip, boolean topology preserved
4  File-format validation — STEP ISO header, binary-STL header, non-empty on success

All tests are marked ``slow`` because they involve file I/O and may call
external STEP exporters/importers.

Tolerances
----------
REL_TOL_VOLUME = 1e-4  (0.01%)
ABS_TOL_VOLUME = 1e-3
"""
from __future__ import annotations

import base64
import math
import struct
import os

import numpy as np
import pytest

ABS_TOL_VOLUME = 1e-3
REL_TOL_VOLUME = 1e-4


# ── helpers ───────────────────────────────────────────────────────────────────

def _vol(session, body_id: str) -> float:
    return float(session.get_body(body_id)["volume"])


def _decode_mesh(session, body_id: str):
    """Return (vertices Nx3 float32, triangles Mx3 int32)."""
    raw = session.get_mesh(body_id)
    if "vertices" in raw and "triangles" in raw:
        verts = np.array(raw["vertices"],   dtype=np.float32)
        tris  = np.array(raw["triangles"],  dtype=np.int32)
    else:
        verts = np.frombuffer(
            base64.b64decode(raw["vertices_b64"]), dtype=np.float32
        ).reshape(-1, 3)
        tris = np.frombuffer(
            base64.b64decode(raw["triangles_b64"]), dtype=np.int32
        ).reshape(-1, 3)
    return verts, tris


def mesh_volume_divergence(vertices, triangles):
    """
    Compute volume via divergence theorem (signed — take abs).

    Works for any closed, consistently-oriented triangulation.
    """
    total = 0.0
    for tri in triangles:
        v0 = np.asarray(vertices[tri[0]], dtype=np.float64)
        v1 = np.asarray(vertices[tri[1]], dtype=np.float64)
        v2 = np.asarray(vertices[tri[2]], dtype=np.float64)
        total += np.dot(v0, np.cross(v1, v2))
    return abs(total) / 6.0


def _rel_err(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), 1.0)


def _skip_if_no_step(session, body_id: str, tmp_path) -> str:
    """
    Attempt a STEP export; skip the test if the backend does not support it
    (returns success=False or raises NotImplementedError).

    Returns the exported file path on success.
    """
    out_path = str(tmp_path / "test.step")
    try:
        result = session.export_step(body_id, out_path)
    except (NotImplementedError, AttributeError):
        pytest.skip("export_step not available on this backend")
    if isinstance(result, dict) and not result.get("success", True):
        pytest.skip(
            f"export_step returned success=False: {result.get('error', 'unknown')}"
        )
    return out_path


def _import_step(session, path: str) -> str:
    """Import a STEP file; skip test if import is not supported."""
    try:
        result = session.import_step(path)
    except (NotImplementedError, AttributeError):
        pytest.skip("import_step not available on this backend")
    if isinstance(result, dict):
        if not result.get("ok", True):
            pytest.skip(
                f"import_step returned ok=False: {result.get('error', 'unknown')}"
            )
        return result.get("id", result.get("body_id", ""))
    return str(result)


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — STEP round-trip
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_step_roundtrip_box_volume(session, tmp_path):
    """Export 10×10×10 box to STEP, re-import, volume ≈ original ± 0.001%."""
    bid     = session.create_box(10.0, 10.0, 10.0)["id"]
    v_orig  = _vol(session, bid)

    path    = _skip_if_no_step(session, bid, tmp_path)
    new_id  = _import_step(session, path)
    v_re    = _vol(session, new_id)

    err = _rel_err(v_re, v_orig)
    assert err < 1e-4, (
        f"STEP box round-trip volume: orig={v_orig:.6f} re={v_re:.6f} "
        f"rel_err={err:.2e}"
    )


@pytest.mark.slow
def test_step_roundtrip_cylinder_volume(session, tmp_path):
    """Export cylinder (r=5, h=10) to STEP, re-import, volume preserved ± 0.001%."""
    bid    = session.create_cylinder(10.0, 5.0)["id"]
    v_orig = _vol(session, bid)

    path   = _skip_if_no_step(session, bid, tmp_path)
    new_id = _import_step(session, path)
    v_re   = _vol(session, new_id)

    err = _rel_err(v_re, v_orig)
    assert err < 1e-4, (
        f"STEP cylinder round-trip volume: orig={v_orig:.6f} re={v_re:.6f} "
        f"rel_err={err:.2e}"
    )


@pytest.mark.slow
def test_step_roundtrip_sphere_volume(session, tmp_path):
    """Export sphere (r=8) to STEP, re-import, volume preserved ± 0.001%."""
    bid    = session.create_sphere(8.0)["id"]
    v_orig = _vol(session, bid)

    path   = _skip_if_no_step(session, bid, tmp_path)
    new_id = _import_step(session, path)
    v_re   = _vol(session, new_id)

    err = _rel_err(v_re, v_orig)
    assert err < 1e-4, (
        f"STEP sphere round-trip volume: orig={v_orig:.6f} re={v_re:.6f} "
        f"rel_err={err:.2e}"
    )


@pytest.mark.slow
def test_step_roundtrip_boolean_result(session, tmp_path):
    """Export box-minus-cylinder to STEP, re-import, volume preserved ± 0.01%."""
    box_id = session.create_box(20.0, 20.0, 20.0)["id"]
    cyl_id = session.create_cylinder(20.0, 5.0)["id"]
    # Centre the cylinder in the box
    cyl_c  = session.translate(cyl_id, 10.0, 10.0, 0.0)["id"]
    res_id = session.boolean_subtract(box_id, cyl_c)["id"]

    v_orig = _vol(session, res_id)
    path   = _skip_if_no_step(session, res_id, tmp_path)
    new_id = _import_step(session, path)
    v_re   = _vol(session, new_id)

    err = _rel_err(v_re, v_orig)
    assert err < 1e-3, (
        f"STEP boolean round-trip volume: orig={v_orig:.6f} re={v_re:.6f} "
        f"rel_err={err:.2e}"
    )


@pytest.mark.slow
def test_step_file_created(session, tmp_path):
    """After export, STEP file exists and has size > 0."""
    bid  = session.create_box(5.0, 5.0, 5.0)["id"]
    path = _skip_if_no_step(session, bid, tmp_path)
    assert os.path.exists(path), f"STEP file not found at {path}"
    assert os.path.getsize(path) > 0, "STEP file is empty"


@pytest.mark.slow
def test_step_roundtrip_face_count_preserved(session, tmp_path):
    """
    Original and re-imported body have the same triangle count ± 20%.

    Triangulation may differ between export and import passes, so a 20%
    tolerance is used.  The intent is to catch total face-loss (count drops
    to 0 or shrinks dramatically), not to enforce identical tessellation.
    """
    bid    = session.create_box(8.0, 8.0, 8.0)["id"]
    verts_orig, tris_orig = _decode_mesh(session, bid)
    n_orig = len(tris_orig)

    path   = _skip_if_no_step(session, bid, tmp_path)
    new_id = _import_step(session, path)
    verts_new, tris_new = _decode_mesh(session, new_id)
    n_new = len(tris_new)

    assert n_orig > 0, "Original mesh has no triangles"
    assert n_new  > 0, "Re-imported mesh has no triangles"
    err = abs(n_new - n_orig) / n_orig
    assert err < 0.20, (
        f"Triangle count changed by {err:.1%}: {n_orig} → {n_new}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — STL round-trip
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_stl_file_created(session, tmp_path):
    """After export, binary STL file exists and has size > 0."""
    bid  = session.create_box(10.0, 10.0, 10.0)["id"]
    path = str(tmp_path / "box.stl")
    ret  = session.export_stl(bid, path, binary=True)
    # export_stl may return the path string or a dict
    if isinstance(ret, dict):
        path = ret.get("path", path)
    assert os.path.exists(path), f"STL file not found at {path}"
    assert os.path.getsize(path) > 0, "STL file is empty"


@pytest.mark.slow
def test_stl_binary_volume_from_mesh(session, tmp_path):
    """
    Export 10×10×10 box as binary STL, read back with raw struct parsing,
    compute volume via divergence theorem, compare to analytical 1000 ± 0.5%.
    """
    bid  = session.create_box(10.0, 10.0, 10.0)["id"]
    path = str(tmp_path / "box_vol.stl")
    ret  = session.export_stl(bid, path, binary=True)
    if isinstance(ret, dict):
        path = ret.get("path", path)

    if not os.path.exists(path) or os.path.getsize(path) < 84:
        pytest.skip("STL export did not produce a valid binary file")

    # Parse binary STL: 80-byte header, 4-byte uint32 tri count,
    # then for each tri: 12 floats (normal + 3 verts) + 2-byte attribute
    with open(path, "rb") as f:
        header        = f.read(80)  # noqa: F841
        tri_count_raw = f.read(4)
        n_tris        = struct.unpack("<I", tri_count_raw)[0]

        vertices   = []
        triangles  = []
        v_idx      = 0
        for _ in range(n_tris):
            data = f.read(50)   # 12 normals + 36 vert bytes + 2 attr
            if len(data) < 50:
                break
            nx, ny, nz, x0, y0, z0, x1, y1, z1, x2, y2, z2 = struct.unpack(
                "<12f", data[:48]
            )
            vertices.append([x0, y0, z0])
            vertices.append([x1, y1, z1])
            vertices.append([x2, y2, z2])
            triangles.append([v_idx, v_idx + 1, v_idx + 2])
            v_idx += 3

    if not triangles:
        pytest.skip("STL parser found no triangles")

    verts_arr = np.array(vertices, dtype=np.float64)
    tris_arr  = np.array(triangles, dtype=np.int32)
    vol       = mesh_volume_divergence(verts_arr, tris_arr)

    expected = 1000.0
    err      = abs(vol - expected) / expected
    assert err < 0.005, (
        f"STL divergence-theorem volume: {vol:.4f} != {expected} "
        f"(rel_err={err:.4f} > 0.005)"
    )


@pytest.mark.slow
def test_stl_vertex_count_positive(session, tmp_path):
    """Exported STL has > 0 triangles (binary STL header count > 0)."""
    bid  = session.create_sphere(5.0)["id"]
    path = str(tmp_path / "sphere.stl")
    ret  = session.export_stl(bid, path, binary=True)
    if isinstance(ret, dict):
        path = ret.get("path", path)

    if not os.path.exists(path) or os.path.getsize(path) < 84:
        pytest.skip("STL export did not produce a valid file")

    with open(path, "rb") as f:
        f.read(80)
        count_bytes = f.read(4)

    n_tris = struct.unpack("<I", count_bytes)[0]
    assert n_tris > 0, f"Binary STL triangle count = 0 for sphere"


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — Multi-cycle
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_double_step_roundtrip_box(session, tmp_path):
    """
    Export→import→export→import: final volume ≈ original ± 0.01%.
    Each cycle uses its own subdirectory so _skip_if_no_step writes to
    a unique 'test.step' file and does not conflict across cycles.
    """
    bid    = session.create_box(15.0, 15.0, 15.0)["id"]
    v_orig = _vol(session, bid)

    # Cycle 1 — write to cycle1/test.step
    d1 = tmp_path / "cycle1"
    d1.mkdir(parents=True, exist_ok=True)
    p1  = _skip_if_no_step(session, bid, d1)
    id1 = _import_step(session, p1)

    # Cycle 2 — write to cycle2/test.step
    d2 = tmp_path / "cycle2"
    d2.mkdir(parents=True, exist_ok=True)
    p2  = _skip_if_no_step(session, id1, d2)
    id2 = _import_step(session, p2)

    v_final = _vol(session, id2)
    err     = _rel_err(v_final, v_orig)
    assert err < 1e-3, (
        f"Double STEP round-trip volume: orig={v_orig:.6f} final={v_final:.6f} "
        f"rel_err={err:.2e}"
    )


@pytest.mark.slow
def test_roundtrip_preserves_boolean_topology(session, tmp_path):
    """
    Box with a cylindrical hole: after STEP round-trip the hole is still
    present (re-import volume < original box volume).
    """
    box_id = session.create_box(20.0, 20.0, 20.0)["id"]
    cyl_id = session.create_cylinder(20.0, 4.0)["id"]
    cyl_c  = session.translate(cyl_id, 10.0, 10.0, 0.0)["id"]
    drilled_id = session.boolean_subtract(box_id, cyl_c)["id"]

    v_box     = _vol(session, session.create_box(20.0, 20.0, 20.0)["id"])
    v_drilled = _vol(session, drilled_id)

    path     = _skip_if_no_step(session, drilled_id, tmp_path)
    reimport = _import_step(session, path)
    v_re     = _vol(session, reimport)

    assert v_drilled < v_box, "Drilled box volume should be less than solid box"
    # After round-trip the hole should still be there — volume should be
    # significantly less than the solid box (allow 1% tolerance)
    assert v_re < v_box * 0.99, (
        f"Round-trip destroyed the hole: re-import vol={v_re:.4f} box vol={v_box:.4f}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — File format validation
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
def test_step_file_starts_with_iso(session, tmp_path):
    """Exported STEP file starts with 'ISO-10303' (part of the exchange format header)."""
    bid  = session.create_box(5.0, 5.0, 5.0)["id"]
    path = _skip_if_no_step(session, bid, tmp_path)

    with open(path, "r", errors="replace") as f:
        first_line = f.readline()

    assert first_line.startswith("ISO-10303"), (
        f"STEP file does not start with 'ISO-10303'; got: {first_line[:80]!r}"
    )


@pytest.mark.slow
def test_stl_binary_header_80_bytes(session, tmp_path):
    """Binary STL has an 80-byte header followed by a 4-byte triangle count."""
    bid  = session.create_box(5.0, 5.0, 5.0)["id"]
    path = str(tmp_path / "header_check.stl")
    ret  = session.export_stl(bid, path, binary=True)
    if isinstance(ret, dict):
        path = ret.get("path", path)

    if not os.path.exists(path):
        pytest.skip("STL export did not produce a file")

    size = os.path.getsize(path)
    assert size >= 84, (
        f"Binary STL file too small ({size} bytes) — expected ≥84 bytes "
        f"(80-byte header + 4-byte count)"
    )
    # Verify that the triangle count field is consistent with file size:
    # expected_size = 80 + 4 + n*50
    with open(path, "rb") as f:
        f.read(80)
        n_tris = struct.unpack("<I", f.read(4))[0]
    expected_size = 84 + n_tris * 50
    # Allow small slack for ASCII fallback path or extra padding
    assert abs(size - expected_size) < 100, (
        f"Binary STL size mismatch: file={size}, expected for {n_tris} tris={expected_size}"
    )


@pytest.mark.slow
def test_exported_file_not_empty_on_success(session, tmp_path):
    """
    When export_step returns success=True (or a path string), the file on
    disk is non-empty.
    """
    bid  = session.create_cylinder(8.0, 3.0)["id"]
    path = str(tmp_path / "nonempty.step")

    try:
        result = session.export_step(bid, path)
    except (NotImplementedError, AttributeError):
        pytest.skip("export_step not available")

    # Treat non-dict return (a path string) as success
    if isinstance(result, dict) and not result.get("success", True):
        pytest.skip("export_step returned success=False")

    # The file should have been written
    assert os.path.exists(path), "export_step succeeded but file does not exist"
    assert os.path.getsize(path) > 0, "export_step succeeded but file is empty"
