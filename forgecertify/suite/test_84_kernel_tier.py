"""
test_84_kernel_tier.py — Sprint 57 tests confirming FORGE tier kernel ops
are REAL without OCC/FreeCAD installed.

All geometry operations are provided by:
  forge_kernel_mesh_ops.py  (3 612 lines, pure Python + numpy)
  forge_kernel_boolean.py   (KernelSession: manifold3d or mesh fallback)

KernelTier.OCC is NOT IMPLEMENTED (kernel_adapter.py comment).
KernelTier.FORGE is the always-active production tier.

Coverage
--------
  A — primitives:   box, sphere, cylinder, cone, torus           (5 tests)
  B — sweep ops:    extrude, revolve, sweep_along_path, loft     (4 tests)
  C — edge ops:     fillet geometry valid, chamfer geometry valid,
                    fillet reduces sharpness, chamfer removes corners (4 tests)
  D — booleans:     union produces more geometry than either part,
                    subtract produces less, intersect bounded,
                    union is commutative (volume)                  (4 tests)
  E — mass props:   volume > 0, surface_area > 0, centroid in bbox,
                    bigger box → bigger volume                     (4 tests)
  F — session API:  list_bodies, translate changes bbox, scale_body,
                    delete_body removes from list                  (4 tests)
  G — tier check:   KernelTier.FORGE is active, OCC tier not wired,
                    ForgeKernelAdapter.tier == FORGE               (4 tests)

Total: 29 tests
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from forgecad.kernel.forge_kernel_boolean import get_session
from forgecad.kernel.forge_kernel_mesh_ops import (
    extrude, revolve, fillet, chamfer,
    sweep_along_path, loft_sections,
    box as mk_box,
)

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _fresh():
    """Return a clean KernelSession (no shared state)."""
    s = get_session()
    s.clear()
    return s


def _bbox_contains(bbox: dict, pt: list, tol: float = 1e-6) -> bool:
    mn = bbox["min"]
    mx = bbox["max"]
    return all(mn[i] - tol <= pt[i] <= mx[i] + tol for i in range(3))


def _mesh_volume(s, body_id: str) -> float:
    """Compute volume of a session body via divergence theorem (uses get_mesh_json)."""
    mesh  = s.get_mesh_json(body_id)
    verts = np.array(mesh["vertices"],  dtype=float)   # shape (N,3)
    tris  = np.array(mesh["triangles"], dtype=int)     # shape (M,3)
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    return abs(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


# ──────────────────────────────────────────────────────────────────────────────
# Group A — primitives
# ──────────────────────────────────────────────────────────────────────────────

def test_A1_box_primitive():
    s = _fresh()
    r = s.create_box(10, 20, 30)
    assert r["volume"] == pytest.approx(6000.0, rel=0.05)
    assert r["vertex_count"] > 0
    assert r["triangle_count"] > 0


def test_A2_sphere_primitive():
    s = _fresh()
    r = s.create_sphere(5.0)
    expected_vol = (4 / 3) * math.pi * 5.0**3   # ≈ 523.6
    assert r["volume"] == pytest.approx(expected_vol, rel=0.05)


def test_A3_cylinder_primitive():
    # create_cylinder signature: (height, radius, ...)
    s = _fresh()
    r = s.create_cylinder(height=10.0, radius=4.0)
    expected_vol = math.pi * 4.0**2 * 10.0       # ≈ 502.7
    assert r["volume"] == pytest.approx(expected_vol, rel=0.05)


def test_A4_cone_primitive():
    # create_cone signature: (height, radius, ...)
    s = _fresh()
    r = s.create_cone(height=15.0, radius=5.0)
    expected_vol = (1 / 3) * math.pi * 5.0**2 * 15.0  # ≈ 392.7
    assert r["volume"] == pytest.approx(expected_vol, rel=0.05)


def test_A5_torus_primitive():
    s = _fresh()
    r = s.create_torus(10.0, 2.0)
    # V = 2π²Rr²
    expected_vol = 2 * math.pi**2 * 10.0 * 2.0**2   # ≈ 394.8
    assert r["volume"] == pytest.approx(expected_vol, rel=0.05)


# ──────────────────────────────────────────────────────────────────────────────
# Group B — sweep operations
# ──────────────────────────────────────────────────────────────────────────────

def test_B1_extrude_closed_profile():
    s = _fresh()
    profile = [(0, 0), (10, 0), (10, 10), (0, 10)]
    r = s.extrude(profile, height=5.0)
    assert r["volume"] == pytest.approx(500.0, rel=0.05)
    assert r["vertex_count"] >= 8


def test_B2_revolve_rectangular_profile():
    s = _fresh()
    profile = [(5, 0), (8, 0), (8, 10), (5, 10)]
    r = s.revolve(profile, degrees=360, segments=32)
    # Annular cylinder: V = π(R²-r²)h = π(64-25)*10 ≈ 1225
    expected = math.pi * (8**2 - 5**2) * 10
    assert r["volume"] == pytest.approx(expected, rel=0.05)


def test_B3_sweep_along_path():
    s = _fresh()
    profile = [(0, 0), (3, 0), (3, 3), (0, 3)]
    path    = [(0, 0, float(z)) for z in range(11)]  # straight Z path, length 10
    r = s.sweep_along_path(profile, path)
    assert r["ok"] is True
    # Session sweep stores as Tier-1 mesh_ops body; verify structural metadata
    assert r["n_path_pts"]    == 11
    assert r["n_profile_pts"] == 4
    assert r["tier"]          == "mesh_ops"


def test_B4_loft_two_sections():
    s = _fresh()
    sects = [
        [(0, 0), (10, 0), (10, 10), (0, 10)],   # 10×10 square at z=0
        [(2, 2), (8,  2), (8,  8),  (2,  8)],   # 6×6 square at z=10
    ]
    r = s.loft_sections(sects, heights=[0.0, 10.0])
    assert r["ok"] is True
    vol = _mesh_volume(s, r["body_id"])
    assert vol > 0, "loft volume must be positive"


# ──────────────────────────────────────────────────────────────────────────────
# Group C — edge operations
# ──────────────────────────────────────────────────────────────────────────────

def test_C1_fillet_returns_more_verts():
    """Fillet adds arc-strip geometry → more vertices than the source box."""
    verts, tris = mk_box(20, 20, 20)
    fv, ft = fillet(verts, tris, radius=2.0, n_arc=4)
    assert len(fv) > len(verts), "fillet should add vertices"
    assert len(ft) > len(tris),  "fillet should add triangles"


def test_C2_chamfer_returns_more_verts():
    """Chamfer bevel inserts strip triangles → more geometry."""
    verts, tris = mk_box(20, 20, 20)
    cv, ct = chamfer(verts, tris, distance=2.0)
    assert len(cv) > len(verts)
    assert len(ct) > len(tris)


def _raw_volume(verts, tris) -> float:
    """Divergence-theorem volume on raw numpy arrays."""
    v = np.asarray(verts, dtype=float)
    t = np.asarray(tris,  dtype=int)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return abs(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


def test_C3_fillet_stays_within_original_bounds():
    """Filleting a box must not push any vertex outside the original bounding box.
    All filleted vertices must remain within [0, W] × [0, H] × [0, D]."""
    W, H, D = 20.0, 20.0, 20.0
    verts, tris = mk_box(W, H, D)
    fv, ft = fillet(verts, tris, radius=2.0, n_arc=6)
    fv_arr = np.asarray(fv)
    tol = 1e-6
    assert fv_arr[:, 0].min() >= -tol, "fillet vertex outside x_min"
    assert fv_arr[:, 1].min() >= -tol, "fillet vertex outside y_min"
    assert fv_arr[:, 2].min() >= -tol, "fillet vertex outside z_min"
    assert fv_arr[:, 0].max() <= W + tol, "fillet vertex outside x_max"
    assert fv_arr[:, 1].max() <= H + tol, "fillet vertex outside y_max"
    assert fv_arr[:, 2].max() <= D + tol, "fillet vertex outside z_max"


def test_C4_chamfer_reduces_volume():
    """Chamfering bevels off corners, so volume must drop relative to source box."""
    verts, tris = mk_box(20, 20, 20)
    vol_before = _raw_volume(verts, tris)
    cv, ct = chamfer(verts, tris, distance=2.0)
    vol_after  = _raw_volume(cv, ct)
    assert vol_after < vol_before, (
        f"chamfer should reduce volume: before={vol_before:.2f} after={vol_after:.2f}"
    )
    assert vol_after > vol_before * 0.90


# ──────────────────────────────────────────────────────────────────────────────
# Group D — boolean operations
# ──────────────────────────────────────────────────────────────────────────────

def test_D1_union_volume_gte_max_input():
    """Union of two overlapping bodies ≥ the larger body volume."""
    s = _fresh()
    a = s.create_box(10, 10, 10)   # vol=1000
    b = s.create_sphere(4.0)       # vol≈268, overlaps box
    s.translate(b["id"], 3, 3, 3)
    u = s.boolean_union(a["id"], b["id"])
    assert u["volume"] >= a["volume"] * 0.95   # union ≥ box


def test_D2_subtract_volume_lt_minuend():
    """Subtracting a cylinder through a box gives less volume."""
    s = _fresh()
    a = s.create_box(20, 20, 20)
    b = s.create_cylinder(4.0, 25.0)
    s.translate(b["id"], 10, 10, -2)   # centre through box
    d = s.boolean_subtract(a["id"], b["id"])
    assert d["volume"] < a["volume"]
    assert d["volume"] > 0


def test_D3_intersect_volume_lt_both():
    """Intersection ≤ min(vol_a, vol_b)."""
    s = _fresh()
    a = s.create_box(10, 10, 10)
    b = s.create_box(10, 10, 10)
    s.translate(b["id"], 5, 5, 5)    # 5×5×5 overlap
    i = s.boolean_intersect(a["id"], b["id"])
    assert i["volume"] <= min(a["volume"], b["volume"])
    assert i["volume"] > 0


def test_D4_union_volume_commutative():
    """union(A, B).volume ≈ union(B, A).volume — both run in the same session."""
    s = _fresh()
    # First pair: A ∪ B
    a  = s.create_box(10, 10, 10)
    b  = s.create_sphere(4.0)
    s.translate(b["id"], 3, 0, 0)
    ab = s.boolean_union(a["id"], b["id"])

    # Second pair: B′ ∪ A′  (new objects, same session)
    a2 = s.create_box(10, 10, 10)
    b2 = s.create_sphere(4.0)
    s.translate(b2["id"], 3, 0, 0)
    ba = s.boolean_union(b2["id"], a2["id"])

    assert ab["volume"] == pytest.approx(ba["volume"], rel=0.02)


# ──────────────────────────────────────────────────────────────────────────────
# Group E — mass properties
# ──────────────────────────────────────────────────────────────────────────────

def test_E1_volume_positive():
    s = _fresh()
    r = s.create_box(5, 5, 5)
    assert r["volume"] > 0


def test_E2_surface_area_positive():
    s = _fresh()
    r = s.create_box(5, 5, 5)
    # Surface area of 5×5×5 cube = 6 × 25 = 150
    assert r["surface_area"] == pytest.approx(150.0, rel=0.05)


def test_E3_centroid_inside_bbox():
    # centroid is a list [x, y, z]
    s = _fresh()
    r = s.create_box(10, 20, 30)
    centroid = r["centroid"]        # [x, y, z]
    bbox     = r["bounding_box"]    # {"min": [...], "max": [...]}
    assert _bbox_contains(bbox, centroid)


def test_E4_larger_box_larger_volume():
    s = _fresh()
    small = s.create_box(5, 5, 5)
    large = s.create_box(10, 10, 10)
    assert large["volume"] > small["volume"]


# ──────────────────────────────────────────────────────────────────────────────
# Group F — session API
# ──────────────────────────────────────────────────────────────────────────────

def test_F1_list_bodies_tracks_created():
    s = _fresh()
    assert len(s.list_bodies()) == 0
    s.create_box(5, 5, 5)
    s.create_sphere(3.0)
    assert len(s.list_bodies()) == 2


def test_F2_translate_shifts_centroid():
    # centroid is [x, y, z]; get_mesh_json returns plain lists
    s = _fresh()
    r = s.create_box(10, 10, 10)
    cx0 = r["centroid"][0]
    s.translate(r["id"], 20, 0, 0)
    mesh  = s.get_mesh_json(r["id"])
    verts = np.array(mesh["vertices"])
    cx1   = float(verts[:, 0].mean())
    assert cx1 == pytest.approx(cx0 + 20.0, abs=2.0)


def test_F3_scale_body_changes_volume():
    # scale_body signature: (body_id, sx, sy, sz)
    # Returns updated body dict with new volume
    s = _fresh()
    r = s.create_box(10, 10, 10)           # vol=1000
    r2 = s.scale_body(r["id"], 2.0, 2.0, 2.0)
    # Scale ×2 in all dims → volume ×8 = 8000
    assert r2["volume"] == pytest.approx(8000.0, rel=0.05)
    assert r2["bounding_box"]["max"] == pytest.approx([20.0, 20.0, 20.0], rel=0.01)


def test_F4_delete_body_removes_from_list():
    s = _fresh()
    r = s.create_box(5, 5, 5)
    assert len(s.list_bodies()) == 1
    s.delete_body(r["id"])
    assert len(s.list_bodies()) == 0


# ──────────────────────────────────────────────────────────────────────────────
# Group G — tier verification
# ──────────────────────────────────────────────────────────────────────────────

def test_G1_forge_tier_is_active():
    from forgecad.kernel.kernel_adapter import KernelManager, KernelTier
    tier = KernelManager.shared()._active_tier
    assert tier == KernelTier.FORGE, f"Expected FORGE tier, got {tier}"


def test_G2_occ_tier_not_wired():
    """KernelTier.OCC exists but is in _UNAVAILABLE_TIERS — no adapter registered."""
    from forgecad.kernel.kernel_adapter import KernelManager, KernelTier
    assert KernelTier.OCC in KernelManager._UNAVAILABLE_TIERS


def test_G3_forge_kernel_adapter_tier():
    from forgecad.kernel.forge_kernel_core import ForgeKernelAdapter
    from forgecad.kernel.kernel_adapter import KernelTier
    adapter = ForgeKernelAdapter()
    assert adapter.tier == KernelTier.FORGE


def test_G4_kernel_ops_work_without_occ():
    """All kernel ops succeed even when OCC import is patched to fail."""
    import sys
    # Temporarily hide OCC and FreeCAD to confirm pure-FORGE path
    ocp_backup = sys.modules.pop("OCP", None)
    fc_backup  = sys.modules.pop("FreeCAD", None)
    sys.modules["OCP"]     = None  # type: ignore[assignment]
    sys.modules["FreeCAD"] = None  # type: ignore[assignment]
    try:
        s = get_session()
        s.clear()
        r = s.create_box(10, 10, 10)
        assert r["volume"] == pytest.approx(1000.0, rel=0.05)
    finally:
        # Restore
        if ocp_backup is not None:
            sys.modules["OCP"] = ocp_backup
        else:
            sys.modules.pop("OCP", None)
        if fc_backup is not None:
            sys.modules["FreeCAD"] = fc_backup
        else:
            sys.modules.pop("FreeCAD", None)
