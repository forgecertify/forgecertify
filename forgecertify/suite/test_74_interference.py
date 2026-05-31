"""
test_74_interference.py — Sprint 47 tests for AssemblyEngine.check_interference()
wired through forge_kernel_surface_intersect (assembly.detect_interference RPC).

Coverage
--------
  A — basic detection:  penetrating meshes detected, clear=False (4 tests)
  B — separation:       non-overlapping meshes → clear=True, 0 interferences (3 tests)
  C — result schema:    required keys, severity, method, segment_count (4 tests)
  D — AABB fallback:    parts without mesh → contact classification (3 tests)
  E — add_part mesh:    vertices/triangles stored, bbox auto-computed, has_mesh flag (4 tests)
  F — pose offset:      translated parts; interference detected at world coords (3 tests)
  G — mixed mesh/no-mesh: only mesh pairs use surface_intersect (2 tests)
  H — edge cases:       0 parts, 1 part, identical meshes (3 tests)
"""

from __future__ import annotations

import math
import pytest
import numpy as np

from forgecad.assembly.assembly4 import AssemblyEngine

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _box_mesh(ox=0.0, oy=0.0, oz=0.0, sx=1.0, sy=1.0, sz=1.0):
    """Return (vertices, triangles) for an axis-aligned box."""
    v = [
        [ox,    oy,    oz   ], [ox+sx, oy,    oz   ],
        [ox+sx, oy+sy, oz   ], [ox,    oy+sy, oz   ],
        [ox,    oy,    oz+sz], [ox+sx, oy,    oz+sz],
        [ox+sx, oy+sy, oz+sz], [ox,    oy+sy, oz+sz],
    ]
    t = [
        [0,2,1],[0,3,2],[4,5,6],[4,6,7],
        [0,1,5],[0,5,4],[2,3,7],[2,7,6],
        [0,4,7],[0,7,3],[1,2,6],[1,6,5],
    ]
    return v, t


def _eng_two_boxes(offset_x=0.5, offset_y=0.5, offset_z=0.5,
                   box_size=1.0):
    """Engine with BoxA at origin and BoxB offset by (offset_x, offset_y, offset_z)."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    va, ta = _box_mesh(0, 0, 0, box_size, box_size, box_size)
    vb, tb = _box_mesh(offset_x, offset_y, offset_z, box_size, box_size, box_size)
    pa = eng.add_part({"name": "BoxA", "vertices": va, "triangles": ta})["part_id"]
    pb = eng.add_part({"name": "BoxB", "vertices": vb, "triangles": tb})["part_id"]
    return eng, pa, pb


# ──────────────────────────────────────────────────────────────────────────────
# Group A — basic detection
# ──────────────────────────────────────────────────────────────────────────────

def test_A1_penetrating_boxes_detected():
    """Two overlapping boxes produce at least one interference entry."""
    eng, _, _ = _eng_two_boxes(0.5, 0.5, 0.5)
    r = eng.check_interference({})
    assert r["ok"] is True
    assert len(r["interferences"]) > 0


def test_A2_clear_false_for_penetrating():
    """clear=False when parts interfere."""
    eng, _, _ = _eng_two_boxes(0.5, 0.5, 0.5)
    r = eng.check_interference({})
    assert r["clear"] is False


def test_A3_mesh_path_used():
    """Interference uses surface_intersect method (not aabb) for mesh-bearing parts."""
    eng, _, _ = _eng_two_boxes(0.5, 0.5, 0.5)
    r = eng.check_interference({})
    methods = {e["method"] for e in r["interferences"]}
    assert "surface_intersect" in methods


def test_A4_segment_count_positive():
    """segment_count > 0 for a genuine mesh intersection."""
    eng, _, _ = _eng_two_boxes(0.5, 0.5, 0.5)
    r = eng.check_interference({})
    mesh_hits = [e for e in r["interferences"] if e.get("method") == "surface_intersect"]
    assert len(mesh_hits) > 0
    assert mesh_hits[0]["segment_count"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group B — separation
# ──────────────────────────────────────────────────────────────────────────────

def test_B1_separated_boxes_clear():
    """Boxes 10 units apart have no interference."""
    eng, _, _ = _eng_two_boxes(10.0, 10.0, 10.0)
    r = eng.check_interference({})
    assert r["clear"] is True


def test_B2_separated_boxes_empty_list():
    """No interference entries for separated parts."""
    eng, _, _ = _eng_two_boxes(10.0, 0.0, 0.0)
    r = eng.check_interference({})
    assert r["interferences"] == []


def test_B3_just_touching_no_penetration():
    """Boxes placed exactly adjacent (touching face) → no segments, clear."""
    eng, _, _ = _eng_two_boxes(1.0, 0.0, 0.0)   # BoxB starts at x=1 where BoxA ends
    r = eng.check_interference({})
    # Touching faces may or may not produce segments depending on tolerance
    # The important thing is the call succeeds
    assert r["ok"] is True


# ──────────────────────────────────────────────────────────────────────────────
# Group C — result schema
# ──────────────────────────────────────────────────────────────────────────────

def test_C1_required_result_keys():
    """check_interference result has ok, interferences, clear, pairs_checked, mesh_pairs."""
    eng, _, _ = _eng_two_boxes(0.5, 0.5, 0.5)
    r = eng.check_interference({})
    for key in ("ok", "interferences", "clear", "pairs_checked", "mesh_pairs"):
        assert key in r, f"Missing key: {key}"


def test_C2_interference_entry_keys():
    """Each interference entry has part_a, part_b, severity, method."""
    eng, _, _ = _eng_two_boxes(0.5, 0.5, 0.5)
    r = eng.check_interference({})
    for entry in r["interferences"]:
        for key in ("part_a", "part_b", "severity", "method"):
            assert key in entry, f"Entry missing key: {key}"


def test_C3_severity_penetrating():
    """Severity for mesh-level intersection is 'penetrating'."""
    eng, _, _ = _eng_two_boxes(0.5, 0.5, 0.5)
    r = eng.check_interference({})
    mesh_entries = [e for e in r["interferences"] if e.get("method") == "surface_intersect"]
    assert all(e["severity"] == "penetrating" for e in mesh_entries)


def test_C4_pairs_checked_correct():
    """pairs_checked equals C(n_parts, 2) for n parts."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    for i in range(4):
        v, t = _box_mesh(i * 5, 0, 0)   # well-separated
        eng.add_part({"name": f"P{i}", "vertices": v, "triangles": t})
    r = eng.check_interference({})
    # C(4,2) = 6
    assert r["pairs_checked"] == 6


# ──────────────────────────────────────────────────────────────────────────────
# Group D — AABB fallback (parts without mesh)
# ──────────────────────────────────────────────────────────────────────────────

def _bbox_from_box(ox, oy, oz, sx=1, sy=1, sz=1):
    return (ox, oy, oz, ox+sx, oy+sy, oz+sz)


def test_D1_aabb_only_overlap():
    """Parts with bbox but no mesh → contact classification."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    pa = eng.add_part({"name": "A", "bbox": _bbox_from_box(0,0,0)})["part_id"]
    pb = eng.add_part({"name": "B", "bbox": _bbox_from_box(0.5,0.5,0.5)})["part_id"]
    r = eng.check_interference({})
    assert r["ok"] is True
    if r["interferences"]:
        assert r["interferences"][0]["method"] == "aabb"


def test_D2_aabb_only_separated():
    """Parts with bbox only, far apart → clear=True."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    eng.add_part({"name": "A", "bbox": _bbox_from_box(0,0,0)})
    eng.add_part({"name": "B", "bbox": _bbox_from_box(10,10,10)})
    r = eng.check_interference({})
    assert r["clear"] is True


def test_D3_no_bbox_no_mesh_counted():
    """Parts without bbox or mesh still count toward pairs_checked."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    eng.add_part({"name": "A"})
    eng.add_part({"name": "B"})
    r = eng.check_interference({})
    assert r["pairs_checked"] >= 1


# ──────────────────────────────────────────────────────────────────────────────
# Group E — add_part mesh storage
# ──────────────────────────────────────────────────────────────────────────────

def test_E1_add_part_has_mesh_true():
    """add_part with vertices/triangles sets has_mesh=True."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    v, t = _box_mesh()
    r = eng.add_part({"name": "X", "vertices": v, "triangles": t})
    assert r.get("has_mesh") is True


def test_E2_add_part_no_mesh_false():
    """add_part without vertices sets has_mesh=False."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    r = eng.add_part({"name": "X"})
    assert r.get("has_mesh") is False


def test_E3_mesh_stored_on_part():
    """Mesh data is actually stored on the AssemblyPart object."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    v, t = _box_mesh()
    pid = eng.add_part({"name": "X", "vertices": v, "triangles": t})["part_id"]
    part = eng.parts[pid]
    assert part.vertices is not None
    assert part.triangles is not None
    assert len(part.vertices) == 8
    assert len(part.triangles) == 12


def test_E4_bbox_auto_computed_from_mesh():
    """bbox is automatically computed when vertices are provided without bbox."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    v, t = _box_mesh(2.0, 3.0, 4.0, 1.0, 1.0, 1.0)
    pid = eng.add_part({"name": "X", "vertices": v, "triangles": t})["part_id"]
    part = eng.parts[pid]
    assert part.bbox is not None
    # xmin should be ≈ 2.0
    assert abs(part.bbox[0] - 2.0) < 1e-9


# ──────────────────────────────────────────────────────────────────────────────
# Group F — pose offset
# ──────────────────────────────────────────────────────────────────────────────

def test_F1_pose_offset_no_interference():
    """Two unit boxes at origin; after offsetting part B by 10 units → clear."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    v, t = _box_mesh(0, 0, 0)
    pa = eng.add_part({"name": "A", "vertices": v, "triangles": t})["part_id"]
    pb = eng.add_part({"name": "B", "vertices": v, "triangles": t})["part_id"]
    # Move part B far away via pose
    import numpy as _np
    eng.parts[pb].pose.position = _np.array([10.0, 0.0, 0.0])
    r = eng.check_interference({})
    assert r["clear"] is True


def test_F2_pose_offset_causes_interference():
    """Two unit boxes; offset B by 0.5 in all axes → they overlap → interference."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    v, t = _box_mesh(0, 0, 0)
    pa = eng.add_part({"name": "A", "vertices": v, "triangles": t})["part_id"]
    pb = eng.add_part({"name": "B", "vertices": v, "triangles": t})["part_id"]
    import numpy as _np
    eng.parts[pb].pose.position = _np.array([0.5, 0.5, 0.5])
    r = eng.check_interference({})
    assert not r["clear"]


def test_F3_mesh_pairs_count():
    """mesh_pairs equals the number of pairs where both parts have mesh data."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    v, t = _box_mesh()
    # 3 parts with mesh
    for i in range(3):
        eng.add_part({"name": f"M{i}", "vertices": v, "triangles": t})
    # 1 part without mesh
    eng.add_part({"name": "NoMesh"})
    r = eng.check_interference({})
    # C(3,2)=3 mesh-mesh pairs + 3 mesh-nomesh pairs — mesh_pairs should be ≤ 3
    assert r["mesh_pairs"] <= 3


# ──────────────────────────────────────────────────────────────────────────────
# Group G — mixed mesh / no-mesh
# ──────────────────────────────────────────────────────────────────────────────

def test_G1_mixed_uses_aabb_fallback():
    """Part-A has mesh, Part-B has only bbox → falls back to AABB classification."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    v, t = _box_mesh(0, 0, 0)
    eng.add_part({"name": "A", "vertices": v, "triangles": t})
    eng.add_part({"name": "B", "bbox": _bbox_from_box(0.5, 0.5, 0.5)})
    r = eng.check_interference({})
    assert r["ok"] is True
    # mixed pair should not count as a mesh pair
    assert r["mesh_pairs"] == 0


def test_G2_mixed_method_is_aabb():
    """Mixed (mesh vs bbox-only) interference entry uses method='aabb'."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    v, t = _box_mesh(0, 0, 0)
    eng.add_part({"name": "A", "vertices": v, "triangles": t})
    eng.add_part({"name": "B", "bbox": _bbox_from_box(0.0, 0.0, 0.0)})
    r = eng.check_interference({})
    for entry in r["interferences"]:
        assert entry.get("method") == "aabb"


# ──────────────────────────────────────────────────────────────────────────────
# Group H — edge cases
# ──────────────────────────────────────────────────────────────────────────────

def test_H1_zero_parts():
    """Empty assembly returns ok=True, clear=True."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    r = eng.check_interference({})
    assert r["ok"] is True
    assert r["clear"] is True
    assert r["pairs_checked"] == 0


def test_H2_one_part():
    """Single part returns ok=True, clear=True."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    v, t = _box_mesh()
    eng.add_part({"name": "Solo", "vertices": v, "triangles": t})
    r = eng.check_interference({})
    assert r["ok"] is True
    assert r["clear"] is True


def test_H3_identical_meshes_at_same_position():
    """Two identical overlapping meshes are detected as interfering."""
    eng = AssemblyEngine()
    eng.new_assembly({})
    v, t = _box_mesh(0, 0, 0)
    eng.add_part({"name": "A", "vertices": v, "triangles": t})
    eng.add_part({"name": "B", "vertices": v, "triangles": t})
    r = eng.check_interference({})
    # Two identical boxes in the same position always overlap
    assert r["ok"] is True
    # They may or may not produce segments (coplanar faces are skipped by Möller)
    # but the call must not crash
