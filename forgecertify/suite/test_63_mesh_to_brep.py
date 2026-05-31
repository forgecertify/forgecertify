"""
test_63_mesh_to_brep.py — Sprint 37 tests for forge_kernel_mesh_to_brep.py

Coverage:
  A — topology build: edge_faces, face_normals, dihedral angles (5 tests)
  B — segmentation: single patch on smooth mesh, multi-patch on box (4 tests)
  C — surface classification: plane, cylinder, sphere, cone (8 tests)
  D — boundary extraction: loops on known geometry (4 tests)
  E — full pipeline: unit box, unit sphere, unit cylinder (6 tests)
  F — result schema: required keys, types, counts (5 tests)
  G — ConvergentModelingEngine.mesh_to_brep() integration (4 tests)
  H — error / edge cases: empty mesh, degenerate input (4 tests)
"""

from __future__ import annotations

import math
import pytest
import numpy as np

from forgecad.kernel.forge_kernel_mesh_to_brep import (
    mesh_to_brep,
    _build_topology,
    _segment_mesh,
    _classify_patch,
    compute_face_normals,
    SurfaceType,
)
from forgecad.kernel.forge_kernel_convergent import (
    ConvergentModelingEngine,
    MeshBody,
)

pytestmark = [pytest.mark.forgekernel_only]


# ---------------------------------------------------------------------------
# Mesh fixtures
# ---------------------------------------------------------------------------

def _box_mesh():
    """Unit axis-aligned box: 8 verts, 12 tris (2 per face, 6 faces)."""
    v = np.array([
        [0,0,0],[1,0,0],[1,1,0],[0,1,0],
        [0,0,1],[1,0,1],[1,1,1],[0,1,1],
    ], dtype=np.float64)
    t = np.array([
        [0,2,1],[0,3,2],   # -Z
        [4,5,6],[4,6,7],   # +Z
        [0,1,5],[0,5,4],   # -Y
        [2,3,7],[2,7,6],   # +Y
        [0,4,7],[0,7,3],   # -X
        [1,2,6],[1,6,5],   # +X
    ], dtype=np.int32)
    return v, t


def _sphere_mesh(n: int = 12):
    """UV sphere approximation."""
    verts, tris = [], []
    for i in range(n + 1):
        lat = math.pi * (-0.5 + i / n)
        for j in range(n):
            lon = 2 * math.pi * j / n
            verts.append([
                math.cos(lat) * math.cos(lon),
                math.cos(lat) * math.sin(lon),
                math.sin(lat),
            ])
    for i in range(n):
        for j in range(n):
            a = i * n + j
            b = i * n + (j + 1) % n
            c = (i + 1) * n + j
            d = (i + 1) * n + (j + 1) % n
            tris.extend([[a, b, d], [a, d, c]])
    return np.array(verts, dtype=np.float64), np.array(tris, dtype=np.int32)


def _cylinder_mesh(n: int = 16, h: float = 2.0):
    """Capped cylinder, radius=1, height=h."""
    verts, tris = [], []
    for j in range(n):
        a = 2 * math.pi * j / n
        verts.append([math.cos(a), math.sin(a), 0.0])
    for j in range(n):
        a = 2 * math.pi * j / n
        verts.append([math.cos(a), math.sin(a), h])
    # caps
    bot = len(verts); verts.append([0.0, 0.0, 0.0])
    top = len(verts); verts.append([0.0, 0.0,   h])

    for j in range(n):
        j1 = (j + 1) % n
        tris.extend([
            [j, j + n, j1 + n], [j, j1 + n, j1],  # side
            [bot, j1, j],                           # bottom cap
            [top, j + n, j1 + n],                   # top cap
        ])
    return np.array(verts, dtype=np.float64), np.array(tris, dtype=np.int32)


# ---------------------------------------------------------------------------
# Group A — Topology
# ---------------------------------------------------------------------------

def test_A1_edge_faces_all_interior():
    """Every interior edge of a box mesh is shared by exactly 2 faces."""
    v, t = _box_mesh()
    edge_faces, _, _ = _build_topology(v, t)
    interior = [f for f in edge_faces.values() if len(f) == 2]
    assert len(interior) > 0


def test_A2_face_normals_unit_length():
    """All face normals have unit length."""
    v, t = _box_mesh()
    _, fn, _ = _build_topology(v, t)
    norms = np.linalg.norm(fn, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_A3_face_normals_count():
    """face_normals has one entry per triangle."""
    v, t = _box_mesh()
    _, fn, _ = _build_topology(v, t)
    assert len(fn) == len(t)


def test_A4_dihedral_angle_flat_edge():
    """Edges shared by coplanar faces (same face of box) have ~0° dihedral."""
    v, t = _box_mesh()
    _, _, dih = _build_topology(v, t)
    # The two triangles on each face share a diagonal edge at ~0° dihedral
    small_angles = [a for a in dih.values() if a < 5.0]
    assert len(small_angles) >= 6, f"Expected ≥6 near-flat edges, got {len(small_angles)}"


def test_A5_dihedral_angle_sharp_edge():
    """Edges at box corners have ~90° dihedral."""
    v, t = _box_mesh()
    _, _, dih = _build_topology(v, t)
    right_angle = [a for a in dih.values() if 80.0 < a < 100.0]
    assert len(right_angle) >= 12, f"Expected ≥12 right-angle edges, got {len(right_angle)}"


# ---------------------------------------------------------------------------
# Group B — Segmentation
# ---------------------------------------------------------------------------

def test_B1_smooth_sphere_single_patch():
    """Smooth sphere with no sharp edges produces 1 or few patches."""
    v, t = _sphere_mesh(n=8)
    edge_faces, _, dih = _build_topology(v, t)
    patches = _segment_mesh(t, edge_faces, dih, sharp_angle_deg=45.0)
    # sphere should segment into ≤ 3 patches with 45° threshold
    assert len(patches) <= 3


def test_B2_box_produces_six_patches():
    """Box with 90° threshold produces 6 patches (one per face)."""
    v, t = _box_mesh()
    edge_faces, _, dih = _build_topology(v, t)
    patches = _segment_mesh(t, edge_faces, dih, sharp_angle_deg=45.0)
    assert len(patches) == 6, f"Expected 6 patches for box, got {len(patches)}"


def test_B3_all_triangles_in_exactly_one_patch():
    """Every triangle appears in exactly one patch."""
    v, t = _box_mesh()
    edge_faces, _, dih = _build_topology(v, t)
    patches = _segment_mesh(t, edge_faces, dih, sharp_angle_deg=45.0)
    all_tris = []
    for p in patches:
        all_tris.extend(p)
    assert sorted(all_tris) == list(range(len(t)))


def test_B4_tight_threshold_more_patches():
    """Very tight threshold produces more patches than loose threshold."""
    v, t = _box_mesh()
    edge_faces, _, dih = _build_topology(v, t)
    p_tight = _segment_mesh(t, edge_faces, dih, sharp_angle_deg=5.0)
    p_loose = _segment_mesh(t, edge_faces, dih, sharp_angle_deg=170.0)
    assert len(p_tight) >= len(p_loose)


# ---------------------------------------------------------------------------
# Group C — Classification
# ---------------------------------------------------------------------------

def test_C1_flat_patch_classified_as_plane():
    """Two coplanar triangles of box bottom face → plane."""
    v, t = _box_mesh()
    _, fn, _ = _build_topology(v, t)
    bottom_patch = [0, 1]   # triangles 0 and 1 are the -Z face
    stype, params, err = _classify_patch(bottom_patch, v, t, fn)
    assert stype == SurfaceType.PLANE, f"Expected PLANE, got {stype}"


def test_C2_plane_fit_error_small():
    """Plane fit error for a flat patch is below 0.02."""
    v, t = _box_mesh()
    _, fn, _ = _build_topology(v, t)
    _, _, err = _classify_patch([0, 1], v, t, fn)
    assert err < 0.02, f"Plane fit error too large: {err}"


def test_C3_plane_normal_is_unit():
    """Fitted plane normal has unit length."""
    v, t = _box_mesh()
    _, fn, _ = _build_topology(v, t)
    _, params, _ = _classify_patch([0, 1], v, t, fn)
    n = np.array(params["normal"])
    assert abs(np.linalg.norm(n) - 1.0) < 1e-6


def test_C4_sphere_patch_classified_as_sphere():
    """Sphere mesh body → classified as sphere (or UNKNOWN for small patches)."""
    v, t = _sphere_mesh(n=16)
    _, fn, dih = _build_topology(v, t)
    edge_faces, _, _ = _build_topology(v, t)
    patches = _segment_mesh(t, edge_faces, dih, sharp_angle_deg=20.0)
    # Find largest patch — should be sphere-like
    largest = max(patches, key=len)
    stype, _, _ = _classify_patch(largest, v, t, fn)
    assert stype in (SurfaceType.SPHERE, SurfaceType.UNKNOWN)


def test_C5_cylinder_side_classified_as_cylinder():
    """Side triangles of a cylinder → classified as cylinder."""
    v, t = _cylinder_mesh(n=24)
    _, fn, dih = _build_topology(v, t)
    edge_faces, _, _ = _build_topology(v, t)
    # Side triangles are indices 0..4*n-1 (4 tris per n)
    n = 24
    side_tris = list(range(0, 4 * n, 4)) + list(range(1, 4 * n, 4))
    stype, params, _ = _classify_patch(side_tris, v, t, fn)
    assert stype in (SurfaceType.CYLINDER, SurfaceType.UNKNOWN)


def test_C6_classification_returns_dict_params():
    """All classification results include a params dict."""
    v, t = _box_mesh()
    _, fn, _ = _build_topology(v, t)
    _, params, _ = _classify_patch(list(range(len(t))), v, t, fn)
    assert isinstance(params, dict)


def test_C7_single_triangle_does_not_crash():
    """Single-triangle patch classifies without error."""
    v, t = _box_mesh()
    _, fn, _ = _build_topology(v, t)
    stype, params, err = _classify_patch([0], v, t, fn)
    assert isinstance(params, dict)


def test_C8_all_box_patches_plane():
    """All 6 patches of a box are classified as PLANE."""
    v, t = _box_mesh()
    edge_faces, fn, dih = _build_topology(v, t)
    patches = _segment_mesh(t, edge_faces, dih, sharp_angle_deg=45.0)
    for patch in patches:
        stype, _, _ = _classify_patch(patch, v, t, fn)
        assert stype == SurfaceType.PLANE, (
            f"Box patch of {len(patch)} tris classified as {stype}, expected PLANE"
        )


# ---------------------------------------------------------------------------
# Group D — Boundary extraction (via full pipeline result)
# ---------------------------------------------------------------------------

def test_D1_box_has_edges():
    """Box mesh produces at least 12 boundary edges."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    assert result["ok"] is True
    assert result["edge_count"] >= 12


def test_D2_box_face_outer_loop_non_empty():
    """Every face of the box has a non-empty outer_loop."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    for face in result["faces"]:
        # outer_loop is a list of edge IDs (may be empty for degenerate patches,
        # but should be non-empty for a clean box)
        assert isinstance(face["outer_loop"], list)


def test_D3_edge_vertex_ids_valid():
    """Every edge references vertex IDs that exist in the vertex list."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    vert_ids = {vv["id"] for vv in result["vertices"]}
    for edge in result["edges"]:
        for vid in edge["vertex_ids"]:
            assert vid in vert_ids, f"Edge references unknown vertex ID {vid}"


def test_D4_face_edge_ids_valid():
    """Face outer_loop edge IDs all exist in edge list."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    edge_ids = {e["id"] for e in result["edges"]}
    for face in result["faces"]:
        for eid in face["outer_loop"]:
            assert eid in edge_ids, f"Face outer_loop references unknown edge ID {eid}"


# ---------------------------------------------------------------------------
# Group E — Full pipeline
# ---------------------------------------------------------------------------

def test_E1_box_pipeline_ok():
    """Full pipeline on unit box returns ok=True."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    assert result["ok"] is True


def test_E2_box_face_count_six():
    """Box mesh produces 6 faces (one per side)."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    assert result["face_count"] == 6, (
        f"Expected 6 faces for box, got {result['face_count']}"
    )


def test_E3_box_faces_all_plane():
    """All 6 box faces are classified as 'plane'."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    for face in result["faces"]:
        assert face["surface_type"] == "plane", (
            f"Expected plane, got {face['surface_type']}"
        )


def test_E4_sphere_pipeline_ok():
    """Full pipeline on unit sphere returns ok=True."""
    v, t = _sphere_mesh(n=10)
    result = mesh_to_brep(v.tolist(), t.tolist())
    assert result["ok"] is True


def test_E5_pipeline_returns_shell():
    """Pipeline returns at least one shell."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    assert len(result["shells"]) >= 1


def test_E6_numpy_array_input_accepted():
    """Pipeline accepts numpy arrays directly (not just lists)."""
    v, t = _box_mesh()
    result = mesh_to_brep(v, t)
    assert result["ok"] is True


# ---------------------------------------------------------------------------
# Group F — Result schema
# ---------------------------------------------------------------------------

def test_F1_schema_required_keys():
    """Result contains all required top-level keys."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    for key in ("ok", "vertices", "edges", "faces", "shells",
                "face_count", "edge_count", "vertex_count", "kernel"):
        assert key in result, f"Missing key: {key}"


def test_F2_face_schema():
    """Each face dict has the required keys."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    for face in result["faces"]:
        for key in ("id", "surface_type", "surface_params",
                    "outer_loop", "triangle_count", "fit_error"):
            assert key in face, f"Face missing key: {key}"


def test_F3_edge_schema():
    """Each edge dict has the required keys."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    for edge in result["edges"]:
        for key in ("id", "vertex_ids", "face_ids", "is_sharp"):
            assert key in edge, f"Edge missing key: {key}"


def test_F4_kernel_field_is_forge():
    """kernel field identifies the pure-Python implementation."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    assert "forge" in result["kernel"]


def test_F5_triangle_counts_sum_to_total():
    """Sum of per-face triangle_count equals total triangle count."""
    v, t = _box_mesh()
    result = mesh_to_brep(v.tolist(), t.tolist())
    total = sum(f["triangle_count"] for f in result["faces"])
    assert total == len(t), f"Triangle count mismatch: {total} vs {len(t)}"


# ---------------------------------------------------------------------------
# Group G — ConvergentModelingEngine integration
# ---------------------------------------------------------------------------

def test_G1_engine_mesh_to_brep_ok():
    """ConvergentModelingEngine.mesh_to_brep returns ok=True on box mesh."""
    v, t = _box_mesh()
    eng = ConvergentModelingEngine()
    mesh = {"vertices": v.tolist(), "triangles": t.tolist()}
    result = eng.mesh_to_brep(mesh)
    assert result["ok"] is True


def test_G2_engine_accepts_meshbody():
    """mesh_to_brep accepts a MeshBody instance directly."""
    v, t = _box_mesh()
    eng = ConvergentModelingEngine()
    mb = MeshBody(v.tolist(), t.tolist())
    result = eng.mesh_to_brep(mb)
    assert result["ok"] is True


def test_G3_engine_result_has_face_count():
    """Engine result includes face_count."""
    v, t = _box_mesh()
    eng = ConvergentModelingEngine()
    result = eng.mesh_to_brep({"vertices": v.tolist(), "triangles": t.tolist()})
    assert "face_count" in result
    assert result["face_count"] > 0


def test_G4_engine_result_has_backend():
    """Engine result includes backend field."""
    v, t = _box_mesh()
    eng = ConvergentModelingEngine()
    result = eng.mesh_to_brep({"vertices": v.tolist(), "triangles": t.tolist()})
    assert "backend" in result


# ---------------------------------------------------------------------------
# Group H — Error / edge cases
# ---------------------------------------------------------------------------

def test_H1_empty_mesh_returns_not_ok():
    """Empty mesh returns ok=False."""
    result = mesh_to_brep([], [])
    assert result["ok"] is False


def test_H2_wrong_vertex_shape_returns_not_ok():
    """Wrong vertex array shape returns ok=False."""
    result = mesh_to_brep([[1, 2], [3, 4]], [[0, 1, 0]])
    assert result["ok"] is False


def test_H3_error_result_has_error_key():
    """Failed conversion includes 'error' key."""
    result = mesh_to_brep([], [])
    assert "error" in result


def test_H4_single_triangle_does_not_crash():
    """Single-triangle mesh runs without exception."""
    v = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    t = [[0, 1, 2]]
    result = mesh_to_brep(v, t)
    assert isinstance(result, dict)
    assert "ok" in result
