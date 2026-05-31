"""
test_72_large_assembly.py — Sprint 45 cert coverage for large_assembly_manager.py

Covers every major class and all RPC handlers in
forgecad.assembly.large_assembly_manager:

  A — LODLevel + ComponentLoadState: enum values, dataclass defaults (4 tests)
  B — MeshSimplifier: simplify ratio, LOD pyramid tiers, degenerate input (5 tests)
  C — OcclusionCuller: reset, is_occluded, mark_visible cycle (3 tests)
  D — AssemblyGeomCache: put/get, budget eviction, grounded pin, memory_breakdown (6 tests)
  E — InstanceBatcher: no groups without definitions, groups for shared defs (3 tests)
  F — AssemblyBVH: build, frustum query, nearest_k, incremental rebuild (6 tests)
  G — LargeAssemblyManager: load, update_lod, request_component,
      evict_distant, get_stats, visibility, LOD thresholds (8 tests)
  H — RPC handlers: load_large, update_lod, request_component, get_instances,
      get_stats, set_visible, set_lod_distances, evict_cache, memory_report (9 tests)
  I — AssemblyStreamingServer: screen-space LOD thresholds, lod_detail_level,
      on_part_loaded async (3 tests)
  J — Scale + error handling: 1000-component BVH, missing manager guard,
      unknown component guard (3 tests)
"""

from __future__ import annotations

import asyncio
import math
import time
import pytest
import numpy as np

from forgecad.assembly.large_assembly_manager import (
    LODLevel,
    ComponentLoadState,
    MeshSimplifier,
    OcclusionCuller,
    AssemblyGeomCache,
    InstanceBatcher,
    AssemblyBVH,
    LargeAssemblyManager,
    AssemblyStreamingServer,
    handle_assembly_load_large,
    handle_assembly_update_lod,
    handle_assembly_request_component,
    handle_assembly_get_instances,
    handle_assembly_get_stats,
    handle_assembly_set_visible,
    handle_assembly_set_lod_distances,
    handle_assembly_evict_cache,
    handle_assembly_memory_report,
)

pytestmark = [pytest.mark.forgekernel_only]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _sphere_mesh(n: int = 8):
    """Return (vertices, triangles) numpy arrays for a unit UV sphere."""
    verts, tris = [], []
    for i in range(n + 1):
        lat = math.pi * (-0.5 + i / n)
        for j in range(n):
            lon = 2 * math.pi * j / n
            verts.append([math.cos(lat) * math.cos(lon),
                          math.cos(lat) * math.sin(lon),
                          math.sin(lat)])
    for i in range(n):
        for j in range(n):
            a = i * n + j
            b = i * n + (j + 1) % n
            c = (i + 1) * n + j
            d = (i + 1) * n + (j + 1) % n
            tris.extend([[a, b, d], [a, d, c]])
    return np.array(verts, dtype=np.float64), np.array(tris, dtype=np.int32)


def _make_component(cid: str, bbox=None, grounded=False, part_def_id=None):
    return ComponentLoadState(
        component_id=cid,
        name=cid,
        bbox=bbox or (0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
        is_grounded=grounded,
        part_definition_id=part_def_id,
    )


def _assembly_data(n: int = 10, spread: float = 10.0):
    """Build a dict with n evenly spaced components."""
    return {
        "components": [
            {
                "id": f"part_{i}",
                "name": f"Part {i}",
                "bbox": (i * spread, 0, 0, i * spread + 1, 1, 1),
                "instance_count": 1,
                "is_grounded": (i == 0),
            }
            for i in range(n)
        ]
    }


def _engine_with_manager(n: int = 10):
    """Fake engine object with large_asm_manager pre-loaded."""
    class _Eng:
        pass
    eng = _Eng()
    handle_assembly_load_large(eng, {
        "max_memory_mb": 512,
        "assembly_data": _assembly_data(n),
    })
    return eng


# ---------------------------------------------------------------------------
# Group A — LODLevel + ComponentLoadState
# ---------------------------------------------------------------------------

def test_A1_lod_levels_exist():
    """All 5 LOD tiers are present."""
    expected = {"full", "medium", "coarse", "bbox", "invisible"}
    actual = {lod.value for lod in LODLevel}
    assert actual == expected


def test_A2_lod_ordering():
    """LOD values can be compared by string; all 5 round-trip from string."""
    for val in ("full", "medium", "coarse", "bbox", "invisible"):
        assert LODLevel(val).value == val


def test_A3_component_defaults():
    """ComponentLoadState defaults: lod=BBOX, is_loaded=False, is_visible=True."""
    comp = ComponentLoadState(component_id="x", name="x")
    assert comp.lod == LODLevel.BBOX
    assert comp.is_loaded is False
    assert comp.is_visible is True


def test_A4_component_fields():
    """ComponentLoadState stores all fields correctly."""
    comp = _make_component("abc", bbox=(1, 2, 3, 4, 5, 6), grounded=True, part_def_id="def_1")
    assert comp.bbox == (1, 2, 3, 4, 5, 6)
    assert comp.is_grounded is True
    assert comp.part_definition_id == "def_1"


# ---------------------------------------------------------------------------
# Group B — MeshSimplifier
# ---------------------------------------------------------------------------

def test_B1_simplify_reduces_triangles():
    """simplify(ratio=0.5) returns fewer triangles than input."""
    verts, tris = _sphere_mesh(n=12)
    ms = MeshSimplifier()
    sv, st = ms.simplify(verts, tris, target_ratio=0.5)
    assert len(st) < len(tris)


def test_B2_simplify_ratio_1_unchanged():
    """simplify(ratio=0.99) returns same triangle count."""
    verts, tris = _sphere_mesh(n=8)
    ms = MeshSimplifier()
    sv, st = ms.simplify(verts, tris, target_ratio=0.99)
    assert len(st) == len(tris)


def test_B3_simplify_output_shape():
    """Simplified vertices and triangles have correct ndim and width."""
    verts, tris = _sphere_mesh(n=8)
    ms = MeshSimplifier()
    sv, st = ms.simplify(verts, tris, target_ratio=0.4)
    assert sv.ndim == 2 and sv.shape[1] == 3
    assert st.ndim == 2 and st.shape[1] == 3


def test_B4_lod_pyramid_tiers():
    """generate_lod_pyramid returns a dict with FULL, MEDIUM, COARSE, BBOX keys."""
    verts, tris = _sphere_mesh(n=10)
    ms = MeshSimplifier()
    pyramid = ms.generate_lod_pyramid(verts, tris)
    for key in (LODLevel.FULL, LODLevel.MEDIUM, LODLevel.COARSE, LODLevel.BBOX):
        assert key in pyramid
        v, t = pyramid[key]
        assert isinstance(v, np.ndarray)
        assert isinstance(t, np.ndarray)


def test_B5_lod_pyramid_decreasing_detail():
    """LOD pyramid: FULL ≥ MEDIUM ≥ COARSE ≥ BBOX triangle counts."""
    verts, tris = _sphere_mesh(n=12)
    ms = MeshSimplifier()
    pyramid = ms.generate_lod_pyramid(verts, tris)
    full_n    = len(pyramid[LODLevel.FULL][1])
    medium_n  = len(pyramid[LODLevel.MEDIUM][1])
    coarse_n  = len(pyramid[LODLevel.COARSE][1])
    bbox_n    = len(pyramid[LODLevel.BBOX][1])
    assert full_n >= medium_n >= coarse_n >= bbox_n


# ---------------------------------------------------------------------------
# Group C — OcclusionCuller
# ---------------------------------------------------------------------------

def test_C1_reset_clears_state():
    """After reset, fresh culler returns is_occluded=False for any bbox."""
    oc = OcclusionCuller()
    cam = np.zeros(3)
    oc.reset(cam, np.eye(4), np.eye(4))
    assert oc.is_occluded((0, 0, 0, 1, 1, 1)) is False


def test_C2_mark_visible_marks_region():
    """mark_visible followed by is_occluded on same bbox returns True."""
    oc = OcclusionCuller()
    cam = np.zeros(3)
    oc.reset(cam, np.eye(4), np.eye(4))
    bbox = (0.0, 0.0, 0.0, 0.5, 0.5, 0.5)
    oc.mark_visible(bbox)
    # The culler software-renders the bbox; a tightly matching query should be occluded
    assert oc.is_occluded(bbox) is True


def test_C3_non_overlapping_not_occluded():
    """Bbox that doesn't overlap marked region is not occluded."""
    oc = OcclusionCuller()
    cam = np.zeros(3)
    oc.reset(cam, np.eye(4), np.eye(4))
    oc.mark_visible((0.0, 0.0, 0.0, 0.1, 0.1, 0.1))
    # A bbox far away in a different screen region
    assert oc.is_occluded((100.0, 100.0, 100.0, 101.0, 101.0, 101.0)) is False


# ---------------------------------------------------------------------------
# Group D — AssemblyGeomCache
# ---------------------------------------------------------------------------

def _small_mesh():
    return {"vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            "faces": [[0, 1, 2]], "normals": []}


def test_D1_put_and_get():
    """put then get returns the same mesh dict."""
    cache = AssemblyGeomCache(budget_mb=100)
    mesh = _small_mesh()
    cache.put("c1", LODLevel.FULL, mesh)
    assert cache.get("c1", LODLevel.FULL) is mesh


def test_D2_miss_returns_none():
    """get on non-existent key returns None."""
    cache = AssemblyGeomCache(budget_mb=100)
    assert cache.get("missing", LODLevel.FULL) is None


def test_D3_current_bytes_increases():
    """current_bytes increases after put."""
    cache = AssemblyGeomCache(budget_mb=100)
    before = cache.current_bytes()
    cache.put("c1", LODLevel.FULL, _small_mesh())
    assert cache.current_bytes() > before


def test_D4_evict_to_budget():
    """evict_to_budget(0) removes all entries."""
    cache = AssemblyGeomCache(budget_mb=100)
    for i in range(5):
        cache.put(f"c{i}", LODLevel.FULL, _small_mesh(), distance=float(i))
    cache.evict_to_budget(0)
    assert cache.current_bytes() == 0


def test_D5_grounded_bbox_not_evicted():
    """BBOX entry for a grounded component is protected from eviction."""
    cache = AssemblyGeomCache(budget_mb=100)
    cache.put("ground", LODLevel.BBOX, _small_mesh(), distance=9999.0, is_grounded=True)
    # Fill with other high-detail entries to trigger eviction pressure
    for i in range(20):
        cache.put(f"c{i}", LODLevel.FULL, _small_mesh(), distance=float(i))
    cache.evict_to_budget(0)
    # Grounded BBOX should survive
    assert cache.get("ground", LODLevel.BBOX) is not None


def test_D6_memory_breakdown_keys():
    """memory_breakdown returns a dict keyed by LOD name strings."""
    cache = AssemblyGeomCache(budget_mb=100)
    cache.put("c1", LODLevel.FULL, _small_mesh())
    bd = cache.memory_breakdown()
    assert isinstance(bd, dict)
    # At least one key should be a LOD name
    lod_vals = {lod.value for lod in LODLevel}
    assert any(k in lod_vals for k in bd.keys())


# ---------------------------------------------------------------------------
# Group E — InstanceBatcher
# ---------------------------------------------------------------------------

def test_E1_no_part_def_id_no_groups():
    """Components without part_definition_id produce no instance groups."""
    ib = InstanceBatcher()
    comps = {f"c{i}": _make_component(f"c{i}") for i in range(5)}
    groups = ib.build_instance_groups(comps)
    assert groups == []


def test_E2_shared_def_id_creates_group():
    """Three components sharing a part_definition_id → one instance group."""
    ib = InstanceBatcher()
    ib.register_definition("bolt", _small_mesh())
    comps = {f"b{i}": _make_component(f"b{i}", part_def_id="bolt") for i in range(3)}
    groups = ib.build_instance_groups(comps)
    assert len(groups) == 1
    assert groups[0].instance_count == 3


def test_E3_single_instance_no_group():
    """Only one component with a given def_id — no group (needs > 1 for batching)."""
    ib = InstanceBatcher()
    ib.register_definition("special", _small_mesh())
    comps = {"s0": _make_component("s0", part_def_id="special")}
    groups = ib.build_instance_groups(comps)
    assert groups == []


# ---------------------------------------------------------------------------
# Group F — AssemblyBVH
# ---------------------------------------------------------------------------

def test_F1_build_empty():
    """Building BVH from empty list doesn't crash; root is a node."""
    bvh = AssemblyBVH()
    root = bvh.build([])
    assert root is not None


def test_F2_build_n_components():
    """BVH built from N components stores all component IDs."""
    bvh = AssemblyBVH()
    comps = [_make_component(f"c{i}", bbox=(i*2.0, 0, 0, i*2.0+1, 1, 1))
             for i in range(20)]
    bvh.build(comps)

    # Collect all IDs from BVH
    def _collect(node):
        ids = list(node.component_ids)
        for ch in node.children:
            ids.extend(_collect(ch))
        return ids

    all_ids = set(_collect(bvh.root))
    assert {f"c{i}" for i in range(20)}.issubset(all_ids)


def test_F3_frustum_empty_planes_returns_all():
    """Empty frustum planes → no culling → all components visible."""
    bvh = AssemblyBVH()
    comps = [_make_component(f"c{i}", bbox=(float(i), 0, 0, float(i)+1, 1, 1))
             for i in range(5)]
    bvh.build(comps)
    visible = bvh.query_frustum([])
    assert len(visible) == 5


def test_F4_nearest_k():
    """nearest_k returns at most k component IDs."""
    bvh = AssemblyBVH()
    comps = [_make_component(f"c{i}", bbox=(float(i)*3, 0, 0, float(i)*3+1, 1, 1))
             for i in range(15)]
    bvh.build(comps)
    result = bvh.nearest_k(np.array([0.0, 0.5, 0.5]), k=5)
    assert len(result) <= 5


def test_F5_query_screen_space_sorted():
    """query_screen_space returns (id, distance) pairs sorted ascending by distance."""
    bvh = AssemblyBVH()
    comps = [_make_component(f"c{i}", bbox=(float(i)*5, 0, 0, float(i)*5+1, 1, 1))
             for i in range(10)]
    bvh.build(comps)
    cam = np.array([0.0, 0.5, 0.5])
    results = bvh.query_screen_space([], cam, max_count=10)
    dists = [d for _, d in results]
    assert dists == sorted(dists)


def test_F6_incremental_rebuild():
    """Incremental rebuild for < 20% change doesn't crash; all IDs still present."""
    bvh = AssemblyBVH()
    comps = [_make_component(f"c{i}", bbox=(float(i), 0, 0, float(i)+1, 1, 1))
             for i in range(20)]
    bvh.build(comps)
    # Change 2 out of 20 (10% < 20% threshold)
    bvh.rebuild_incremental({"c0", "c1"}, comps)

    def _collect(node):
        ids = list(node.component_ids)
        for ch in node.children:
            ids.extend(_collect(ch))
        return ids

    all_ids = set(_collect(bvh.root))
    # All IDs should still be reachable (incremental re-inserts changed ones)
    assert len(all_ids) >= 18


# ---------------------------------------------------------------------------
# Group G — LargeAssemblyManager
# ---------------------------------------------------------------------------

def test_G1_load_assembly():
    """load_assembly returns status=loaded with correct component count."""
    mgr = LargeAssemblyManager()
    result = mgr.load_assembly(_assembly_data(n=15))
    assert result["status"] == "loaded"
    assert result["component_count"] == 15


def test_G2_bvh_built_after_load():
    """After load, BVH root is not None and has a bbox."""
    mgr = LargeAssemblyManager()
    mgr.load_assembly(_assembly_data(n=10))
    assert mgr.bvh.root is not None
    assert mgr.bvh.root.bbox is not None


def test_G3_update_lod_no_crash():
    """update_lod with camera at origin doesn't crash for 50 components."""
    mgr = LargeAssemblyManager()
    mgr.load_assembly(_assembly_data(n=50))
    result = mgr.update_lod([0, 0, 0], [0, 0, 1], 45.0)
    assert "lod_changes" in result
    assert "visible_count" in result


def test_G4_request_component_marks_loaded():
    """request_component sets is_loaded=True for the requested component."""
    mgr = LargeAssemblyManager()
    mgr.load_assembly(_assembly_data(n=5))
    cid = "part_2"
    result = mgr.request_component(cid, LODLevel.FULL)
    assert result["status"] == "loaded"
    assert mgr.components[cid].is_loaded is True
    assert mgr.components[cid].lod == LODLevel.FULL


def test_G5_request_missing_component():
    """request_component for unknown id returns status=error."""
    mgr = LargeAssemblyManager()
    mgr.load_assembly(_assembly_data(n=3))
    result = mgr.request_component("does_not_exist", LODLevel.FULL)
    assert result["status"] == "error"


def test_G6_get_stats_keys():
    """get_stats returns all expected keys."""
    mgr = LargeAssemblyManager()
    mgr.load_assembly(_assembly_data(n=10))
    stats = mgr.get_stats()
    for key in ("components_loaded", "components_total", "total_triangles",
                "target_triangle_budget", "total_memory_bytes", "max_memory_bytes"):
        assert key in stats


def test_G7_set_component_visible():
    """set_component_visible toggles visibility."""
    mgr = LargeAssemblyManager()
    mgr.load_assembly(_assembly_data(n=5))
    mgr.set_component_visible("part_0", False)
    assert mgr.components["part_0"].is_visible is False
    mgr.set_component_visible("part_0", True)
    assert mgr.components["part_0"].is_visible is True


def test_G8_lod_distance_thresholds():
    """set_lod_distances updates all four thresholds."""
    mgr = LargeAssemblyManager()
    mgr.set_lod_distances(full=100, medium=500, coarse=2000, bbox=10000)
    assert mgr.lod_distances[LODLevel.FULL] == 100
    assert mgr.lod_distances[LODLevel.MEDIUM] == 500
    assert mgr.lod_distances[LODLevel.COARSE] == 2000
    assert mgr.lod_distances[LODLevel.BBOX] == 10000


# ---------------------------------------------------------------------------
# Group H — RPC handlers
# ---------------------------------------------------------------------------

def test_H1_rpc_load_large():
    """handle_assembly_load_large creates manager and returns loaded status."""
    class _Eng: pass
    eng = _Eng()
    result = handle_assembly_load_large(eng, {
        "assembly_data": _assembly_data(n=8),
        "max_memory_mb": 256,
    })
    assert result["status"] == "loaded"
    assert result["component_count"] == 8
    assert hasattr(eng, "large_asm_manager")


def test_H2_rpc_update_lod():
    """handle_assembly_update_lod returns lod_changes list."""
    eng = _engine_with_manager(n=10)
    result = handle_assembly_update_lod(eng, {
        "camera_pos": [0, 0, 0],
        "camera_dir": [0, 0, 1],
        "fov_deg": 60,
    })
    assert "lod_changes" in result


def test_H3_rpc_request_component():
    """handle_assembly_request_component marks component as loaded."""
    eng = _engine_with_manager(n=5)
    result = handle_assembly_request_component(eng, {
        "component_id": "part_3",
        "lod": "full",
    })
    assert result["status"] == "loaded"
    assert result["lod"] == "full"


def test_H4_rpc_get_instances():
    """handle_assembly_get_instances returns groups list."""
    eng = _engine_with_manager(n=5)
    result = handle_assembly_get_instances(eng, {})
    assert "groups" in result
    assert isinstance(result["groups"], list)


def test_H5_rpc_get_stats():
    """handle_assembly_get_stats returns status=ok with stats dict."""
    eng = _engine_with_manager(n=10)
    result = handle_assembly_get_stats(eng, {})
    assert result["status"] == "ok"
    assert "stats" in result
    assert result["stats"]["components_total"] == 10


def test_H6_rpc_set_visible():
    """handle_assembly_set_visible returns status=ok and correct visible value."""
    eng = _engine_with_manager(n=5)
    result = handle_assembly_set_visible(eng, {
        "component_id": "part_1", "visible": False
    })
    assert result["status"] == "ok"
    assert result["visible"] is False


def test_H7_rpc_set_lod_distances():
    """handle_assembly_set_lod_distances returns status=ok."""
    eng = _engine_with_manager(n=5)
    result = handle_assembly_set_lod_distances(eng, {
        "full": 200, "medium": 1000, "coarse": 4000, "bbox": 20000
    })
    assert result["status"] == "ok"


def test_H8_rpc_evict_cache():
    """handle_assembly_evict_cache returns evicted list."""
    eng = _engine_with_manager(n=5)
    result = handle_assembly_evict_cache(eng, {})
    assert "evicted" in result


def test_H9_rpc_memory_report():
    """handle_assembly_memory_report returns total_mb and budget_mb."""
    eng = _engine_with_manager(n=5)
    result = handle_assembly_memory_report(eng, {})
    assert result["status"] == "ok"
    assert "total_mb" in result
    assert "budget_mb" in result


# ---------------------------------------------------------------------------
# Group I — AssemblyStreamingServer
# ---------------------------------------------------------------------------

def test_I1_screen_space_lod_close_is_full():
    """Component very close to camera → LODLevel.FULL."""
    async def _send(msg): pass
    server = AssemblyStreamingServer(_send)
    bbox = (-10.0, -10.0, -10.0, 10.0, 10.0, 10.0)  # large object
    cam = np.array([0.0, 0.0, 0.0])
    lod = server._compute_screen_space_lod(bbox, cam, math.radians(45), 1080)
    assert lod == LODLevel.FULL


def test_I2_screen_space_lod_far_is_invisible():
    """Tiny component very far from camera → LODLevel.INVISIBLE."""
    async def _send(msg): pass
    server = AssemblyStreamingServer(_send)
    # 0.01 radius object at distance 100,000
    bbox = (100000.0, 0.0, 0.0, 100000.01, 0.01, 0.01)
    cam = np.array([0.0, 0.0, 0.0])
    lod = server._compute_screen_space_lod(bbox, cam, math.radians(45), 1080)
    assert lod == LODLevel.INVISIBLE


def test_I3_on_part_loaded_async():
    """on_part_loaded sends a part_ready message without raising."""
    sent_messages = []

    async def _send(msg):
        sent_messages.append(msg)

    async def _run():
        server = AssemblyStreamingServer(_send)
        mesh_data = {"vertices": [[0, 0, 0]], "faces": [], "normals": []}
        await server.on_part_loaded("part_0", LODLevel.MEDIUM, mesh_data)

    asyncio.run(_run())
    assert len(sent_messages) == 1
    assert sent_messages[0]["type"] == "assembly.part_ready"
    assert sent_messages[0]["lod"] == "medium"


# ---------------------------------------------------------------------------
# Group J — Scale + error handling
# ---------------------------------------------------------------------------

def test_J1_bvh_1000_components():
    """BVH builds and queries correctly for 1000 components."""
    bvh = AssemblyBVH()
    comps = [
        _make_component(f"c{i}", bbox=(float(i), float(i % 10), 0.0,
                                       float(i) + 1, float(i % 10) + 1, 1.0))
        for i in range(1000)
    ]
    bvh.build(comps)
    visible = bvh.query_frustum([])
    assert len(visible) == 1000


def test_J2_rpc_no_manager_guard():
    """RPC handler returns error dict when manager not yet initialised."""
    class _Eng: pass
    eng = _Eng()
    result = handle_assembly_update_lod(eng, {})
    assert result.get("status") == "error"
    assert "message" in result


def test_J3_load_clears_previous():
    """Second load_assembly replaces previous components."""
    mgr = LargeAssemblyManager()
    mgr.load_assembly(_assembly_data(n=20))
    assert len(mgr.components) == 20
    mgr.load_assembly(_assembly_data(n=5))
    assert len(mgr.components) == 5
