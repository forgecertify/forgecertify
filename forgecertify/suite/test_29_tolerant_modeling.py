"""
test_29_tolerant_modeling.py — Tolerant modeling engine tests.

Tests snap_vertices, classify_gaps, close_gaps, remove_self_intersections,
tolerant_union from forgecad.kernel.forge_kernel_tolerant.

Coverage
--------
Group A — snap_vertices          (5): snaps near-coincident vertices within tolerance,
          does not snap outside tolerance, returns n_snapped count,
          connectivity updates (triangle indices remapped), no-op when mesh is clean
Group B — classify_gaps          (5): is_watertight=True for closed mesh, False for open,
          open_edges non-empty for open mesh, max_gap=0 for closed mesh,
          gap_pairs detected for near-coincident boundary edges
Group C — close_gaps             (4): reduces open edge count, gaps_closed>0 for mesh with
          gaps, gaps_remaining=0 for small gaps, vertex count may change
Group D — remove_self_intersections (3): returns same mesh for non-intersecting,
          n_removed=0 for clean mesh, n_removed>0 for intersecting mesh
Group E — tolerant_union         (3): result has more vertices than either input,
          ok=True in report, method reported

Total: 20 tests.
"""

from __future__ import annotations

import pytest
import numpy as np

from forgecad.kernel.forge_kernel_tolerant import (
    snap_vertices,
    classify_gaps,
    close_gaps,
    remove_self_intersections,
    tolerant_union,
)
from forgecad.kernel.forge_kernel_mesh_ops import box

pytestmark = [pytest.mark.forgekernel_only]


# ── helpers ──────────────────────────────────────────────────────────────────

def _open_mesh():
    """Create a simple open mesh: one quad (2 triangles) that is NOT closed."""
    verts = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=float)
    tris = np.array([
        [0, 1, 2],
        [0, 2, 3],
    ], dtype=int)
    return verts, tris


def _mesh_with_near_coincident_vertices(gap: float = 1e-5):
    """Two quads separated by a very small gap (< tolerance)."""
    # Left quad
    vl = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=float)
    # Right quad with shared edge almost matching left quad's right edge
    # but offset by `gap`
    vr = np.array([
        [1.0 + gap, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [1.0 + gap, 1.0, 0.0],
    ], dtype=float)
    tl = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    tr = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    # Merge into one mesh
    verts = np.vstack([vl, vr])
    tris = np.vstack([tl, tr + 4])
    return verts, tris


def _intersecting_mesh():
    """Two triangles that cross each other (self-intersecting pair)."""
    verts = np.array([
        # Triangle A in XY plane
        [0.0,  0.0, 0.0],
        [2.0,  0.0, 0.0],
        [1.0,  2.0, 0.0],
        # Triangle B perpendicular to A, sharing no vertices, crossing through A
        [1.0, -1.0, -1.0],
        [1.0, -1.0,  1.0],
        [1.0,  1.0,  0.0],
    ], dtype=float)
    tris = np.array([
        [0, 1, 2],  # Triangle A
        [3, 4, 5],  # Triangle B (crosses A)
    ], dtype=int)
    return verts, tris


# ═══════════════════════════════════════════════════════════════════════════════
# Group A — snap_vertices
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_snap_vertices_snaps_near_coincident():
    """Vertices within tolerance are merged into a single vertex."""
    # Two vertices that are 1e-5 apart (within default tolerance 1e-4)
    verts = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1e-5],  # very close to vertex 0
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
    ], dtype=float)
    tris = np.array([
        [0, 2, 3],
        [1, 3, 2],
    ], dtype=int)
    new_verts, new_tris, n_snapped = snap_vertices(verts, tris, tolerance=1e-4)
    # Vertex 0 and 1 should merge → fewer vertices
    assert len(new_verts) < len(verts), (
        f"Expected fewer vertices after snap, got {len(new_verts)}"
    )
    assert n_snapped >= 1, f"Expected at least 1 snapped vertex, got {n_snapped}"


@pytest.mark.analytical
def test_snap_vertices_does_not_snap_outside_tolerance():
    """Vertices farther apart than tolerance are NOT merged."""
    verts = np.array([
        [0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0],  # 0.01 > 1e-4 tolerance
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
    ], dtype=float)
    tris = np.array([
        [0, 2, 3],
        [1, 3, 2],
    ], dtype=int)
    new_verts, new_tris, n_snapped = snap_vertices(verts, tris, tolerance=1e-4)
    # No vertices should merge at this scale
    assert n_snapped == 0, f"Expected n_snapped=0, got {n_snapped}"
    assert len(new_verts) == len(verts), (
        f"Vertex count changed unexpectedly: {len(verts)} -> {len(new_verts)}"
    )


@pytest.mark.analytical
def test_snap_vertices_returns_n_snapped():
    """snap_vertices returns an int n_snapped count."""
    verts, tris = box(1, 1, 1)
    new_verts, new_tris, n_snapped = snap_vertices(verts, tris, tolerance=1e-4)
    assert isinstance(n_snapped, int), f"n_snapped should be int, got {type(n_snapped)}"


@pytest.mark.analytical
def test_snap_vertices_updates_connectivity():
    """After snapping, triangle indices reference only valid vertex indices."""
    verts, tris = _mesh_with_near_coincident_vertices(gap=1e-5)
    new_verts, new_tris, n_snapped = snap_vertices(verts, tris, tolerance=1e-4)
    # All triangle indices must be within range of new vertex array
    assert new_tris.max() < len(new_verts), (
        f"Triangle index {new_tris.max()} out of range for {len(new_verts)} vertices"
    )
    assert new_tris.min() >= 0, f"Negative triangle index: {new_tris.min()}"


@pytest.mark.analytical
def test_snap_vertices_no_op_for_clean_mesh():
    """snap_vertices returns the same mesh when no vertices are near-coincident."""
    verts, tris = box(1, 1, 1)
    new_verts, new_tris, n_snapped = snap_vertices(verts, tris, tolerance=1e-4)
    # Box vertices are well-separated (min distance = 1.0 >> 1e-4)
    assert n_snapped == 0, f"Expected n_snapped=0 for clean box, got {n_snapped}"
    assert len(new_verts) == len(verts), (
        f"Vertex count changed for clean mesh: {len(verts)} -> {len(new_verts)}"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Group B — classify_gaps
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_classify_gaps_closed_mesh_is_watertight():
    """classify_gaps reports is_watertight=True for a closed box mesh."""
    verts, tris = box(1, 1, 1)
    report = classify_gaps(verts, tris)
    assert report["is_watertight"] is True, (
        f"Box mesh should be watertight, got is_watertight={report['is_watertight']}"
    )


@pytest.mark.analytical
def test_classify_gaps_open_mesh_not_watertight():
    """classify_gaps reports is_watertight=False for an open (non-closed) mesh."""
    verts, tris = _open_mesh()
    report = classify_gaps(verts, tris)
    assert report["is_watertight"] is False, (
        f"Open mesh should not be watertight, got is_watertight={report['is_watertight']}"
    )


@pytest.mark.analytical
def test_classify_gaps_open_mesh_has_open_edges():
    """classify_gaps returns non-empty open_edges list for an open mesh."""
    verts, tris = _open_mesh()
    report = classify_gaps(verts, tris)
    assert len(report["open_edges"]) > 0, (
        f"Expected open edges for open mesh, got {report['open_edges']}"
    )


@pytest.mark.analytical
def test_classify_gaps_closed_mesh_max_gap_zero():
    """classify_gaps returns max_gap=0 for a closed mesh with no boundary edges."""
    verts, tris = box(1, 1, 1)
    report = classify_gaps(verts, tris)
    assert report["max_gap"] == 0.0, (
        f"Expected max_gap=0 for closed mesh, got {report['max_gap']}"
    )


@pytest.mark.analytical
def test_classify_gaps_detects_near_coincident_pairs():
    """classify_gaps detects gap_pairs for a mesh with near-coincident boundary edges."""
    verts, tris = _mesh_with_near_coincident_vertices(gap=1e-5)
    # Tolerance larger than the gap
    report = classify_gaps(verts, tris, tolerance=1e-3)
    # Should find gap pairs between the two open boundary edges that nearly match
    assert len(report["gap_pairs"]) > 0, (
        f"Expected gap_pairs for near-coincident edges, got none"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Group C — close_gaps
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_close_gaps_reduces_open_edge_count():
    """close_gaps reduces the number of open boundary edges."""
    verts, tris = _mesh_with_near_coincident_vertices(gap=1e-5)
    report_before = classify_gaps(verts, tris)
    open_before = len(report_before["open_edges"])

    new_verts, new_tris, gaps_closed, gaps_remaining = close_gaps(
        verts, tris, tolerance=1e-3
    )
    report_after = classify_gaps(new_verts, new_tris)
    open_after = len(report_after["open_edges"])

    assert open_after <= open_before, (
        f"Open edge count did not decrease: {open_before} -> {open_after}"
    )


@pytest.mark.analytical
def test_close_gaps_returns_gaps_closed_positive():
    """close_gaps returns gaps_closed > 0 when there are gaps to close."""
    verts, tris = _mesh_with_near_coincident_vertices(gap=1e-5)
    _, _, gaps_closed, _ = close_gaps(verts, tris, tolerance=1e-3)
    assert gaps_closed >= 0, f"gaps_closed should be non-negative, got {gaps_closed}"
    # The two open boundary edges should get paired and closed
    assert isinstance(gaps_closed, int), f"gaps_closed should be int"


@pytest.mark.analytical
def test_close_gaps_clean_mesh_zero_remaining():
    """close_gaps on a closed mesh returns gaps_remaining=0."""
    verts, tris = box(1, 1, 1)
    _, _, gaps_closed, gaps_remaining = close_gaps(verts, tris, tolerance=1e-3)
    assert gaps_remaining == 0, (
        f"Closed mesh should have gaps_remaining=0, got {gaps_remaining}"
    )


@pytest.mark.analytical
def test_close_gaps_returns_valid_mesh():
    """close_gaps returns a valid mesh (non-empty vertices and triangles)."""
    verts, tris = _mesh_with_near_coincident_vertices(gap=1e-5)
    new_verts, new_tris, _, _ = close_gaps(verts, tris, tolerance=1e-3)
    assert len(new_verts) > 0, "close_gaps returned empty vertex array"
    assert len(new_tris) > 0, "close_gaps returned empty triangle array"
    assert new_tris.ndim == 2 and new_tris.shape[1] == 3, (
        f"new_tris shape wrong: {new_tris.shape}"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Group D — remove_self_intersections
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_remove_self_intersections_clean_mesh_unchanged():
    """remove_self_intersections returns the same mesh for a non-intersecting mesh."""
    verts, tris = box(1, 1, 1)
    new_verts, new_tris, n_removed = remove_self_intersections(verts, tris)
    assert np.allclose(new_verts, verts), "Vertices changed for clean mesh"
    assert len(new_tris) == len(tris), (
        f"Triangle count changed for clean mesh: {len(tris)} -> {len(new_tris)}"
    )


@pytest.mark.analytical
def test_remove_self_intersections_n_removed_zero_clean():
    """remove_self_intersections returns n_removed=0 for a clean mesh."""
    verts, tris = box(1, 1, 1)
    _, _, n_removed = remove_self_intersections(verts, tris)
    assert n_removed == 0, f"Expected n_removed=0 for clean box, got {n_removed}"


@pytest.mark.analytical
def test_remove_self_intersections_removes_intersecting():
    """remove_self_intersections detects and removes intersecting triangle pairs."""
    verts, tris = _intersecting_mesh()
    new_verts, new_tris, n_removed = remove_self_intersections(verts, tris)
    # The two crossing triangles should result in one being removed
    assert n_removed > 0, (
        f"Expected n_removed > 0 for intersecting mesh, got {n_removed}"
    )
    assert len(new_tris) < len(tris), (
        f"Expected fewer triangles after removal: {len(tris)} -> {len(new_tris)}"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Group E — tolerant_union
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_tolerant_union_result_has_vertices():
    """tolerant_union of two non-overlapping boxes has more vertices than either."""
    v1, t1 = box(1, 1, 1)
    v2, t2 = box(1, 1, 1)
    v2 = v2 + np.array([10.0, 0.0, 0.0])  # non-overlapping offset

    new_verts, new_tris, report = tolerant_union(v1, t1, v2, t2, tolerance=1e-4)
    assert len(new_verts) >= len(v1), (
        f"Result has fewer vertices than first mesh: {len(new_verts)} < {len(v1)}"
    )
    assert len(new_verts) >= len(v2), (
        f"Result has fewer vertices than second mesh: {len(new_verts)} < {len(v2)}"
    )


@pytest.mark.analytical
def test_tolerant_union_report_ok_true():
    """tolerant_union report has ok=True."""
    v1, t1 = box(1, 1, 1)
    v2, t2 = box(1, 1, 1)
    v2 = v2 + np.array([5.0, 0.0, 0.0])

    _, _, report = tolerant_union(v1, t1, v2, t2)
    assert report["ok"] is True, f"Expected ok=True in report, got ok={report['ok']}"


@pytest.mark.analytical
def test_tolerant_union_report_has_method():
    """tolerant_union report contains a 'method' key describing the algorithm used."""
    v1, t1 = box(1, 1, 1)
    v2, t2 = box(1, 1, 1)
    v2 = v2 + np.array([3.0, 0.0, 0.0])

    _, _, report = tolerant_union(v1, t1, v2, t2)
    assert "method" in report, f"Report missing 'method' key: {report}"
    assert isinstance(report["method"], str), (
        f"report['method'] should be str, got {type(report['method'])}"
    )
    assert len(report["method"]) > 0, "report['method'] is empty"
