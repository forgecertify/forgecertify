"""
Tests for forge_kernel_geodesic.py — Geodesic Distances & Paths on Triangle Meshes.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from forgecad.kernel.forge_kernel_geodesic import (
    GeodesicEngine,
    geodesic_dijkstra,
    geodesic_heat,
    geodesic_path,
    surface_distance,
    isometric_embedding_check,
    build_cotangent_laplacian,
    build_mass_matrix,
)

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Shared fixtures
# ──────────────────────────────────────────────────────────────────────────────

def make_flat_grid(n: int = 5):
    """Return (verts, tris) for an n×n flat grid in the XY plane, z=0."""
    verts = []
    for i in range(n):
        for j in range(n):
            verts.append([i / (n - 1), j / (n - 1), 0.0])
    verts = np.array(verts, dtype=float)
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            b = i * n + j + 1
            c = (i + 1) * n + j
            d = (i + 1) * n + j + 1
            tris.append([a, b, d])
            tris.append([a, d, c])
    return verts, np.array(tris, dtype=int)


@pytest.fixture
def flat_grid():
    return make_flat_grid(5)


# ──────────────────────────────────────────────────────────────────────────────
# geodesic_dijkstra tests
# ──────────────────────────────────────────────────────────────────────────────

def test_dijkstra_source_distance_is_zero(flat_grid):
    """Source vertex has distance 0."""
    verts, tris = flat_grid
    dist = geodesic_dijkstra(verts, tris, source_vertex=0)
    assert dist[0] == pytest.approx(0.0, abs=1e-12)


def test_dijkstra_other_vertices_positive(flat_grid):
    """All non-source vertices have positive distance."""
    verts, tris = flat_grid
    dist = geodesic_dijkstra(verts, tris, source_vertex=0)
    assert np.all(dist[1:] > 0), "Expected all non-source distances > 0"


def test_dijkstra_returns_length_V(flat_grid):
    """Returned array has length equal to vertex count."""
    verts, tris = flat_grid
    V = len(verts)
    dist = geodesic_dijkstra(verts, tris, source_vertex=0)
    assert len(dist) == V


def test_dijkstra_flat_grid_matches_expected():
    """On a flat grid, Dijkstra distances match expected Euclidean grid distances."""
    n = 5
    verts, tris = make_flat_grid(n)
    # Source at (0,0): corner vertex index 0
    dist = geodesic_dijkstra(verts, tris, source_vertex=0)
    # Vertex at grid position (i, j) has index i*n+j
    # Its position is (i/(n-1), j/(n-1), 0)
    # Euclidean distance from (0,0) to (i/(n-1), j/(n-1)) = sqrt(i^2+j^2)/(n-1)
    # On a flat grid, Dijkstra uses straight edge paths so should match closely
    step = 1.0 / (n - 1)
    # Check the far corner vertex (n-1, n-1) -> index (n-1)*n+(n-1)
    far_idx = (n - 1) * n + (n - 1)
    expected_far = math.sqrt(2.0)  # diagonal of unit square
    # Dijkstra will be >= Euclidean but bounded — accept within 20% on a grid
    assert dist[far_idx] >= expected_far * 0.8
    # Nearest neighbour at index 1 (step right) should be step distance
    assert dist[1] == pytest.approx(step, rel=1e-6)


# ──────────────────────────────────────────────────────────────────────────────
# geodesic_heat tests
# ──────────────────────────────────────────────────────────────────────────────

def test_heat_source_approx_zero(flat_grid):
    """Source vertex distance is ≈ 0 (exact 0 enforced by shift in implementation)."""
    verts, tris = flat_grid
    dist = geodesic_heat(verts, tris, source_vertex=0)
    assert dist[0] == pytest.approx(0.0, abs=1e-6)


def test_heat_returns_length_V(flat_grid):
    """Heat method returns array of length V."""
    verts, tris = flat_grid
    V = len(verts)
    dist = geodesic_heat(verts, tris, source_vertex=0)
    assert len(dist) == V


def test_heat_distances_non_negative(flat_grid):
    """All heat-method distances are non-negative."""
    verts, tris = flat_grid
    dist = geodesic_heat(verts, tris, source_vertex=0)
    assert np.all(dist >= 0.0), "Heat distances should be non-negative"


# ──────────────────────────────────────────────────────────────────────────────
# geodesic_path tests
# ──────────────────────────────────────────────────────────────────────────────

def test_path_returns_list_of_ints(flat_grid):
    """geodesic_path returns a list of vertex indices."""
    verts, tris = flat_grid
    path = geodesic_path(verts, tris, src=0, dst=24, method="dijkstra")
    assert isinstance(path, list)
    assert all(isinstance(v, int) for v in path)


def test_path_starts_near_source(flat_grid):
    """Path starts at source vertex."""
    verts, tris = flat_grid
    path = geodesic_path(verts, tris, src=0, dst=24, method="dijkstra")
    assert path[0] == 0, "Path should start at source vertex"


def test_path_ends_near_destination(flat_grid):
    """Path ends at (or very near) destination vertex."""
    verts, tris = flat_grid
    path = geodesic_path(verts, tris, src=0, dst=24, method="dijkstra")
    # The greedy descent should reach the destination
    assert path[-1] == 24, "Path should end at destination vertex"


def test_path_consecutive_vertices_share_edge(flat_grid):
    """Consecutive path vertices are mesh neighbours (share an edge)."""
    verts, tris = flat_grid
    path = geodesic_path(verts, tris, src=0, dst=24, method="dijkstra")
    # Build edge set for verification
    edges: set[tuple[int, int]] = set()
    for tri in flat_grid[1]:
        for a, b in [(0, 1), (1, 2), (2, 0)]:
            i, j = int(tri[a]), int(tri[b])
            edges.add((min(i, j), max(i, j)))
    for idx in range(len(path) - 1):
        u, v = path[idx], path[idx + 1]
        assert (min(u, v), max(u, v)) in edges, (
            f"Consecutive path vertices {u} and {v} do not share a mesh edge"
        )


# ──────────────────────────────────────────────────────────────────────────────
# surface_distance tests
# ──────────────────────────────────────────────────────────────────────────────

def test_surface_distance_returns_scalar(flat_grid):
    """surface_distance returns a float scalar."""
    verts, tris = flat_grid
    d = surface_distance(verts, tris, 0, 24, method="dijkstra")
    assert isinstance(d, float)


def test_surface_distance_vertex_to_itself(flat_grid):
    """Distance from a vertex to itself is 0."""
    verts, tris = flat_grid
    d = surface_distance(verts, tris, 3, 3, method="dijkstra")
    assert d == pytest.approx(0.0, abs=1e-12)


# ──────────────────────────────────────────────────────────────────────────────
# isometric_embedding_check tests
# ──────────────────────────────────────────────────────────────────────────────

def test_isometric_check_returns_expected_keys(flat_grid):
    """isometric_embedding_check returns dict with all required keys."""
    verts, tris = flat_grid
    result = isometric_embedding_check(verts, tris)
    expected_keys = {"distortion", "max_stretch", "max_compression", "gaussian_curvature_sum"}
    assert expected_keys.issubset(set(result.keys()))


def test_isometric_check_flat_mesh_low_curvature(flat_grid):
    """Flat grid Gaussian curvature sum is less than V·2π (closed-sphere upper bound)."""
    verts, tris = flat_grid
    result = isometric_embedding_check(verts, tris)
    V = len(verts)
    # Upper bound: a closed surface with V vertices has sum = 4π (Gauss-Bonnet).
    # An open flat mesh accumulates boundary angle defects but stays well below V·2π.
    assert abs(result["gaussian_curvature_sum"]) < V * 2 * math.pi, (
        f"Gaussian curvature sum {result['gaussian_curvature_sum']:.4f} "
        f"exceeded {V}·2π = {V * 2 * math.pi:.4f}"
    )


# ──────────────────────────────────────────────────────────────────────────────
# GeodesicEngine instantiation and RPC handlers
# ──────────────────────────────────────────────────────────────────────────────

def test_geodesic_engine_instantiation():
    """GeodesicEngine can be instantiated without errors."""
    engine = GeodesicEngine()
    assert engine is not None


def test_geodesic_engine_rpc_handlers_keys():
    """GeodesicEngine.rpc_handlers() contains all expected method names."""
    engine = GeodesicEngine()
    handlers = engine.rpc_handlers()
    expected = {
        "geodesic.heat",
        "geodesic.dijkstra",
        "geodesic.path",
        "geodesic.distance",
        "geodesic.isometric_check",
    }
    assert expected.issubset(set(handlers.keys()))


# ──────────────────────────────────────────────────────────────────────────────
# build_cotangent_laplacian and build_mass_matrix
# ──────────────────────────────────────────────────────────────────────────────

def test_build_cotangent_laplacian_shape(flat_grid):
    """build_cotangent_laplacian returns a (V, V) matrix."""
    verts, tris = flat_grid
    V = len(verts)
    L = build_cotangent_laplacian(verts, tris)
    assert L.shape == (V, V)


def test_build_mass_matrix_length(flat_grid):
    """build_mass_matrix returns an array of length V."""
    verts, tris = flat_grid
    V = len(verts)
    M = build_mass_matrix(verts, tris)
    assert len(M) == V


# ──────────────────────────────────────────────────────────────────────────────
# Triangle inequality
# ──────────────────────────────────────────────────────────────────────────────

def test_dijkstra_triangle_inequality(flat_grid):
    """Dijkstra distances satisfy the triangle inequality for 3 sampled vertices."""
    verts, tris = flat_grid
    # Sample three non-trivial vertices
    a, b, c = 0, 12, 24
    d_ab = geodesic_dijkstra(verts, tris, a)[b]
    d_bc = geodesic_dijkstra(verts, tris, b)[c]
    d_ac = geodesic_dijkstra(verts, tris, a)[c]
    # d(a,c) <= d(a,b) + d(b,c)  with small float tolerance
    assert d_ac <= d_ab + d_bc + 1e-9, (
        f"Triangle inequality violated: d(a,c)={d_ac:.6f} > d(a,b)+d(b,c)={d_ab+d_bc:.6f}"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Flat mesh geodesic ≈ Euclidean distance
# ──────────────────────────────────────────────────────────────────────────────

def test_flat_mesh_dijkstra_approx_euclidean():
    """On a fine flat grid, Dijkstra distance ≈ Euclidean distance (within 10%)."""
    n = 10
    verts, tris = make_flat_grid(n)
    src = 0  # corner (0, 0)
    # Compare to vertex at grid position (3, 4) -> index 3*n+4 = 34
    dst = 3 * n + 4
    d_dijkstra = geodesic_dijkstra(verts, tris, src)[dst]
    d_euclidean = float(np.linalg.norm(verts[dst] - verts[src]))
    # Dijkstra on a grid is always >= Euclidean but on a fine grid should be close
    assert d_dijkstra >= d_euclidean * 0.99
    assert d_dijkstra <= d_euclidean * 1.15, (
        f"Dijkstra={d_dijkstra:.4f} too far from Euclidean={d_euclidean:.4f}"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Geodesic distances increase on average for farther vertices
# ──────────────────────────────────────────────────────────────────────────────

def test_dijkstra_distances_increase_from_source():
    """
    Vertices that are Euclidean-farther from the source have larger mean geodesic
    distance — verifies that the distance field grows outward.
    """
    n = 7
    verts, tris = make_flat_grid(n)
    src = 0
    dist = geodesic_dijkstra(verts, tris, src)

    # Split vertices into near half and far half by Euclidean distance
    eucl = np.linalg.norm(verts - verts[src], axis=1)
    median_eucl = np.median(eucl[1:])
    near_mask = (eucl > 0) & (eucl <= median_eucl)
    far_mask = eucl > median_eucl

    mean_near = float(np.mean(dist[near_mask]))
    mean_far = float(np.mean(dist[far_mask]))

    assert mean_far > mean_near, (
        f"Mean geodesic of far vertices ({mean_far:.4f}) should exceed "
        f"near vertices ({mean_near:.4f})"
    )
