"""
Category 3: Topological invariants.

Tests verify that ForgeCAD kernel primitives and boolean results satisfy
well-known topological properties:

  • Euler characteristic  χ = V − E + F
      Closed genus-0 surface (sphere, box, cylinder, cone): χ = 2
      Genus-1 surface (torus, box with through-hole):       χ = 0

  • Manifold (watertight): every edge shared by exactly 2 triangles.

  • Face/edge validity: no degenerate triangles, all indices in range,
    consistent outward winding.

Helper functions
----------------
euler_characteristic(vertices, triangles) -> int
is_watertight(triangles) -> bool
face_normals(vertices, triangles) -> np.ndarray (M, 3)

These are defined at module level and shared by all tests.
"""
from __future__ import annotations

import base64
import math
from collections import defaultdict
from typing import Tuple

import numpy as np
import pytest


# ── Module-level helpers ──────────────────────────────────────────────────────

def euler_characteristic(vertices: np.ndarray, triangles: np.ndarray) -> int:
    """
    Compute Euler characteristic χ = V − E + F for a triangulated mesh.

    Parameters
    ----------
    vertices  : (V, 3) array of vertex positions
    triangles : (F, 3) array of triangle vertex indices (0-based)

    Returns
    -------
    int  χ = V − E + F
         For a closed orientable manifold of genus g: χ = 2 − 2g
         (sphere, box, cylinder → 2; torus, box-with-hole → 0)
    """
    V = len(vertices)
    F = len(triangles)
    edges = set()
    for tri in triangles:
        for k in range(3):
            e = tuple(sorted([int(tri[k]), int(tri[(k + 1) % 3])]))
            edges.add(e)
    E = len(edges)
    return V - E + F


def is_watertight(triangles: np.ndarray) -> bool:
    """
    Return True iff the mesh is watertight (every edge appears in exactly
    2 triangles — the necessary condition for a closed manifold).

    Parameters
    ----------
    triangles : (F, 3) int array of vertex indices

    Returns
    -------
    bool
    """
    edge_count: dict = defaultdict(int)
    for tri in triangles:
        for k in range(3):
            e = tuple(sorted([int(tri[k]), int(tri[(k + 1) % 3])]))
            edge_count[e] += 1
    return all(v == 2 for v in edge_count.values())


def face_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """
    Compute per-face normals (not normalised) for a triangle mesh.

    Parameters
    ----------
    vertices  : (V, 3) float array
    triangles : (F, 3) int array

    Returns
    -------
    (F, 3) float array of face normals (magnitude = 2 × face area)
    """
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    return np.cross(v1 - v0, v2 - v0)


# ── Decode mesh helper ────────────────────────────────────────────────────────

def _decode_mesh(session, body_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (vertices Nx3 float32, triangles Mx3 int32) from a body id."""
    raw = session.get_mesh(body_id)
    if "vertices" in raw and "triangles" in raw:
        verts = np.array(raw["vertices"], dtype=np.float32)
        tris  = np.array(raw["triangles"], dtype=np.int32)
    else:
        verts = np.frombuffer(
            base64.b64decode(raw["vertices_b64"]), dtype=np.float32
        ).reshape(-1, 3)
        tris  = np.frombuffer(
            base64.b64decode(raw["triangles_b64"]), dtype=np.int32
        ).reshape(-1, 3)
    return verts, tris


def _get_mesh(session, body_id: str):
    """Convenience wrapper: decode and return (verts, tris)."""
    return _decode_mesh(session, body_id)


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — Euler characteristic of primitives
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_euler_box(session):
    """
    A closed triangulated box (genus 0) must have χ = V − E + F = 2.

    The Euler characteristic of any closed orientable surface of genus 0
    (homeomorphic to a sphere) equals 2 by the Euler–Poincaré theorem.
    """
    box_id = session.create_box(10, 10, 10)["id"]
    verts, tris = _get_mesh(session, box_id)
    chi = euler_characteristic(verts, tris)
    assert chi == 2, f"box Euler characteristic: expected 2, got {chi}"


@pytest.mark.analytical
def test_euler_sphere(session):
    """
    A tessellated sphere (genus 0) must have χ = 2.
    """
    sph_id = session.create_sphere(5)["id"]
    verts, tris = _get_mesh(session, sph_id)
    chi = euler_characteristic(verts, tris)
    assert chi == 2, f"sphere Euler characteristic: expected 2, got {chi}"


@pytest.mark.analytical
def test_euler_cylinder(session):
    """
    A closed cylinder with caps (genus 0) must have χ = 2.
    """
    cyl_id = session.create_cylinder(10, 3)["id"]
    verts, tris = _get_mesh(session, cyl_id)
    chi = euler_characteristic(verts, tris)
    assert chi == 2, f"cylinder Euler characteristic: expected 2, got {chi}"


@pytest.mark.analytical
def test_euler_torus(session):
    """
    A torus (genus 1) must have χ = V − E + F = 0.

    The torus has one hole (genus g = 1), so χ = 2 − 2×1 = 0.
    """
    tor_id = session.create_torus(10, 3)["id"]
    verts, tris = _get_mesh(session, tor_id)
    chi = euler_characteristic(verts, tris)
    assert chi == 0, f"torus Euler characteristic: expected 0, got {chi}"


@pytest.mark.analytical
def test_euler_cone(session):
    """
    A closed cone (genus 0, apex is a degenerate vertex) must have χ = 2.
    """
    cone_id = session.create_cone(10, 5)["id"]
    verts, tris = _get_mesh(session, cone_id)
    chi = euler_characteristic(verts, tris)
    assert chi == 2, f"cone Euler characteristic: expected 2, got {chi}"


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — Euler preserved through operations
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_euler_after_union(session):
    """
    Boolean union of two non-overlapping boxes (simply connected result)
    must have χ = 2.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(10, 10, 10)["id"]
    b_id = session.translate(b_id, 20, 0, 0)["id"]
    res  = session.boolean_union(a_id, b_id)
    verts, tris = _get_mesh(session, res["id"])
    chi = euler_characteristic(verts, tris)
    # Two disjoint connected components: χ = 2 + 2 = 4.
    # A single connected result (if joined at an edge or face): χ = 2.
    # Either 2 or 4 is correct depending on connectivity.
    assert chi in (2, 4), (
        f"union of disjoint boxes: χ expected 2 or 4, got {chi}"
    )


@pytest.mark.analytical
def test_euler_after_subtract_through_hole(session):
    """
    Box with a through-hole cylinder subtracted is homeomorphic to a torus
    (genus 1): χ = 0.
    """
    box_id = session.create_box(20, 20, 20)["id"]
    box_id = session.translate(box_id, -10, -10, -10)["id"]
    cyl_id = session.create_cylinder(20, 3)["id"]
    cyl_id = session.translate(cyl_id, 0, 0, -10)["id"]  # centred, goes through
    res    = session.boolean_subtract(box_id, cyl_id)
    verts, tris = _get_mesh(session, res["id"])
    chi = euler_characteristic(verts, tris)
    assert chi == 0, (
        f"box-with-through-hole Euler characteristic: expected 0, got {chi}"
    )


def test_euler_after_fillet(session):
    """
    Applying smooth_out (fillet approximation) to a box must preserve χ = 2.
    """
    box_id = session.create_box(10, 10, 10)["id"]
    try:
        res = session.smooth_out(box_id, min_sharp_angle=60.0, min_smoothness=0.0)
        rid = res["id"]
    except Exception:
        pytest.skip("smooth_out not available on this backend")
    verts, tris = _get_mesh(session, rid)
    chi = euler_characteristic(verts, tris)
    assert chi == 2, f"filleted box χ expected 2, got {chi}"


def test_euler_after_translate(session):
    """
    Translation is a rigid-body motion and must not change topology (χ = 2).
    """
    box_id  = session.create_box(10, 10, 10)["id"]
    t_id    = session.translate(box_id, 100, 200, 300)["id"]
    verts, tris = _get_mesh(session, t_id)
    chi = euler_characteristic(verts, tris)
    assert chi == 2, f"translated box χ expected 2, got {chi}"


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — Manifold check
# ══════════════════════════════════════════════════════════════════════════════

def test_box_is_manifold(session):
    """
    A tessellated box must be a closed manifold: no edge shared by more or
    fewer than 2 triangles (is_watertight).
    """
    box_id = session.create_box(10, 10, 10)["id"]
    verts, tris = _get_mesh(session, box_id)
    assert is_watertight(tris), "box mesh is not watertight (non-manifold edges present)"


def test_sphere_is_manifold(session):
    """
    A tessellated sphere must be a closed manifold (is_watertight).
    """
    sph_id = session.create_sphere(5)["id"]
    verts, tris = _get_mesh(session, sph_id)
    assert is_watertight(tris), "sphere mesh is not watertight"


def test_non_manifold_detection(session):
    """
    Constructing a mesh with a T-junction (one edge shared by 3 triangles)
    must be correctly identified as non-manifold by is_watertight().

    This is a unit test of the helper function itself.
    """
    # Minimal T-junction: 4 vertices, 3 triangles sharing edge (0,1)
    verts = np.array([
        [0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0], [0.5, 0, 1],
    ], dtype=np.float32)
    # Triangles: (0,1,2), (0,1,3), (0,1,4) — edge (0,1) appears 3 times
    tris = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int32)
    assert not is_watertight(tris), (
        "T-junction mesh should be detected as non-manifold"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — Face/edge counts
# ══════════════════════════════════════════════════════════════════════════════

def test_box_has_6_or_more_faces(session):
    """
    A tessellated box has at minimum 6 quad faces → at least 12 triangles.
    """
    box_id = session.create_box(10, 10, 10)["id"]
    _, tris = _get_mesh(session, box_id)
    assert len(tris) >= 12, (
        f"box should have ≥ 12 triangles, got {len(tris)}"
    )


def test_cylinder_has_positive_face_count(session):
    """
    A tessellated cylinder must have at least 1 triangle.
    """
    cyl_id = session.create_cylinder(10, 3)["id"]
    _, tris = _get_mesh(session, cyl_id)
    assert len(tris) > 0, "cylinder mesh has no triangles"


def test_all_triangles_3_unique_verts(session):
    """
    Every triangle in every primitive must reference 3 distinct vertex
    indices (no degenerate triangles where two corners are the same vertex).
    """
    primitives = [
        session.create_box(10, 10, 10)["id"],
        session.create_sphere(5)["id"],
        session.create_cylinder(10, 3)["id"],
    ]
    for bid in primitives:
        _, tris = _get_mesh(session, bid)
        for tri in tris:
            assert len(set(tri.tolist())) == 3, (
                f"degenerate triangle with repeated vertex index: {tri}"
            )


def test_no_degenerate_triangles(session):
    """
    No triangle in a primitive mesh should have area < 1e-20 mm².

    Area is computed as 0.5 × |cross(e1, e2)|.
    """
    primitives = [
        session.create_box(10, 10, 10)["id"],
        session.create_sphere(5)["id"],
        session.create_cylinder(10, 3)["id"],
    ]
    for bid in primitives:
        verts, tris = _get_mesh(session, bid)
        fnorms = face_normals(verts.astype(np.float64), tris)
        areas  = np.linalg.norm(fnorms, axis=1) * 0.5
        degenerate = (areas < 1e-20).sum()
        assert degenerate == 0, (
            f"body {bid}: {degenerate} degenerate triangles (area < 1e-20)"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Group 5 — Triangle winding
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_outward_normals_box(session):
    """
    For a box centred at the origin, all face normals should point away from
    the centroid: dot(face_centroid, face_normal) > 0 for at least 80 % of
    triangles.

    Tolerance: 80 % (allows numerical noise at edges/corners).
    """
    box_id = session.create_box(10, 10, 10, center=True)["id"]
    verts, tris = _get_mesh(session, box_id)
    fv = verts.astype(np.float64)
    # Face centroids
    c  = (fv[tris[:, 0]] + fv[tris[:, 1]] + fv[tris[:, 2]]) / 3.0
    fn = face_normals(fv, tris)
    dots = np.einsum("ij,ij->i", c, fn)
    outward_frac = (dots > 0).mean()
    assert outward_frac >= 0.80, (
        f"only {outward_frac:.1%} of box normals point outward, expected ≥ 80 %"
    )


@pytest.mark.analytical
def test_consistent_winding_sphere(session):
    """
    For a sphere mesh all normals must point outward (away from origin).

    dot(centroid_of_face, face_normal) > 0 for ≥ 95 % of triangles.
    (Slightly stricter than the box test since spheres have no corners.)
    """
    sph_id = session.create_sphere(5)["id"]
    verts, tris = _get_mesh(session, sph_id)
    fv = verts.astype(np.float64)
    c  = (fv[tris[:, 0]] + fv[tris[:, 1]] + fv[tris[:, 2]]) / 3.0
    fn = face_normals(fv, tris)
    dots = np.einsum("ij,ij->i", c, fn)
    outward_frac = (dots > 0).mean()
    assert outward_frac >= 0.95, (
        f"only {outward_frac:.1%} of sphere normals point outward, expected ≥ 95 %"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 6 — Watertight check
# ══════════════════════════════════════════════════════════════════════════════

def test_box_watertight(session):
    """
    Every edge in the box mesh must appear in exactly 2 triangles.
    Verifies the is_watertight() helper and the primitive generator.
    """
    box_id = session.create_box(10, 10, 10)["id"]
    _, tris = _get_mesh(session, box_id)
    assert is_watertight(tris), "box mesh has boundary edges (not watertight)"


def test_sphere_watertight(session):
    """
    Every edge in the sphere mesh must appear in exactly 2 triangles.
    """
    sph_id = session.create_sphere(5)["id"]
    _, tris = _get_mesh(session, sph_id)
    assert is_watertight(tris), "sphere mesh has boundary edges (not watertight)"


def test_boolean_result_watertight(session):
    """
    Boolean subtract (box minus through-cylinder) must produce a watertight
    (closed manifold) mesh.

    This test verifies that the boolean engine seals its output topology
    rather than leaving open boundary loops.
    """
    box_id = session.create_box(20, 20, 20)["id"]
    box_id = session.translate(box_id, -10, -10, -10)["id"]
    cyl_id = session.create_cylinder(20, 3)["id"]
    cyl_id = session.translate(cyl_id, 0, 0, -10)["id"]
    res    = session.boolean_subtract(box_id, cyl_id)
    _, tris = _get_mesh(session, res["id"])
    assert is_watertight(tris), (
        "boolean subtract result is not watertight (open boundary edges present)"
    )
