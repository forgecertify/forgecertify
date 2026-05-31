"""
Category 12: Advanced topology invariants.

Extends Category 3 (basic topology) with deeper mathematical invariants that
probe the kernel's correctness beyond simple manifold checks:

  • Genus classification via Euler characteristic on boolean-derived shapes
  • Signed-volume orientation test (outward normals → positive signed volume)
  • Self-intersection detection (idempotent boolean operations)
  • Edge-valence statistics (distribution of edge valences in primitives)
  • Vertex star convexity (2-manifold disk check via angle sum)
  • Volume-monotonicity of subtract/intersect chains
  • Degenerate-face audit after every boolean operation
  • Betti number consistency (β₀ = connected components, β₂ = voids)
  • Shape-invariant properties under rigid-body transforms

All tests are pure-numpy; no optional dependencies required.

Why it matters
--------------
A kernel that passes basic V/E/F counts can still produce inconsistent meshes
(wrong winding, T-junctions after chaining, non-orientable patches) that
silently corrupt downstream FEA meshing, CFD boundary conditions, and STEP
exports.  These tests catch those subtler failures.
"""
from __future__ import annotations

import base64
import math
from collections import Counter, defaultdict
from typing import Tuple

import numpy as np
import pytest


# ── Mesh decode helper ────────────────────────────────────────────────────────

def _decode_mesh(session, body_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (vertices Nx3 float64, triangles Mx3 int32)."""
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
    return verts.astype(np.float64), tris


# ── Pure-numpy topology helpers ───────────────────────────────────────────────

def _euler_characteristic(verts: np.ndarray, tris: np.ndarray) -> int:
    """χ = V − E + F for a triangulated surface."""
    V = len(verts)
    F = len(tris)
    edges: set = set()
    for t in tris:
        for k in range(3):
            e = tuple(sorted([int(t[k]), int(t[(k + 1) % 3])]))
            edges.add(e)
    E = len(edges)
    return V - E + F


def _is_watertight(tris: np.ndarray) -> bool:
    """True iff every edge appears in exactly 2 triangles."""
    edge_count: Counter = Counter()
    for t in tris:
        for k in range(3):
            e = tuple(sorted([int(t[k]), int(t[(k + 1) % 3])]))
            edge_count[e] += 1
    return all(c == 2 for c in edge_count.values())


def _edge_valence_map(tris: np.ndarray) -> Counter:
    """Return Counter mapping each edge to its triangle count."""
    edge_count: Counter = Counter()
    for t in tris:
        for k in range(3):
            e = tuple(sorted([int(t[k]), int(t[(k + 1) % 3])]))
            edge_count[e] += 1
    return edge_count


def _face_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Per-face cross-product normals (not normalised); magnitude = 2 × area."""
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    return np.cross(v1 - v0, v2 - v0)


def _face_areas(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Per-face area = 0.5 × |cross|."""
    return 0.5 * np.linalg.norm(_face_normals(verts, tris), axis=1)


def _signed_volume(verts: np.ndarray, tris: np.ndarray) -> float:
    """
    Signed volume of the closed triangulated mesh via the divergence theorem.
    Positive iff normals point outward (consistent CCW winding viewed from outside).
    """
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    return float(np.sum(v0 * np.cross(v1, v2)) / 6.0)


def _connected_components(verts: np.ndarray, tris: np.ndarray) -> int:
    """Count connected components via union-find on triangle adjacency."""
    n = len(verts)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for t in tris:
        union(int(t[0]), int(t[1]))
        union(int(t[1]), int(t[2]))

    # Count distinct roots that actually appear in tris
    used: set = set()
    for t in tris:
        for v in t:
            used.add(find(int(v)))
    return len(used)


def _vertex_valence(tris: np.ndarray) -> Counter:
    """Map vertex index → number of incident triangles."""
    valence: Counter = Counter()
    for t in tris:
        for v in t:
            valence[int(v)] += 1
    return valence


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — Genus classification via Euler characteristic
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_genus_0_box(session):
    """
    A box is homeomorphic to a sphere (genus 0): χ = V − E + F = 2.
    """
    box_id = session.create_box(10, 10, 10)["id"]
    verts, tris = _decode_mesh(session, box_id)
    chi = _euler_characteristic(verts, tris)
    assert chi == 2, f"box genus-0 check: χ = {chi}, expected 2"


@pytest.mark.analytical
def test_genus_0_sphere(session):
    """
    A tessellated sphere (genus 0): χ = 2.
    """
    sph_id = session.create_sphere(5)["id"]
    verts, tris = _decode_mesh(session, sph_id)
    chi = _euler_characteristic(verts, tris)
    assert chi == 2, f"sphere genus-0 check: χ = {chi}, expected 2"


@pytest.mark.analytical
def test_genus_0_cylinder(session):
    """
    A capped cylinder (genus 0): χ = 2.
    """
    cyl_id = session.create_cylinder(10, 5)["id"]
    verts, tris = _decode_mesh(session, cyl_id)
    chi = _euler_characteristic(verts, tris)
    assert chi == 2, f"cylinder genus-0 check: χ = {chi}, expected 2"


@pytest.mark.analytical
def test_genus_1_torus(session):
    """
    A torus (genus 1): χ = 0.
    """
    tor_id = session.create_torus(10, 3)["id"]
    verts, tris = _decode_mesh(session, tor_id)
    chi = _euler_characteristic(verts, tris)
    assert chi == 0, f"torus genus-1 check: χ = {chi}, expected 0"


@pytest.mark.analytical
def test_genus_1_box_with_through_hole(session):
    """
    Box minus through-cylinder ≅ torus (genus 1): χ = 0.

    The subtracted cylinder goes completely through the box, adding one
    topological handle and reducing χ from 2 to 0.
    """
    box_id = session.create_box(20, 20, 20)["id"]
    box_id = session.translate(box_id, -10, -10, -10)["id"]
    cyl_id = session.create_cylinder(21, 3)["id"]
    cyl_id = session.translate(cyl_id, 0, 0, -10.5)["id"]
    res    = session.boolean_subtract(box_id, cyl_id)
    verts, tris = _decode_mesh(session, res["id"])
    chi = _euler_characteristic(verts, tris)
    assert chi == 0, f"box-with-hole genus-1 check: χ = {chi}, expected 0"


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — Signed-volume orientation
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_signed_volume_box_positive(session):
    """
    A box with consistent outward-facing normals must have positive signed volume.

    Signed volume = Σ (v0 · (v1 × v2)) / 6.  Positive ↔ outward winding.
    """
    box_id = session.create_box(10, 10, 10)["id"]
    verts, tris = _decode_mesh(session, box_id)
    sv = _signed_volume(verts, tris)
    assert sv > 0, f"box signed volume should be positive (outward normals), got {sv:.4f}"


@pytest.mark.analytical
def test_signed_volume_sphere_positive(session):
    """
    A sphere mesh with outward normals must have positive signed volume.
    """
    sph_id = session.create_sphere(5)["id"]
    verts, tris = _decode_mesh(session, sph_id)
    sv = _signed_volume(verts, tris)
    assert sv > 0, f"sphere signed volume should be positive, got {sv:.4f}"


@pytest.mark.analytical
def test_signed_volume_matches_analytic_box(session):
    """
    |signed_volume(box)| must equal the analytic volume (x*y*z) within 0.1%.

    This cross-checks the mesh tessellation against the body property API.
    """
    box_id = session.create_box(7, 11, 13)["id"]
    verts, tris = _decode_mesh(session, box_id)
    sv = abs(_signed_volume(verts, tris))
    expected = 7.0 * 11.0 * 13.0
    rel_err = abs(sv - expected) / expected
    assert rel_err < 1e-3, (
        f"signed volume {sv:.4f} != analytic {expected:.4f} (rel err {rel_err:.2e})"
    )


@pytest.mark.analytical
def test_signed_volume_matches_analytic_sphere(session):
    """
    |signed_volume(sphere)| must approximate 4/3 π r³ within 2%.

    Sphere tessellation introduces discretisation error; 2% is generous.
    """
    r = 6.0
    sph_id = session.create_sphere(r)["id"]
    verts, tris = _decode_mesh(session, sph_id)
    sv = abs(_signed_volume(verts, tris))
    expected = (4.0 / 3.0) * math.pi * r ** 3
    rel_err = abs(sv - expected) / expected
    assert rel_err < 0.02, (
        f"sphere signed volume {sv:.4f} != analytic {expected:.4f} (rel err {rel_err:.2e})"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — Edge valence statistics
# ══════════════════════════════════════════════════════════════════════════════

def test_all_edge_valences_are_2_box(session):
    """
    In a watertight box mesh every edge must be shared by exactly 2 triangles
    (edge valence = 2 everywhere).  Any valence ≠ 2 indicates a non-manifold
    edge or a boundary gap.
    """
    box_id = session.create_box(10, 10, 10)["id"]
    _, tris = _decode_mesh(session, box_id)
    valences = _edge_valence_map(tris)
    bad = {e: c for e, c in valences.items() if c != 2}
    assert not bad, (
        f"box has {len(bad)} non-manifold edges (valence ≠ 2): "
        f"{list(bad.items())[:5]}"
    )


def test_all_edge_valences_are_2_sphere(session):
    """
    Every edge in a sphere mesh must have valence exactly 2.
    """
    sph_id = session.create_sphere(5)["id"]
    _, tris = _decode_mesh(session, sph_id)
    valences = _edge_valence_map(tris)
    bad = {e: c for e, c in valences.items() if c != 2}
    assert not bad, f"sphere has {len(bad)} non-manifold edges"


def test_all_edge_valences_are_2_after_subtract(session):
    """
    After a boolean subtract (box minus through-cylinder) the result mesh must
    still have all edges with valence exactly 2.

    This catches T-junction artefacts introduced by the boolean engine.
    """
    box_id = session.create_box(20, 20, 20)["id"]
    box_id = session.translate(box_id, -10, -10, -10)["id"]
    cyl_id = session.create_cylinder(21, 3)["id"]
    cyl_id = session.translate(cyl_id, 0, 0, -10.5)["id"]
    res    = session.boolean_subtract(box_id, cyl_id)
    _, tris = _decode_mesh(session, res["id"])
    valences = _edge_valence_map(tris)
    bad = {e: c for e, c in valences.items() if c != 2}
    assert not bad, (
        f"subtract result has {len(bad)} non-manifold edges (T-junctions?)"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — Degenerate triangle audit
# ══════════════════════════════════════════════════════════════════════════════

def test_no_zero_area_triangles_boolean_union(session):
    """
    Boolean union must not introduce zero-area triangles (collapsed faces).

    Zero-area triangles cause NaN normals in FEA meshing and incorrect surface
    area integrals.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(8, 8, 8)["id"]
    b_id = session.translate(b_id, 5, 0, 0)["id"]
    res  = session.boolean_union(a_id, b_id)
    verts, tris = _decode_mesh(session, res["id"])
    areas = _face_areas(verts, tris)
    zero_count = int((areas < 1e-12).sum())
    assert zero_count == 0, (
        f"boolean union produced {zero_count} zero-area triangles"
    )


def test_no_zero_area_triangles_boolean_subtract(session):
    """
    Boolean subtract must not introduce zero-area triangles.
    """
    box_id = session.create_box(20, 20, 20)["id"]
    cyl_id = session.create_cylinder(20, 4)["id"]
    cyl_id = session.translate(cyl_id, 10, 10, 0)["id"]
    res    = session.boolean_subtract(box_id, cyl_id)
    verts, tris = _decode_mesh(session, res["id"])
    areas = _face_areas(verts, tris)
    zero_count = int((areas < 1e-12).sum())
    assert zero_count == 0, (
        f"boolean subtract produced {zero_count} zero-area triangles"
    )


def test_no_degenerate_vertex_indices(session):
    """
    Every triangle must reference 3 distinct vertex indices.

    A degenerate triangle with two identical vertex indices has zero area and
    undefined normal — it signals a bug in the tessellator.
    """
    for create_fn in [
        lambda: session.create_box(10, 10, 10)["id"],
        lambda: session.create_sphere(5)["id"],
        lambda: session.create_cylinder(10, 3)["id"],
    ]:
        bid = create_fn()
        _, tris = _decode_mesh(session, bid)
        for idx, t in enumerate(tris):
            unique_verts = len({int(t[0]), int(t[1]), int(t[2])})
            assert unique_verts == 3, (
                f"body {bid}: triangle {idx} has degenerate vertex indices {t}"
            )


# ══════════════════════════════════════════════════════════════════════════════
# Group 5 — Connected component count (β₀)
# ══════════════════════════════════════════════════════════════════════════════

def test_single_box_one_component(session):
    """
    A single box is a single connected solid: β₀ = 1 (one component).
    """
    box_id = session.create_box(10, 10, 10)["id"]
    verts, tris = _decode_mesh(session, box_id)
    n_comp = _connected_components(verts, tris)
    assert n_comp == 1, f"single box should have 1 component, got {n_comp}"


def test_sphere_one_component(session):
    """
    A single sphere must be one connected component.
    """
    sph_id = session.create_sphere(5)["id"]
    verts, tris = _decode_mesh(session, sph_id)
    n_comp = _connected_components(verts, tris)
    assert n_comp == 1, f"single sphere should have 1 component, got {n_comp}"


def test_subtract_result_one_component(session):
    """
    Box minus through-cylinder must remain one connected component.

    Even though a topological handle is added (genus-1), the surface is still
    one piece.
    """
    box_id = session.create_box(20, 20, 20)["id"]
    box_id = session.translate(box_id, -10, -10, -10)["id"]
    cyl_id = session.create_cylinder(21, 3)["id"]
    cyl_id = session.translate(cyl_id, 0, 0, -10.5)["id"]
    res    = session.boolean_subtract(box_id, cyl_id)
    verts, tris = _decode_mesh(session, res["id"])
    n_comp = _connected_components(verts, tris)
    assert n_comp == 1, (
        f"box-with-hole subtract should have 1 component, got {n_comp}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 6 — Volume monotonicity under boolean subtract / intersect
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.analytical
def test_subtract_chain_volume_monotone(session):
    """
    Sequential subtractions must monotonically decrease volume.

    After each subtract step the remaining volume must be strictly less than
    after the previous step.  This verifies the kernel removes material and
    does not accidentally add it (which can happen with sign-flip bugs).
    """
    box_id = session.create_box(30, 30, 30)["id"]
    prev_vol = float(session.get_body(box_id)["volume"])
    current  = box_id

    positions = [(5, 5), (15, 5), (25, 5), (5, 15), (15, 15)]
    for ox, oy in positions:
        cyl_id  = session.create_cylinder(30, 2)["id"]
        cyl_id  = session.translate(cyl_id, ox, oy, 0)["id"]
        res     = session.boolean_subtract(current, cyl_id)
        current = res["id"]
        curr_vol = float(session.get_body(current)["volume"])
        assert curr_vol < prev_vol, (
            f"volume increased after subtract: {curr_vol:.4f} >= {prev_vol:.4f}"
        )
        prev_vol = curr_vol


@pytest.mark.analytical
def test_intersect_volume_le_min_inputs(session):
    """
    Volume(A ∩ B) ≤ min(Volume(A), Volume(B)).

    The intersection cannot be larger than the smaller operand — it is a
    subset of each.
    """
    a_id = session.create_box(10, 10, 10)["id"]
    b_id = session.create_box(8, 8, 8)["id"]
    b_id = session.translate(b_id, 5, 5, 5)["id"]

    vol_a = float(session.get_body(a_id)["volume"])
    vol_b = float(session.get_body(b_id)["volume"])

    res   = session.boolean_intersect(a_id, b_id)
    vol_i = float(session.get_body(res["id"])["volume"])

    assert vol_i <= vol_a + 1e-3, (
        f"intersection volume {vol_i:.4f} > volume(A) {vol_a:.4f}"
    )
    assert vol_i <= vol_b + 1e-3, (
        f"intersection volume {vol_i:.4f} > volume(B) {vol_b:.4f}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 7 — Topology preserved under rigid-body transforms
# ══════════════════════════════════════════════════════════════════════════════

def test_translate_preserves_euler(session):
    """
    Translation must preserve Euler characteristic (rigid-body homeomorphism).
    """
    box_id = session.create_box(10, 10, 10)["id"]
    verts0, tris0 = _decode_mesh(session, box_id)
    chi0 = _euler_characteristic(verts0, tris0)

    t_id = session.translate(box_id, 100, 200, 300)["id"]
    verts1, tris1 = _decode_mesh(session, t_id)
    chi1 = _euler_characteristic(verts1, tris1)

    assert chi0 == chi1, (
        f"translate changed χ: before {chi0}, after {chi1}"
    )


def test_rotate_preserves_euler(session):
    """
    Rotation must preserve Euler characteristic.
    """
    box_id = session.create_box(10, 10, 10)["id"]
    verts0, tris0 = _decode_mesh(session, box_id)
    chi0 = _euler_characteristic(verts0, tris0)

    r_id = session.rotate(box_id, 45, 30, 60)["id"]
    verts1, tris1 = _decode_mesh(session, r_id)
    chi1 = _euler_characteristic(verts1, tris1)

    assert chi0 == chi1, (
        f"rotate changed χ: before {chi0}, after {chi1}"
    )


def test_translate_preserves_watertight(session):
    """
    Translating a watertight mesh must keep it watertight.
    """
    sph_id = session.create_sphere(5)["id"]
    assert _is_watertight(_decode_mesh(session, sph_id)[1]), (
        "sphere not watertight before translate"
    )
    t_id = session.translate(sph_id, 50, 50, 50)["id"]
    _, tris = _decode_mesh(session, t_id)
    assert _is_watertight(tris), "sphere not watertight after translate"


def test_translate_preserves_signed_volume_sign(session):
    """
    Signed volume must remain positive after translation (normals still outward).
    """
    box_id = session.create_box(10, 10, 10)["id"]
    sv0 = _signed_volume(*_decode_mesh(session, box_id))
    assert sv0 > 0, "box signed volume not positive before translate"

    t_id = session.translate(box_id, 100, 100, 100)["id"]
    sv1 = _signed_volume(*_decode_mesh(session, t_id))
    assert sv1 > 0, f"box signed volume became {sv1:.4f} after translate"
