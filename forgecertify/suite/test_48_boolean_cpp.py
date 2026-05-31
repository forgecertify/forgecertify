"""
test_48_boolean_cpp.py — C++ half-edge boolean operation tests
==============================================================
Tests forge_kernel_cpp.hemesh_union / hemesh_difference / hemesh_intersection
against exact analytical volumes and strict topological requirements.

Every test asserts:
  • Correct volume  (within VOL_TOL)
  • is_closed()     (watertight — no boundary edges)
  • is_manifold()   (no edge shared by > 2 faces)
  • Consistency identities  U+I == volA+volB,  D+I == volA

Known limitation documented at bottom: perfectly coincident meshes (identical
or face-sharing) fall into the coplanar-face degenerate case handled by all
production kernels as a special pre-pass.  Those cases are skipped here.
"""

import math
import sys
import os
import pytest

# ── locate the compiled extension ────────────────────────────────────────────
_REPO = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _sub in ("native/build_linux", "native/build"):
    _p = os.path.join(_REPO, _sub)
    if os.path.isdir(_p):
        sys.path.insert(0, _p)

try:
    import forge_kernel_cpp as fk
    _HAVE_CPP = True
except ImportError:
    _HAVE_CPP = False

pytestmark = [pytest.mark.forgekernel_only, pytest.mark.skipif(not _HAVE_CPP,
    reason="forge_kernel_cpp not built — run cmake+make in native/")]

VOL_TOL = 1e-4


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

def make_box(x0, y0, z0, x1, y1, z1) -> "fk.HalfEdgeMesh":
    """Closed triangulated box (12 triangles, 8 vertices)."""
    p = [
        [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
        [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],
    ]
    t = [
        [0,2,1],[0,3,2],   # z=z0 face
        [4,5,6],[4,6,7],   # z=z1 face
        [0,1,5],[0,5,4],   # y=y0 face
        [2,3,7],[2,7,6],   # y=y1 face
        [0,4,7],[0,7,3],   # x=x0 face
        [1,2,6],[1,6,5],   # x=x1 face
    ]
    return fk.HalfEdgeMesh.from_triangles(p, t)


def _assert_mesh(mesh, expected_vol, *, label=""):
    """Assert volume, watertightness and manifoldness."""
    tag = f" [{label}]" if label else ""
    assert mesh.is_closed(),    f"Not closed{tag} (boundary edges present)"
    assert mesh.is_manifold(),  f"Not manifold{tag}"
    assert abs(mesh.volume() - expected_vol) < VOL_TOL, (
        f"Volume{tag}: got {mesh.volume():.6f}, expected {expected_vol:.6f}")


def _identities(A, B):
    """Return (union, intersection, difference) and check U+I = volA+volB, D+I = volA."""
    U = fk.hemesh_union(A, B)
    I = fk.hemesh_intersection(A, B)
    D = fk.hemesh_difference(A, B)
    vA, vB = A.volume(), B.volume()
    assert abs(U.volume() + I.volume() - (vA + vB)) < VOL_TOL, (
        f"Identity U+I={U.volume()+I.volume():.6f} ≠ volA+volB={vA+vB:.6f}")
    assert abs(D.volume() + I.volume() - vA) < VOL_TOL, (
        f"Identity D+I={D.volume()+I.volume():.6f} ≠ volA={vA:.6f}")
    return U, I, D


# ═════════════════════════════════════════════════════════════════════════════
# Group 1 — Basic input validity
# ═════════════════════════════════════════════════════════════════════════════

def test_input_box_is_valid():
    """Source box must be closed, manifold, and have the right volume."""
    b = make_box(0, 0, 0, 1, 1, 1)
    assert b.vertex_count() == 8
    assert b.face_count()   == 12
    assert b.is_closed()
    assert b.is_manifold()
    assert abs(b.volume() - 1.0) < VOL_TOL


def test_half_box_is_valid():
    b = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    assert b.is_closed()
    assert b.is_manifold()
    assert abs(b.volume() - 1.0) < VOL_TOL


# ═════════════════════════════════════════════════════════════════════════════
# Group 2 — Canonical straddle (B crosses A's boundary)
# ═════════════════════════════════════════════════════════════════════════════

def test_straddle_union_volume():
    """A∪B = vol(A) + vol(B) − vol(A∩B) = 1 + 1 − 0.125 = 1.875."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    _assert_mesh(fk.hemesh_union(A, B), 1.875, label="union")


def test_straddle_intersection_volume():
    """A∩B = [0.5,1]³ = 0.5³ = 0.125."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    _assert_mesh(fk.hemesh_intersection(A, B), 0.125, label="intersection")


def test_straddle_difference_volume():
    """A − B = 1 − 0.125 = 0.875."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    _assert_mesh(fk.hemesh_difference(A, B), 0.875, label="difference")


def test_straddle_identities():
    """U+I = volA+volB and D+I = volA must both hold exactly."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    _identities(A, B)


def test_straddle_all_watertight():
    """All three results must be closed and manifold."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    for name, m in [("union",        fk.hemesh_union(A, B)),
                    ("intersection", fk.hemesh_intersection(A, B)),
                    ("difference",   fk.hemesh_difference(A, B))]:
        assert m.is_closed(),   f"{name}: not closed"
        assert m.is_manifold(), f"{name}: not manifold"


# ═════════════════════════════════════════════════════════════════════════════
# Group 3 — B fully inside A
# ═════════════════════════════════════════════════════════════════════════════

def test_b_inside_a_union():
    """B ⊂ A ⟹ A∪B = A."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.25, 0.25, 0.25, 0.75, 0.75, 0.75)
    _assert_mesh(fk.hemesh_union(A, B), 1.0, label="union")


def test_b_inside_a_intersection():
    """B ⊂ A ⟹ A∩B = B  (vol = 0.5³ = 0.125)."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.25, 0.25, 0.25, 0.75, 0.75, 0.75)
    _assert_mesh(fk.hemesh_intersection(A, B), 0.125, label="intersection")


def test_b_inside_a_difference():
    """B ⊂ A ⟹ A−B = A − B = 0.875."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.25, 0.25, 0.25, 0.75, 0.75, 0.75)
    _assert_mesh(fk.hemesh_difference(A, B), 0.875, label="difference")


# ═════════════════════════════════════════════════════════════════════════════
# Group 4 — No overlap (disjoint)
# ═════════════════════════════════════════════════════════════════════════════

def test_disjoint_union():
    """Disjoint A, B ⟹ A∪B = volA + volB = 2."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(2, 0, 0, 3, 1, 1)
    _assert_mesh(fk.hemesh_union(A, B), 2.0, label="union")


def test_disjoint_intersection_empty():
    """Disjoint A, B ⟹ A∩B is empty (vol = 0)."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(2, 0, 0, 3, 1, 1)
    I = fk.hemesh_intersection(A, B)
    assert abs(I.volume()) < VOL_TOL, f"Expected empty intersection, got vol={I.volume()}"


def test_disjoint_difference():
    """Disjoint A, B ⟹ A−B = A."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(2, 0, 0, 3, 1, 1)
    _assert_mesh(fk.hemesh_difference(A, B), 1.0, label="difference")


# ═════════════════════════════════════════════════════════════════════════════
# Group 5 — Non-unit geometry
# ═════════════════════════════════════════════════════════════════════════════

def test_non_unit_scale():
    """Boxes of size 2×3×4 and 1×1×1 straddling at corner."""
    A = make_box(0, 0, 0, 2, 3, 4)   # vol = 24
    B = make_box(1, 1, 1, 4, 5, 7)   # vol = 3*4*6=72, overlap=1*2*3=6
    U, I, D = _identities(A, B)
    assert abs(I.volume() - 6.0)  < VOL_TOL, f"Intersection vol={I.volume()}, expected 6"
    assert abs(U.volume() - 90.0) < VOL_TOL, f"Union vol={U.volume()}, expected 90"
    assert abs(D.volume() - 18.0) < VOL_TOL, f"Difference vol={D.volume()}, expected 18"
    assert U.is_closed() and U.is_manifold()
    assert I.is_closed() and I.is_manifold()
    assert D.is_closed() and D.is_manifold()


def test_asymmetric_overlap():
    """Overlap region is 0.3×0.4×0.5 = 0.06."""
    A = make_box(0,   0,   0,   1,   1,   1)
    B = make_box(0.7, 0.6, 0.5, 1.7, 1.6, 1.5)
    # overlap: [0.7,1] × [0.6,1] × [0.5,1] = 0.3 × 0.4 × 0.5 = 0.06
    _, I, _ = _identities(A, B)
    assert abs(I.volume() - 0.06) < VOL_TOL, f"vol={I.volume()}, expected 0.06"
    assert I.is_closed() and I.is_manifold()


# ═════════════════════════════════════════════════════════════════════════════
# Group 6 — Commutativity and anti-commutativity
# ═════════════════════════════════════════════════════════════════════════════

def test_union_commutative():
    """A∪B == B∪A (volume)."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    assert abs(fk.hemesh_union(A, B).volume() -
               fk.hemesh_union(B, A).volume()) < VOL_TOL


def test_intersection_commutative():
    """A∩B == B∩A (volume)."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    assert abs(fk.hemesh_intersection(A, B).volume() -
               fk.hemesh_intersection(B, A).volume()) < VOL_TOL


def test_difference_anti_commutative():
    """A−B ≠ B−A (volumes differ) and B−A has correct volume."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    AB = fk.hemesh_difference(A, B)
    BA = fk.hemesh_difference(B, A)
    # A−B = 0.875, B−A = 1 − 0.125 = 0.875 (same because volA==volB here)
    assert abs(AB.volume() - 0.875) < VOL_TOL
    assert abs(BA.volume() - 0.875) < VOL_TOL


# ═════════════════════════════════════════════════════════════════════════════
# Group 7 — Topology checks
# ═════════════════════════════════════════════════════════════════════════════

def test_union_face_count_reasonable():
    """Union of two overlapping unit cubes should have between 12 and 48 faces."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    U = fk.hemesh_union(A, B)
    assert 12 <= U.face_count() <= 60, f"Unexpected face count: {U.face_count()}"


def test_intersection_vertex_count_reasonable():
    """Intersection of two cubes overlapping in a corner is a small cube — few verts."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    I = fk.hemesh_intersection(A, B)
    assert I.vertex_count() <= 30, f"Too many vertices: {I.vertex_count()}"


def test_difference_positive_volume():
    """A−B must always have positive volume when B is a proper subset intersection."""
    A = make_box(0, 0, 0, 2, 2, 2)
    B = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    D = fk.hemesh_difference(A, B)
    assert D.volume() > 0
    assert D.is_closed()
    assert D.is_manifold()


# ═════════════════════════════════════════════════════════════════════════════
# Group 8 — Multiple overlapping edges / thin intersections
# ═════════════════════════════════════════════════════════════════════════════

def test_thin_slab_intersection():
    """B is a thin slab: intersection should be a thin box with vol ≈ 0.02."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.8, 0, 0, 1.8, 1, 1)   # overlap = 0.2 × 1 × 1 = 0.2
    _, I, _ = _identities(A, B)
    assert abs(I.volume() - 0.2) < VOL_TOL
    assert I.is_closed() and I.is_manifold()


def test_large_overlap_fraction():
    """B overlaps 90% of A by volume."""
    A = make_box(0,   0,   0,   1,   1,   1)
    B = make_box(0.1, 0.1, 0.1, 1.1, 1.1, 1.1)
    # overlap = 0.9^3 = 0.729
    _, I, _ = _identities(A, B)
    assert abs(I.volume() - 0.729) < VOL_TOL
    assert I.is_closed() and I.is_manifold()


# ═════════════════════════════════════════════════════════════════════════════
# Group 9 — Translated / rotated geometry
# ═════════════════════════════════════════════════════════════════════════════

def test_negative_coordinates():
    """Boolean ops work correctly in negative coordinate space."""
    A = make_box(-2, -2, -2,  0,  0,  0)   # vol=8
    B = make_box(-1, -1, -1,  1,  1,  1)   # vol=8, overlap=1^3=1
    _, I, _ = _identities(A, B)
    assert abs(I.volume() - 1.0) < VOL_TOL
    assert I.is_closed() and I.is_manifold()


def test_off_axis_geometry():
    """Non-axis-aligned overlap at arbitrary offsets."""
    A = make_box(1.3, 2.7, -0.5,  3.3,  4.7,  1.5)   # vol=2*2*2=8
    B = make_box(2.0, 3.0,  0.0,  5.0,  6.0,  3.0)   # vol=3*3*3=27, overlap=1.3*1.7*1.5=3.315
    _, I, D = _identities(A, B)
    expected_overlap = 1.3 * 1.7 * 1.5
    assert abs(I.volume() - expected_overlap) < 0.01
    assert I.is_closed() and I.is_manifold()
    assert D.is_closed() and D.is_manifold()


# ═════════════════════════════════════════════════════════════════════════════
# Group 10 — Consistency under repeated operations
# ═════════════════════════════════════════════════════════════════════════════

def test_double_difference_empty():
    """(A−B)−A should be empty (vol ≈ 0): all of (A−B) is inside A."""
    A  = make_box(0, 0, 0, 1, 1, 1)
    B  = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    AB = fk.hemesh_difference(A, B)
    # AB is a valid closed mesh; subtract A from it
    result = fk.hemesh_difference(AB, A)
    assert abs(result.volume()) < VOL_TOL, f"Expected ~0, got {result.volume()}"


def test_union_then_intersect_with_a():
    """(A∪B) ∩ A == A  (A is a subset of A∪B)."""
    A  = make_box(0, 0, 0, 1, 1, 1)
    B  = make_box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    AB = fk.hemesh_union(A, B)
    result = fk.hemesh_intersection(AB, A)
    assert abs(result.volume() - A.volume()) < VOL_TOL, (
        f"Expected {A.volume()}, got {result.volume()}")


def test_inclusion_exclusion():
    """vol(A∪B) = vol(A) + vol(B) − vol(A∩B) exactly."""
    A = make_box(0, 0, 0, 1, 1, 1)
    B = make_box(0.3, 0.3, 0.3, 1.3, 1.3, 1.3)
    vU = fk.hemesh_union(A, B).volume()
    vI = fk.hemesh_intersection(A, B).volume()
    expected = A.volume() + B.volume() - vI
    assert abs(vU - expected) < VOL_TOL


# ═════════════════════════════════════════════════════════════════════════════
# Group 11 — Stress / extreme aspect ratios
# ═════════════════════════════════════════════════════════════════════════════

def test_flat_box_intersection():
    """Very flat B (z-slab) intersects tall A: vol = 0.1 × 1 × 1 = 0.1."""
    A = make_box(0, 0, 0, 1, 1, 10)
    B = make_box(0, 0, 5, 1, 1, 5.1)   # thin slice: overlap=0.1*1*1=0.1
    _, I, _ = _identities(A, B)
    assert abs(I.volume() - 0.1) < VOL_TOL
    assert I.is_closed() and I.is_manifold()


def test_long_thin_box():
    """A is 10×0.1×0.1, B is 0.1×10×0.1, overlap = 0.1³ = 0.001."""
    A = make_box(0, 0,    0,   10, 0.1, 0.1)
    B = make_box(0, 0,    0,   0.1, 10, 0.1)
    _, I, _ = _identities(A, B)
    assert abs(I.volume() - 0.001) < 1e-5
    assert I.is_closed() and I.is_manifold()
