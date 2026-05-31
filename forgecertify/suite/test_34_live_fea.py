"""
test_34_live_fea.py
Tests for forge_kernel_live_fea.py — real-time Tet4 FEA solver.

Actual FEAResult fields (from source):
    displacements   (V, 3) — surface-vertex displacements
    von_mises       (T,)   — per-tet von Mises stress
    max_displacement float
    max_von_mises    float
    solve_time_ms    float
    stress_colors    Optional[(V, 3)] RGB in [0,1]

run_live_fea signature:
    run_live_fea(verts, tris, E, nu,
                 fixed_face_indices, load_face_indices, force_vector)
    → FEAResult

LiveFEAEngine.rpc_handlers() keys:
    "live_fea.solve", "live_fea.stress_colors"
"""
from __future__ import annotations

import numpy as np
import pytest

from forgecad.kernel.forge_kernel_live_fea import (
    FEAResult,
    LiveFEAEngine,
    _tet4_stiffness,
    _tetrahedralize_simple,
    run_live_fea,
)

pytestmark = [pytest.mark.forgekernel_only]


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_box_mesh():
    """Unit axis-aligned box: 8 verts, 12 surface tris."""
    v = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ],
        dtype=float,
    )
    t = np.array(
        [
            [0, 1, 2], [0, 2, 3],   # bottom  (tris 0,1)
            [4, 5, 6], [4, 6, 7],   # top     (tris 2,3)
            [0, 1, 5], [0, 5, 4],   # front
            [1, 2, 6], [1, 6, 5],   # right
            [2, 3, 7], [2, 7, 6],   # back
            [3, 0, 4], [3, 4, 7],   # left
        ],
        dtype=int,
    )
    return v, t


# ── _tetrahedralize_simple ─────────────────────────────────────────────────────

def test_01_tetrahedralize_tet_count_equals_tri_count():
    """Number of tetrahedra produced must equal number of input triangles."""
    v, t = make_box_mesh()
    tet_v, tets = _tetrahedralize_simple(v, t)
    assert len(tets) == len(t)


def test_02_tetrahedralize_vertex_count_original_plus_one():
    """Returned vertex array has exactly original_verts + 1 entries (centroid appended)."""
    v, t = make_box_mesh()
    tet_v, tets = _tetrahedralize_simple(v, t)
    assert len(tet_v) == len(v) + 1


def test_03_tetrahedralize_each_tet_has_four_nodes():
    """Every tetrahedron must reference exactly 4 node indices."""
    v, t = make_box_mesh()
    _, tets = _tetrahedralize_simple(v, t)
    assert tets.shape[1] == 4


# ── _tet4_stiffness ───────────────────────────────────────────────────────────

def make_unit_tet():
    """Simple non-degenerate tetrahedron."""
    return np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float
    )


def test_04_tet4_stiffness_shape():
    """Element stiffness matrix must be 12×12."""
    K_e = _tet4_stiffness(make_unit_tet(), E=200e3, nu=0.3)
    assert K_e.shape == (12, 12)


def test_05_tet4_stiffness_is_symmetric():
    """Stiffness matrix must be symmetric (K = K^T)."""
    K_e = _tet4_stiffness(make_unit_tet(), E=200e3, nu=0.3)
    np.testing.assert_allclose(K_e, K_e.T, atol=1e-8)


def test_06_tet4_stiffness_diagonal_positive():
    """Diagonal entries of a valid element stiffness matrix must be positive."""
    K_e = _tet4_stiffness(make_unit_tet(), E=200e3, nu=0.3)
    assert np.all(np.diag(K_e) > 0)


# ── run_live_fea — output shapes ──────────────────────────────────────────────

def test_07_fea_result_displacements_shape():
    """displacements must have shape (n_surface_verts, 3)."""
    v, t = make_box_mesh()
    result = run_live_fea(v, t)
    assert result.displacements.shape == (len(v), 3)


def test_08_fea_result_displacements_matches_verts():
    """displacements.shape[0] must equal number of input vertices."""
    v, t = make_box_mesh()
    result = run_live_fea(v, t)
    assert result.displacements.shape[0] == len(v)


def test_09_fea_result_von_mises_shape():
    """von_mises must have shape (n_tets,) = (n_surface_tris,)."""
    v, t = make_box_mesh()
    result = run_live_fea(v, t)
    assert result.von_mises.shape == (len(t),)


def test_10_fea_result_stress_colors_shape():
    """stress_colors, when present, must have shape (n_surface_verts, 3)."""
    v, t = make_box_mesh()
    result = run_live_fea(v, t)
    if result.stress_colors is not None:
        assert result.stress_colors.shape == (len(v), 3)


# ── run_live_fea — physics checks ─────────────────────────────────────────────

def test_11_max_displacement_positive_with_force():
    """Applying a nonzero force must produce positive max displacement."""
    v, t = make_box_mesh()
    result = run_live_fea(v, t, force_vector=np.array([0.0, 0.0, 1.0]))
    assert result.max_displacement > 0.0


def test_12_max_von_mises_positive_with_force():
    """Nonzero force must produce positive max von Mises stress."""
    v, t = make_box_mesh()
    result = run_live_fea(v, t, force_vector=np.array([0.0, 0.0, 1.0]))
    assert result.max_von_mises > 0.0


def test_13_solve_time_ms_positive():
    """solve_time_ms must be strictly positive."""
    v, t = make_box_mesh()
    result = run_live_fea(v, t)
    assert result.solve_time_ms > 0.0


def test_14_n_elements_equals_surface_tris():
    """Number of tets (len(von_mises)) must equal number of input surface triangles."""
    v, t = make_box_mesh()
    result = run_live_fea(v, t)
    assert len(result.von_mises) == len(t)


def test_15_n_nodes_equals_verts_plus_one():
    """
    Internal node count = surface verts + 1 (centroid).
    We verify indirectly: displacements covers exactly the original verts.
    """
    v, t = make_box_mesh()
    result = run_live_fea(v, t)
    # displacements is trimmed to surface verts; the centroid is internal
    assert result.displacements.shape[0] == len(v)


def test_16_stress_colors_in_unit_range():
    """All stress_colors values must lie in [0, 1]."""
    v, t = make_box_mesh()
    result = run_live_fea(v, t)
    if result.stress_colors is not None:
        assert float(result.stress_colors.min()) >= 0.0
        assert float(result.stress_colors.max()) <= 1.0 + 1e-9


# ── FEAResult dataclass ───────────────────────────────────────────────────────

def test_17_fea_result_has_expected_fields():
    """FEAResult must expose all documented fields."""
    v, t = make_box_mesh()
    result = run_live_fea(v, t)
    # Required fields
    assert hasattr(result, "displacements")
    assert hasattr(result, "von_mises")
    assert hasattr(result, "max_displacement")
    assert hasattr(result, "max_von_mises")
    assert hasattr(result, "solve_time_ms")
    # Optional field (may be None)
    assert hasattr(result, "stress_colors")


# ── Boundary condition physics ────────────────────────────────────────────────

def test_18_fixed_nodes_have_smaller_displacement_than_loaded_nodes():
    """
    Nodes in fixed_face_indices should have (near-)zero displacement;
    nodes in load_face_indices should have larger displacement.
    """
    v, t = make_box_mesh()
    # Bottom face tris: 0, 1 (z=0)  →  fix these
    # Top face tris:    2, 3 (z=1)  →  load these
    result = run_live_fea(
        v,
        t,
        fixed_face_indices=[0, 1],
        load_face_indices=[2, 3],
        force_vector=np.array([0.0, 0.0, 1.0]),
    )
    disp_mag = np.linalg.norm(result.displacements, axis=1)

    fixed_verts = np.unique(t[[0, 1]].ravel())
    loaded_verts = np.unique(t[[2, 3]].ravel())

    avg_fixed  = float(disp_mag[fixed_verts].mean())
    avg_loaded = float(disp_mag[loaded_verts].mean())

    assert avg_fixed < avg_loaded, (
        f"Fixed nodes avg disp ({avg_fixed:.6e}) should be less than "
        f"loaded nodes avg disp ({avg_loaded:.6e})"
    )


# ── LiveFEAEngine ─────────────────────────────────────────────────────────────

def test_19_live_fea_engine_instantiates():
    """LiveFEAEngine() must construct without error."""
    engine = LiveFEAEngine()
    assert engine is not None


def test_20_live_fea_engine_rpc_handlers_keys():
    """LiveFEAEngine.rpc_handlers() must contain 'live_fea.solve' key."""
    engine = LiveFEAEngine()
    handlers = engine.rpc_handlers()
    assert isinstance(handlers, dict)
    assert "live_fea.solve" in handlers
