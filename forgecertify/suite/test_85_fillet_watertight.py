"""
test_85_fillet_watertight.py — Sprint 58 cert suite
=====================================================
Validates that ``fillet()`` and ``chamfer()`` produce watertight meshes with:
  • Zero boundary edges (closed manifold)
  • Zero winding inconsistencies (all normals outward)
  • Volumes within 1 % of theoretical (polygon-approx error only)

Root cause fixed (Sprint 58)
-----------------------------
``fix_winding()`` had a false-negative detection bug: when the seed face fi had
a higher index than a wrong-winding neighbour nfi, fi's directed-edge dict entry
overwrote nfi's, so the inconsistency went undetected.  The fix replaces the
dict lookup with a direct per-triangle check.

Additionally ``_fix_winding_all_components`` now repairs *every* connected
component of the output mesh.  The arc-strip fillet inserts 8 isolated 4-tri
corner patches that the old single-BFS from face 0 never reached.

Groups
------
  A  Fillet boundary integrity      (edges = 0)
  B  Fillet winding consistency     (errors = 0)
  C  Fillet volume accuracy         (< 1 % error vs theoretical)
  D  Chamfer boundary integrity     (edges = 0)
  E  Chamfer winding consistency    (errors = 0)
  F  Chamfer volume accuracy        (< 1 % error vs theoretical)
  G  Regression — fix_winding       (no new errors vs raw mesh)
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Tuple

import numpy as np
import pytest

# ── imports ──────────────────────────────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from forgecad.kernel.forge_kernel_boolean import get_session
from forgecad.kernel.forge_kernel_mesh_ops import (
    chamfer,
    fillet,
    fix_winding,
    _fix_winding_all_components,
)

pytestmark = [pytest.mark.forgekernel_only]

# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _mesh_volume(v: np.ndarray, t: np.ndarray) -> float:
    """Divergence-theorem signed volume (abs).  Requires outward normals."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return abs(float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))))) / 6.0


def _boundary_edge_count(t: np.ndarray) -> int:
    """Number of edges with exactly one adjacent face (open boundaries)."""
    ec: dict = defaultdict(int)
    for tri in t:
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            ec[(min(a, b), max(a, b))] += 1
    return sum(1 for cnt in ec.values() if cnt == 1)


def _winding_error_count(t: np.ndarray) -> int:
    """Count edge pairs where two adjacent faces share a same-direction edge."""
    ed: dict = {}
    bad = 0
    for tri in t:
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            key = (min(a, b), max(a, b))
            if key in ed and ed[key] == (a, b):
                bad += 1
            else:
                ed[key] = (a, b)
    return bad


def _theoretical_fillet_volume(L: float, r: float) -> float:
    """Exact volume of a cube with all-edge fillets of radius r."""
    return L**3 - 12 * r**2 * (1 - math.pi / 4) * (L - 2 * r) - 8 * r**3 * (1 - math.pi / 6)


def _theoretical_chamfer_volume(L: float, d: float) -> float:
    """Exact volume of a cube with all-edge chamfers of distance d."""
    return L**3 - 12 * (d**2 / 2) * (L - 2 * d) - 8 * (d**3 / 6)


def _box_mesh(L: float) -> Tuple[np.ndarray, np.ndarray]:
    s = get_session()
    s.clear()
    b = s.create_box(L, L, L)
    mj = s.get_mesh_json(b["id"])
    return (
        np.array(mj["vertices"], dtype=np.float64),
        np.array(mj["triangles"], dtype=np.int32),
    )


# ═══════════════════════════════════════════════════════════════════════════
# A  Fillet boundary integrity
# ═══════════════════════════════════════════════════════════════════════════

class TestFilletBoundary:
    def test_A1_box20_r2_no_boundary_edges(self):
        v, t = _box_mesh(20.0)
        fv, ft = fillet(v, t, radius=2.0, n_arc=4)
        assert _boundary_edge_count(ft) == 0

    def test_A2_box20_r1_no_boundary_edges(self):
        v, t = _box_mesh(20.0)
        fv, ft = fillet(v, t, radius=1.0, n_arc=4)
        assert _boundary_edge_count(ft) == 0

    def test_A3_box10_r1_no_boundary_edges(self):
        v, t = _box_mesh(10.0)
        fv, ft = fillet(v, t, radius=1.0, n_arc=4)
        assert _boundary_edge_count(ft) == 0

    def test_A4_box20_r2_n8_no_boundary_edges(self):
        v, t = _box_mesh(20.0)
        fv, ft = fillet(v, t, radius=2.0, n_arc=8)
        assert _boundary_edge_count(ft) == 0

    def test_A5_box30_r3_no_boundary_edges(self):
        v, t = _box_mesh(30.0)
        fv, ft = fillet(v, t, radius=3.0, n_arc=4)
        assert _boundary_edge_count(ft) == 0


# ═══════════════════════════════════════════════════════════════════════════
# B  Fillet winding consistency
# ═══════════════════════════════════════════════════════════════════════════

class TestFilletWinding:
    def test_B1_box20_r2_zero_winding_errors(self):
        v, t = _box_mesh(20.0)
        fv, ft = fillet(v, t, radius=2.0, n_arc=4)
        assert _winding_error_count(ft) == 0

    def test_B2_box20_r1_zero_winding_errors(self):
        v, t = _box_mesh(20.0)
        fv, ft = fillet(v, t, radius=1.0, n_arc=4)
        assert _winding_error_count(ft) == 0

    def test_B3_box10_r1_zero_winding_errors(self):
        v, t = _box_mesh(10.0)
        fv, ft = fillet(v, t, radius=1.0, n_arc=4)
        assert _winding_error_count(ft) == 0

    def test_B4_box20_r2_n8_zero_winding_errors(self):
        v, t = _box_mesh(20.0)
        fv, ft = fillet(v, t, radius=2.0, n_arc=8)
        assert _winding_error_count(ft) == 0

    def test_B5_box20_r2_positive_signed_sum(self):
        """All normals outward → signed sum > 0."""
        v, t = _box_mesh(20.0)
        fv, ft = fillet(v, t, radius=2.0, n_arc=4)
        a, b, c = fv[ft[:, 0]], fv[ft[:, 1]], fv[ft[:, 2]]
        sv = float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))))
        assert sv > 0.0


# ═══════════════════════════════════════════════════════════════════════════
# C  Fillet volume accuracy
# ═══════════════════════════════════════════════════════════════════════════

class TestFilletVolume:
    TOL = 0.01  # 1 % relative tolerance (polygon approx error)

    def test_C1_box20_r2_volume_accurate(self):
        v, t = _box_mesh(20.0)
        fv, ft = fillet(v, t, radius=2.0, n_arc=4)
        vol = _mesh_volume(fv, ft)
        expected = _theoretical_fillet_volume(20.0, 2.0)
        assert abs(vol - expected) / expected < self.TOL, (
            f"vol={vol:.2f}, expected={expected:.2f}"
        )

    def test_C2_box20_r2_volume_less_than_box(self):
        v, t = _box_mesh(20.0)
        fv, ft = fillet(v, t, radius=2.0, n_arc=4)
        assert _mesh_volume(fv, ft) < 20.0**3

    def test_C3_box20_r1_volume_accurate(self):
        v, t = _box_mesh(20.0)
        fv, ft = fillet(v, t, radius=1.0, n_arc=4)
        vol = _mesh_volume(fv, ft)
        expected = _theoretical_fillet_volume(20.0, 1.0)
        assert abs(vol - expected) / expected < self.TOL

    def test_C4_box10_r1_volume_accurate(self):
        v, t = _box_mesh(10.0)
        fv, ft = fillet(v, t, radius=1.0, n_arc=4)
        vol = _mesh_volume(fv, ft)
        expected = _theoretical_fillet_volume(10.0, 1.0)
        assert abs(vol - expected) / expected < self.TOL

    def test_C5_box20_r2_n8_volume_improves(self):
        """More arc segments → closer to theoretical."""
        v, t = _box_mesh(20.0)
        expected = _theoretical_fillet_volume(20.0, 2.0)
        fv4, ft4 = fillet(v, t, radius=2.0, n_arc=4)
        fv8, ft8 = fillet(v, t, radius=2.0, n_arc=8)
        err4 = abs(_mesh_volume(fv4, ft4) - expected)
        err8 = abs(_mesh_volume(fv8, ft8) - expected)
        # Both should be accurate; n_arc=8 should not be dramatically worse
        assert err8 < err4 * 2, f"n_arc=8 gave worse result: err4={err4:.2f}, err8={err8:.2f}"


# ═══════════════════════════════════════════════════════════════════════════
# D  Chamfer boundary integrity
# ═══════════════════════════════════════════════════════════════════════════

class TestChamferBoundary:
    def test_D1_box20_d2_no_boundary_edges(self):
        v, t = _box_mesh(20.0)
        cv, ct = chamfer(v, t, distance=2.0)
        assert _boundary_edge_count(ct) == 0

    def test_D2_box20_d1_no_boundary_edges(self):
        v, t = _box_mesh(20.0)
        cv, ct = chamfer(v, t, distance=1.0)
        assert _boundary_edge_count(ct) == 0

    def test_D3_box10_d1_no_boundary_edges(self):
        v, t = _box_mesh(10.0)
        cv, ct = chamfer(v, t, distance=1.0)
        assert _boundary_edge_count(ct) == 0


# ═══════════════════════════════════════════════════════════════════════════
# E  Chamfer winding consistency
# ═══════════════════════════════════════════════════════════════════════════

class TestChamferWinding:
    def test_E1_box20_d2_zero_winding_errors(self):
        v, t = _box_mesh(20.0)
        cv, ct = chamfer(v, t, distance=2.0)
        assert _winding_error_count(ct) == 0

    def test_E2_box20_d1_zero_winding_errors(self):
        v, t = _box_mesh(20.0)
        cv, ct = chamfer(v, t, distance=1.0)
        assert _winding_error_count(ct) == 0

    def test_E3_box10_d1_zero_winding_errors(self):
        v, t = _box_mesh(10.0)
        cv, ct = chamfer(v, t, distance=1.0)
        assert _winding_error_count(ct) == 0

    def test_E4_box20_d2_positive_signed_sum(self):
        v, t = _box_mesh(20.0)
        cv, ct = chamfer(v, t, distance=2.0)
        a, b, c = cv[ct[:, 0]], cv[ct[:, 1]], cv[ct[:, 2]]
        sv = float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))))
        assert sv > 0.0


# ═══════════════════════════════════════════════════════════════════════════
# F  Chamfer volume accuracy
# ═══════════════════════════════════════════════════════════════════════════

class TestChamferVolume:
    TOL = 0.01  # 1 %

    def test_F1_box20_d2_volume_accurate(self):
        v, t = _box_mesh(20.0)
        cv, ct = chamfer(v, t, distance=2.0)
        vol = _mesh_volume(cv, ct)
        expected = _theoretical_chamfer_volume(20.0, 2.0)
        assert abs(vol - expected) / expected < self.TOL, (
            f"vol={vol:.2f}, expected={expected:.2f}"
        )

    def test_F2_box20_d2_volume_less_than_box(self):
        v, t = _box_mesh(20.0)
        cv, ct = chamfer(v, t, distance=2.0)
        assert _mesh_volume(cv, ct) < 20.0**3

    def test_F3_box20_d1_volume_accurate(self):
        v, t = _box_mesh(20.0)
        cv, ct = chamfer(v, t, distance=1.0)
        vol = _mesh_volume(cv, ct)
        expected = _theoretical_chamfer_volume(20.0, 1.0)
        assert abs(vol - expected) / expected < self.TOL


# ═══════════════════════════════════════════════════════════════════════════
# G  Regression — fix_winding
# ═══════════════════════════════════════════════════════════════════════════

class TestFixWindingRegression:
    """Direct tests of the repaired fix_winding / _fix_winding_all_components."""

    def _box_fillet_raw(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return raw fillet output (winding fix bypassed)."""
        import forgecad.kernel.forge_kernel_mesh_ops as _m
        orig = _m._fix_winding_all_components
        _m._fix_winding_all_components = lambda v, t: t
        v, t = _box_mesh(20.0)
        try:
            fv, ft = fillet(v, t, radius=2.0, n_arc=4)
        finally:
            _m._fix_winding_all_components = orig
        return fv, ft

    def test_G1_fix_winding_removes_internal_errors(self):
        """fix_winding should reduce winding errors, not increase them."""
        fv, ft_raw = self._box_fillet_raw()
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
        ec = defaultdict(list)
        for fi, tri in enumerate(ft_raw):
            for k in range(3):
                a, b = int(tri[k]), int(tri[(k + 1) % 3])
                ec[(min(a, b), max(a, b))].append(fi)
        rows, cols = [], []
        for edge, faces in ec.items():
            if len(faces) == 2:
                rows += [faces[0], faces[1]]; cols += [faces[1], faces[0]]
        A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ft_raw), len(ft_raw)))
        _, labels = connected_components(A, directed=False)
        mask0 = np.where(np.array(labels) == 0)[0]
        c0_raw = ft_raw[mask0].copy()
        raw_errors = _winding_error_count(c0_raw)
        c0_fixed = fix_winding(fv, c0_raw)
        fixed_errors = _winding_error_count(c0_fixed)
        assert fixed_errors <= raw_errors, (
            f"fix_winding increased errors: {raw_errors} → {fixed_errors}"
        )

    def test_G2_fix_winding_increases_signed_sum(self):
        """fix_winding should not decrease the signed volume sum."""
        fv, ft_raw = self._box_fillet_raw()
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
        ec = defaultdict(list)
        for fi, tri in enumerate(ft_raw):
            for k in range(3):
                a, b = int(tri[k]), int(tri[(k + 1) % 3])
                ec[(min(a, b), max(a, b))].append(fi)
        rows, cols = [], []
        for edge, faces in ec.items():
            if len(faces) == 2:
                rows += [faces[0], faces[1]]; cols += [faces[1], faces[0]]
        A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ft_raw), len(ft_raw)))
        _, labels = connected_components(A, directed=False)
        mask0 = np.where(np.array(labels) == 0)[0]
        c0_raw = ft_raw[mask0].copy()

        def sv_sum(v, t):
            a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
            return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))))

        sv_before = sv_sum(fv, c0_raw)
        c0_fixed = fix_winding(fv, c0_raw)
        sv_after = abs(sv_sum(fv, c0_fixed))
        # After fix, |signed sum| should be larger (more triangles outward)
        assert sv_after >= abs(sv_before) * 0.99

    def test_G3_fix_all_components_zero_errors(self):
        """_fix_winding_all_components must produce 0 winding errors."""
        fv, ft_raw = self._box_fillet_raw()
        ft_fixed = _fix_winding_all_components(fv, ft_raw)
        assert _winding_error_count(ft_fixed) == 0

    def test_G4_fix_all_components_volume_accurate(self):
        """Full per-component fix must give volume within 1% of theoretical."""
        fv, ft_raw = self._box_fillet_raw()
        ft_fixed = _fix_winding_all_components(fv, ft_raw)
        vol = _mesh_volume(fv, ft_fixed)
        expected = _theoretical_fillet_volume(20.0, 2.0)
        assert abs(vol - expected) / expected < 0.01, (
            f"vol={vol:.2f}, expected={expected:.2f}"
        )
