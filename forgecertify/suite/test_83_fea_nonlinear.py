"""
test_83_fea_nonlinear.py — Sprint 56 tests for fea.nonlinear
promoted from stub → real via NewtonRaphsonSolver + bilinear plasticity.

Coverage
--------
  A — basics:       ok, required keys, elapsed > 0, n_nodes > 0          (4 tests)
  B — displacement: max_disp > 0 with load, higher load more disp,
                    max_vm > 0, n_iterations > 0                          (4 tests)
  C — materials:    steel mild, aluminium, soft ABS displaces more,
                    unknown material fallback                              (4 tests)
  D — plasticity:   max_peeq ≥ 0, yielded_pct in [0,100], high load
                    → peeq > 0, yielded_pct > 0 under high load           (4 tests)
  E — solver meta:  converged is bool, n_steps matches param, strategy    (3 tests)
  F — geometry:     bbox override, explicit verts/tris, default geometry  (3 tests)
  G — edge cases:   n_steps param respected, material dict accepted,
                    load_dir respected                                     (3 tests)
"""

from __future__ import annotations

import math
import pytest
import numpy as np

from forgecad.fea.fea_rpc import solve_nonlinear

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _basic(material="steel mild", load_n=1000.0, n_steps=5):
    """Default 50×50×20 box, downward load."""
    return {
        "material":  material,
        "load_n":    load_n,
        "n_steps":   n_steps,
        "max_nodes": 150,
    }


def _with_geometry(w=50, h=50, depth=20, **kw):
    return {
        "material":  "steel mild",
        "load_n":    1000.0,
        "n_steps":   5,
        "max_nodes": 150,
        "geometry":  {"bbox": [0, 0, w, h], "depth": depth},
        **kw,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Group A — basics
# ──────────────────────────────────────────────────────────────────────────────

def test_A1_returns_ok():
    r = solve_nonlinear(_basic())
    assert r["ok"] is True


def test_A2_required_keys_present():
    r = solve_nonlinear(_basic())
    required = (
        "ok", "strategy", "n_nodes", "n_elements", "material",
        "max_displacement_mm", "max_vm_stress_mpa", "max_peeq",
        "yielded_pct", "converged", "n_steps", "n_iterations",
        "convergence_history", "solver_ms",
    )
    for key in required:
        assert key in r, f"missing key: {key}"


def test_A3_elapsed_positive():
    r = solve_nonlinear(_basic())
    assert r["solver_ms"] > 0


def test_A4_mesh_non_empty():
    r = solve_nonlinear(_basic())
    assert r["n_nodes"]    > 0
    assert r["n_elements"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group B — displacement physics
# ──────────────────────────────────────────────────────────────────────────────

def test_B1_load_produces_displacement():
    r = solve_nonlinear(_basic(load_n=5000.0))
    assert r["ok"] is True
    assert r["max_displacement_mm"] > 0.0, "Non-zero load must produce displacement"


def test_B2_higher_load_more_displacement():
    """Displacement must increase monotonically with applied load."""
    r_low  = solve_nonlinear(_basic(load_n=1_000.0))
    r_high = solve_nonlinear(_basic(load_n=50_000.0))
    assert r_high["max_displacement_mm"] > r_low["max_displacement_mm"]


def test_B3_max_vm_stress_positive():
    r = solve_nonlinear(_basic(load_n=5000.0))
    assert r["max_vm_stress_mpa"] > 0.0


def test_B4_iterations_recorded():
    r = solve_nonlinear(_basic())
    assert r["n_iterations"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group C — material variations
# ──────────────────────────────────────────────────────────────────────────────

def test_C1_steel_mild_runs():
    r = solve_nonlinear(_basic("steel mild"))
    assert r["ok"] is True
    assert "steel" in r["material"].lower()


def test_C2_aluminium_6061_runs():
    r = solve_nonlinear(_basic("aluminium 6061"))
    assert r["ok"] is True


def test_C3_soft_material_displaces_more():
    """ABS plastic (low E) must deflect more than steel under same load."""
    r_steel = solve_nonlinear(_basic("steel mild",    load_n=500.0))
    r_abs   = solve_nonlinear(_basic("abs plastic",   load_n=500.0))
    assert r_abs["max_displacement_mm"] > r_steel["max_displacement_mm"], (
        f"ABS disp={r_abs['max_displacement_mm']:.6f} not > "
        f"steel disp={r_steel['max_displacement_mm']:.6f}"
    )


def test_C4_unknown_material_fallback():
    """Unrecognised material name falls back gracefully (still ok=True)."""
    r = solve_nonlinear(_basic("unobtainium_9000"))
    assert r["ok"] is True
    assert r["n_nodes"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group D — plasticity
# ──────────────────────────────────────────────────────────────────────────────

def test_D1_peeq_non_negative():
    r = solve_nonlinear(_basic())
    assert r["max_peeq"] >= 0.0


def test_D2_yielded_pct_in_range():
    r = solve_nonlinear(_basic())
    assert 0.0 <= r["yielded_pct"] <= 100.0


def test_D3_high_load_yields_steel():
    """Load of 2 MN on 50×50 mm section → σ ~ 800 MPa >> σ_y=250 MPa → PEEQ > 0."""
    r = solve_nonlinear({
        "material":  "steel mild",
        "load_n":    2_000_000.0,   # 2 MN — well above yield load
        "n_steps":   5,
        "max_nodes": 150,
    })
    assert r["ok"] is True
    assert r["max_peeq"] > 0.0, (
        f"Expected PEEQ > 0 under heavy load, got {r['max_peeq']}"
    )


def test_D4_high_load_yields_nonzero_pct():
    """Yielded percentage must be > 0 when load is well above yield."""
    r = solve_nonlinear({
        "material":  "steel mild",
        "load_n":    2_000_000.0,
        "n_steps":   5,
        "max_nodes": 150,
    })
    assert r["yielded_pct"] > 0.0, (
        f"Expected yielded_pct > 0, got {r['yielded_pct']}"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Group E — solver metadata
# ──────────────────────────────────────────────────────────────────────────────

def test_E1_converged_is_bool():
    r = solve_nonlinear(_basic())
    assert isinstance(r["converged"], bool)


def test_E2_n_steps_matches_param():
    for ns in (3, 7, 12):
        r = solve_nonlinear({**_basic(), "n_steps": ns})
        assert r["n_steps"] == ns, f"n_steps mismatch: expected {ns}, got {r['n_steps']}"


def test_E3_strategy_label():
    r = solve_nonlinear(_basic())
    assert r["strategy"] == "nonlinear_static"


# ──────────────────────────────────────────────────────────────────────────────
# Group F — geometry variations
# ──────────────────────────────────────────────────────────────────────────────

def test_F1_bbox_geometry_accepted():
    r = solve_nonlinear(_with_geometry(w=40, h=30, depth=15))
    assert r["ok"] is True
    assert r["max_displacement_mm"] > 0


def test_F2_explicit_verts_tris():
    """Pass explicit mesh (simple tet) — solver must accept and return ok."""
    verts = [
        [0, 0, 0], [10, 0, 0], [5, 10, 0], [5, 5, 10],
        [0, 10, 0], [10, 10, 0],
    ]
    tris = [
        [0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3],
        [0, 4, 2], [2, 4, 5], [1, 2, 5],
    ]
    r = solve_nonlinear({
        "material": "steel mild",
        "load_n":   500.0,
        "n_steps":  3,
        "max_nodes": 50,
        "geometry": {"verts": verts, "tris": tris},
    })
    assert r["ok"] is True


def test_F3_default_geometry_works():
    """No geometry key → default 50×50×20 box, must return ok."""
    r = solve_nonlinear({"material": "steel mild", "load_n": 1000.0, "n_steps": 3})
    assert r["ok"] is True
    assert r["n_nodes"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group G — edge cases
# ────────────────────────────────────────────────────────────────────────────

def test_G1_n_steps_respected_in_iterations():
    """More steps → at least as many NR iterations (≥ n_steps, since each step
    runs at least 1 NR iteration)."""
    r3  = solve_nonlinear({**_basic(), "n_steps": 3})
    r10 = solve_nonlinear({**_basic(), "n_steps": 10})
    assert r10["n_iterations"] >= r3["n_iterations"]


def test_G2_material_dict_accepted():
    """Explicit material dict (E, nu, Sy) is accepted without error."""
    r = solve_nonlinear({
        "material": {"E": 70000.0, "nu": 0.33, "rho": 2.7e-9, "Sy": 276.0},
        "load_n":   1000.0,
        "n_steps":  3,
        "max_nodes": 100,
    })
    assert r["ok"] is True
    assert r["max_displacement_mm"] > 0


def test_G3_load_dir_changes_displacement_direction():
    """X-direction load and Z-direction load must both produce displacement > 0."""
    r_z = solve_nonlinear({**_basic(load_n=5000.0),
                            "load_dir": [0.0, 0.0, -1.0]})
    r_x = solve_nonlinear({**_basic(load_n=5000.0),
                            "load_dir": [1.0, 0.0,  0.0]})
    assert r_z["max_displacement_mm"] > 0
    assert r_x["max_displacement_mm"] > 0
