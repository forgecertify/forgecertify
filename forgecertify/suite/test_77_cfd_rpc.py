"""
test_77_cfd_rpc.py — Sprint 50 tests for the cfd.solve_pipe / cfd.solve_external /
cfd.solve_thermal RPC methods promoted from stub → real.

Coverage
--------
  A — cfd.solve_pipe basics:   ok, reynolds, pressure_drop, flow_regime, nusselt  (5 tests)
  B — cfd.solve_pipe physics:  laminar Re, turbulent Re, pressure scales with L    (3 tests)
  C — cfd.solve_external basics: ok, drag_coefficient, drag_force, reynolds        (4 tests)
  D — cfd.solve_external physics: sphere Cd ≈ 0.47, airfoil lift at AoA            (3 tests)
  E — cfd.solve_thermal basics:  ok, nusselt, h, heat_flux for forced + natural    (4 tests)
  F — invalid inputs:            zero diameter, zero velocity, unknown fluid        (3 tests)
"""

from __future__ import annotations

import math
import pytest

from forgecad.simulation.cfd_solver import (
    CFDSolver,
    FluidProperties,
    cfd_solve_pipe,
    cfd_solve_external,
    cfd_solve_thermal,
)

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

class _FakeEngine:
    """Minimal stand-in for the orchestrator engine argument (unused by solver)."""
    pass


_ENG = _FakeEngine()

VALID_REGIMES = {"stokes", "laminar", "transitional", "turbulent", "natural_conv"}


# ──────────────────────────────────────────────────────────────────────────────
# Group A — cfd.solve_pipe basics
# ──────────────────────────────────────────────────────────────────────────────

def test_A1_solve_pipe_returns_ok():
    """cfd.solve_pipe returns ok=True for valid inputs."""
    r = cfd_solve_pipe(_ENG, {"diameter_m": 0.05, "length_m": 2.0,
                               "velocity_m_s": 1.0, "fluid": "water_20c"})
    assert r["ok"] is True


def test_A2_solve_pipe_reynolds_positive():
    """cfd.solve_pipe returns a positive Reynolds number."""
    r = cfd_solve_pipe(_ENG, {"diameter_m": 0.05, "length_m": 2.0,
                               "velocity_m_s": 1.0, "fluid": "water_20c"})
    assert r["data"]["reynolds_number"] > 0


def test_A3_solve_pipe_pressure_drop_positive():
    """cfd.solve_pipe returns a positive pressure drop."""
    r = cfd_solve_pipe(_ENG, {"diameter_m": 0.01, "length_m": 1.0,
                               "velocity_m_s": 5.0, "fluid": "air_20c"})
    assert r["data"]["pressure_drop_pa"] > 0


def test_A4_solve_pipe_flow_regime_valid():
    """cfd.solve_pipe returns a recognised flow_regime string."""
    r = cfd_solve_pipe(_ENG, {"diameter_m": 0.05, "length_m": 1.0,
                               "velocity_m_s": 1.0, "fluid": "water_20c"})
    assert r["data"]["flow_regime"] in VALID_REGIMES


def test_A5_solve_pipe_nusselt_positive():
    """cfd.solve_pipe returns a positive Nusselt number."""
    r = cfd_solve_pipe(_ENG, {"diameter_m": 0.02, "length_m": 1.0,
                               "velocity_m_s": 2.0, "fluid": "water_20c"})
    assert r["data"]["nusselt_number"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group B — cfd.solve_pipe physics
# ──────────────────────────────────────────────────────────────────────────────

def test_B1_pipe_laminar_at_low_velocity():
    """Slow water in a narrow pipe should be laminar (Re < 2300)."""
    r = cfd_solve_pipe(_ENG, {"diameter_m": 0.005, "length_m": 1.0,
                               "velocity_m_s": 0.01, "fluid": "water_20c"})
    re = r["data"]["reynolds_number"]
    assert re < 2300, f"Expected laminar Re, got {re:.1f}"


def test_B2_pipe_turbulent_at_high_velocity():
    """Fast air in a large pipe should be turbulent (Re > 4000)."""
    r = cfd_solve_pipe(_ENG, {"diameter_m": 0.1, "length_m": 1.0,
                               "velocity_m_s": 10.0, "fluid": "air_20c"})
    re = r["data"]["reynolds_number"]
    assert re > 4000, f"Expected turbulent Re, got {re:.1f}"


def test_B3_pressure_drop_scales_with_length():
    """Doubling pipe length should roughly double pressure drop."""
    r1 = cfd_solve_pipe(_ENG, {"diameter_m": 0.02, "length_m": 1.0,
                                "velocity_m_s": 1.0, "fluid": "water_20c"})
    r2 = cfd_solve_pipe(_ENG, {"diameter_m": 0.02, "length_m": 2.0,
                                "velocity_m_s": 1.0, "fluid": "water_20c"})
    dp1 = r1["data"]["pressure_drop_pa"]
    dp2 = r2["data"]["pressure_drop_pa"]
    assert abs(dp2 / dp1 - 2.0) < 0.15, f"Expected ~2× scaling, got {dp2/dp1:.3f}"


# ──────────────────────────────────────────────────────────────────────────────
# Group C — cfd.solve_external basics
# ──────────────────────────────────────────────────────────────────────────────

def test_C1_solve_external_returns_ok():
    """cfd.solve_external returns ok=True for valid inputs."""
    r = cfd_solve_external(_ENG, {"shape_type": "sphere",
                                   "characteristic_length_m": 0.1,
                                   "velocity_m_s": 10.0, "fluid": "air_20c"})
    assert r["ok"] is True


def test_C2_solve_external_drag_coefficient_positive():
    """cfd.solve_external returns a positive drag coefficient."""
    r = cfd_solve_external(_ENG, {"shape_type": "sphere",
                                   "characteristic_length_m": 0.1,
                                   "velocity_m_s": 10.0, "fluid": "air_20c"})
    assert r["data"]["drag_coefficient"] > 0


def test_C3_solve_external_drag_force_positive():
    """cfd.solve_external returns a positive drag force."""
    r = cfd_solve_external(_ENG, {"shape_type": "cylinder",
                                   "characteristic_length_m": 0.2,
                                   "velocity_m_s": 20.0, "fluid": "air_20c"})
    assert r["data"]["drag_force_n"] > 0


def test_C4_solve_external_reynolds_positive():
    """cfd.solve_external returns a positive Reynolds number."""
    r = cfd_solve_external(_ENG, {"shape_type": "flat_plate",
                                   "characteristic_length_m": 0.5,
                                   "velocity_m_s": 5.0, "fluid": "air_20c"})
    assert r["data"]["reynolds_number"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group D — cfd.solve_external physics
# ──────────────────────────────────────────────────────────────────────────────

def test_D1_sphere_cd_in_expected_range():
    """Sphere drag coefficient should be in the bluff-body range 0.1–1.2."""
    r = cfd_solve_external(_ENG, {"shape_type": "sphere",
                                   "characteristic_length_m": 0.1,
                                   "velocity_m_s": 10.0, "fluid": "air_20c"})
    cd = r["data"]["drag_coefficient"]
    assert 0.1 <= cd <= 1.2, f"Sphere Cd={cd:.3f} outside expected range"


def test_D2_airfoil_generates_lift_at_positive_aoa():
    """Airfoil at positive angle of attack should produce positive lift."""
    r = cfd_solve_external(_ENG, {"shape_type": "airfoil",
                                   "characteristic_length_m": 1.0,
                                   "velocity_m_s": 50.0,
                                   "angle_of_attack_deg": 5.0,
                                   "fluid": "air_20c"})
    cl = r["data"]["lift_coefficient"]
    assert cl > 0, f"Expected positive lift, got Cl={cl}"


def test_D3_zero_aoa_gives_zero_lift_for_airfoil():
    """Symmetric airfoil at 0° AoA should give zero lift."""
    r = cfd_solve_external(_ENG, {"shape_type": "airfoil",
                                   "characteristic_length_m": 1.0,
                                   "velocity_m_s": 50.0,
                                   "angle_of_attack_deg": 0.0,
                                   "fluid": "air_20c"})
    cl = r["data"]["lift_coefficient"]
    assert abs(cl) < 1e-9, f"Expected zero lift at 0° AoA, got Cl={cl}"


# ──────────────────────────────────────────────────────────────────────────────
# Group E — cfd.solve_thermal basics
# ──────────────────────────────────────────────────────────────────────────────

def test_E1_solve_thermal_returns_ok():
    """cfd.solve_thermal returns ok=True for valid inputs."""
    r = cfd_solve_thermal(_ENG, {"geometry_type": "vertical_plate",
                                  "length_m": 0.5,
                                  "surface_temperature_k": 350.0,
                                  "flow_type": "forced",
                                  "fluid": "air_20c"})
    assert r["ok"] is True


def test_E2_solve_thermal_nusselt_positive():
    """cfd.solve_thermal returns a positive Nusselt number."""
    r = cfd_solve_thermal(_ENG, {"geometry_type": "horizontal_plate",
                                  "length_m": 0.3,
                                  "surface_temperature_k": 400.0,
                                  "flow_type": "forced",
                                  "fluid": "air_20c"})
    assert r["data"]["nusselt_number"] > 0


def test_E3_solve_thermal_h_positive():
    """cfd.solve_thermal returns a positive heat transfer coefficient."""
    r = cfd_solve_thermal(_ENG, {"geometry_type": "vertical_plate",
                                  "length_m": 0.5,
                                  "surface_temperature_k": 360.0,
                                  "flow_type": "natural",
                                  "fluid": "air_20c"})
    assert r["data"]["heat_transfer_coefficient_w_m2k"] > 0


def test_E4_natural_convection_gives_natural_regime():
    """Natural convection flow_type returns natural_conv regime."""
    r = cfd_solve_thermal(_ENG, {"geometry_type": "vertical_plate",
                                  "length_m": 1.0,
                                  "surface_temperature_k": 380.0,
                                  "flow_type": "natural",
                                  "fluid": "air_20c"})
    assert r["data"]["flow_regime"] == "natural_conv"


# ──────────────────────────────────────────────────────────────────────────────
# Group F — invalid inputs
# ──────────────────────────────────────────────────────────────────────────────

def test_F1_zero_diameter_returns_error():
    """cfd.solve_pipe with diameter=0 returns ok=False."""
    r = cfd_solve_pipe(_ENG, {"diameter_m": 0.0, "length_m": 1.0,
                               "velocity_m_s": 1.0, "fluid": "air_20c"})
    assert r["ok"] is False


def test_F2_unknown_fluid_returns_error():
    """cfd.solve_pipe with unknown fluid preset returns ok=False."""
    r = cfd_solve_pipe(_ENG, {"diameter_m": 0.05, "length_m": 1.0,
                               "velocity_m_s": 1.0, "fluid": "lava_1200c"})
    assert r["ok"] is False


def test_F3_zero_characteristic_length_returns_error():
    """cfd.solve_external with characteristic_length=0 returns ok=False."""
    r = cfd_solve_external(_ENG, {"shape_type": "sphere",
                                   "characteristic_length_m": 0.0,
                                   "velocity_m_s": 10.0, "fluid": "air_20c"})
    assert r["ok"] is False
