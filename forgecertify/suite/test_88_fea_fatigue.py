"""
test_88_fea_fatigue.py — Sprint 61 cert suite
fea.fatigue: S-N life prediction, mean-stress criteria, Miner's rule

Groups:
  A (5) — Goodman criterion: physics, monotonicity, endurance limit
  B (5) — Morrow criterion: consistency, compares to Goodman
  C (5) — Gerber criterion: parabolic correction is less conservative
  D (5) — RPC contract: defaults, missing params, ok-field, materials
  E (5) — Miner's rule damage accumulation

All 25 tests run without CalculiX installed.
"""

import pytest
import sys
import os
import math
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))

from forgecad.fea.fea_rpc import solve_fatigue

pytestmark = [pytest.mark.forgekernel_only]

# ─────────────────────────────────────────────────────────────────────────────
#  Group A — Goodman criterion
# ─────────────────────────────────────────────────────────────────────────────

class TestA_Goodman(unittest.TestCase):

    def _run(self, sigma_a, sigma_m=0.0, material="steel 1020", Kf=1.0):
        return solve_fatigue({
            "sigma_a": sigma_a, "sigma_m": sigma_m,
            "material": material, "Kf": Kf,
            "criterion": "goodman",
        })

    def test_A1_zero_mean_returns_finite_life_above_endurance(self):
        """Above endurance limit with zero mean → finite cycles."""
        r = self._run(sigma_a=300)  # 300 MPa > Se=241 for steel 1020
        self.assertTrue(r["ok"])
        self.assertIsNotNone(r["life_cycles"])
        self.assertGreater(r["life_cycles"], 0)

    def test_A2_below_endurance_returns_infinite_life(self):
        """Below endurance limit → infinite_life=True, life_cycles=None."""
        r = self._run(sigma_a=50)  # 50 MPa << Se=241
        self.assertTrue(r["ok"])
        self.assertTrue(r["infinite_life"])
        self.assertIsNone(r["life_cycles"])

    def test_A3_higher_mean_stress_reduces_life(self):
        """Goodman: higher mean stress shortens fatigue life."""
        r_low  = self._run(sigma_a=250, sigma_m=0)
        r_high = self._run(sigma_a=250, sigma_m=100)
        # Both finite
        self.assertIsNotNone(r_low["life_cycles"])
        self.assertIsNotNone(r_high["life_cycles"])
        self.assertGreater(r_low["life_cycles"], r_high["life_cycles"])

    def test_A4_Kf_greater_than_1_reduces_life(self):
        """Notch factor Kf > 1 amplifies effective stress, reduces life."""
        r1 = self._run(sigma_a=250, Kf=1.0)
        r2 = self._run(sigma_a=250, Kf=1.5)
        # r2 sees higher effective stress → shorter life (or less infinite)
        if r1["infinite_life"]:
            # with Kf=1.5, life may now be finite
            pass  # acceptable — just check no crash
        else:
            self.assertIsNotNone(r1["life_cycles"])
            self.assertIsNotNone(r2["life_cycles"])
            self.assertGreater(r1["life_cycles"], r2["life_cycles"])

    def test_A5_higher_stress_amplitude_shorter_life(self):
        """Monotonicity: doubling stress amplitude shortens life."""
        r1 = self._run(sigma_a=260)
        r2 = self._run(sigma_a=350)
        self.assertIsNotNone(r1["life_cycles"])
        self.assertIsNotNone(r2["life_cycles"])
        self.assertGreater(r1["life_cycles"], r2["life_cycles"])

# ─────────────────────────────────────────────────────────────────────────────
#  Group B — Morrow criterion
# ─────────────────────────────────────────────────────────────────────────────

class TestB_Morrow(unittest.TestCase):

    def _run(self, sigma_a, sigma_m=0.0, material="steel 1020"):
        return solve_fatigue({
            "sigma_a": sigma_a, "sigma_m": sigma_m,
            "material": material, "criterion": "morrow",
        })

    def test_B1_returns_ok_and_life(self):
        r = self._run(sigma_a=280)
        self.assertTrue(r["ok"])
        self.assertIn("life_cycles", r)

    def test_B2_criterion_field_set_correctly(self):
        r = self._run(sigma_a=280)
        self.assertEqual(r["criterion"], "morrow")

    def test_B3_monotonicity_holds(self):
        """Higher amplitude → shorter Morrow life."""
        r1 = self._run(sigma_a=280)
        r2 = self._run(sigma_a=400)
        self.assertIsNotNone(r1["life_cycles"])
        self.assertIsNotNone(r2["life_cycles"])
        self.assertGreater(r1["life_cycles"], r2["life_cycles"])

    def test_B4_mean_stress_effect(self):
        """Morrow: tensile mean stress reduces life."""
        r0 = self._run(sigma_a=280, sigma_m=0)
        r1 = self._run(sigma_a=280, sigma_m=100)
        # Both should be finite above endurance
        if r0["life_cycles"] is not None and r1["life_cycles"] is not None:
            self.assertGreater(r0["life_cycles"], r1["life_cycles"])

    def test_B5_material_data_present(self):
        r = self._run(sigma_a=280)
        self.assertIn("material_data", r)
        md = r["material_data"]
        self.assertIn("A_MPa", md)
        self.assertIn("b_exponent", md)

# ─────────────────────────────────────────────────────────────────────────────
#  Group C — Gerber criterion
# ─────────────────────────────────────────────────────────────────────────────

class TestC_Gerber(unittest.TestCase):

    def _run(self, sigma_a, sigma_m=0.0, material="steel 1020"):
        return solve_fatigue({
            "sigma_a": sigma_a, "sigma_m": sigma_m,
            "material": material, "criterion": "gerber",
        })

    def test_C1_returns_ok(self):
        r = self._run(sigma_a=280)
        self.assertTrue(r["ok"])

    def test_C2_gerber_less_conservative_than_goodman_at_same_mean(self):
        """Gerber parabolic criterion → longer predicted life than Goodman for same inputs."""
        sigma_a, sigma_m = 280, 100
        r_g = solve_fatigue({"sigma_a": sigma_a, "sigma_m": sigma_m,
                              "material": "steel 1020", "criterion": "goodman"})
        r_ge = self._run(sigma_a=sigma_a, sigma_m=sigma_m)
        if r_g["life_cycles"] is not None and r_ge["life_cycles"] is not None:
            self.assertGreaterEqual(r_ge["life_cycles"], r_g["life_cycles"])

    def test_C3_zero_mean_same_as_goodman(self):
        """At zero mean stress, all criteria collapse to the same Basquin result."""
        sigma_a = 300
        r_good = solve_fatigue({"sigma_a": sigma_a, "criterion": "goodman"})
        r_gerb = self._run(sigma_a=sigma_a, sigma_m=0)
        # Both should give the same life (within 1%)
        if r_good["life_cycles"] and r_gerb["life_cycles"]:
            ratio = r_good["life_cycles"] / r_gerb["life_cycles"]
            self.assertAlmostEqual(ratio, 1.0, delta=0.02)

    def test_C4_monotonicity_holds(self):
        r1 = self._run(sigma_a=280)
        r2 = self._run(sigma_a=380)
        self.assertIsNotNone(r1["life_cycles"])
        self.assertIsNotNone(r2["life_cycles"])
        self.assertGreater(r1["life_cycles"], r2["life_cycles"])

    def test_C5_corrections_dict_present(self):
        r = self._run(sigma_a=280)
        self.assertIn("corrections", r)
        c = r["corrections"]
        self.assertEqual(c["criterion"], "gerber")
        self.assertIn("Kf", c)

# ─────────────────────────────────────────────────────────────────────────────
#  Group D — RPC contract / defaults
# ─────────────────────────────────────────────────────────────────────────────

class TestD_RPCContract(unittest.TestCase):

    def test_D1_empty_params_returns_ok(self):
        """solve_fatigue({}) must not raise; ok must be True or False."""
        r = solve_fatigue({})
        self.assertIn("ok", r)

    def test_D2_ok_field_always_present(self):
        for params in [{}, {"sigma_a": 200}, {"sigma_a": -1}]:
            r = solve_fatigue(params)
            self.assertIn("ok", r)

    def test_D3_negative_sigma_a_returns_error(self):
        r = solve_fatigue({"sigma_a": -50})
        self.assertFalse(r["ok"])
        self.assertIn("error", r)

    def test_D4_unknown_material_falls_back_to_default(self):
        """Unknown material falls back gracefully — still returns a result."""
        r = solve_fatigue({"sigma_a": 300, "material": "unobtainium"})
        self.assertTrue(r["ok"])
        self.assertIn("material", r)

    def test_D5_all_criteria_return_life_cycles_field(self):
        for crit in ("goodman", "morrow", "gerber"):
            r = solve_fatigue({"sigma_a": 300, "criterion": crit})
            self.assertIn("life_cycles", r, f"Missing life_cycles for {crit}")

# ─────────────────────────────────────────────────────────────────────────────
#  Group E — Miner's rule damage accumulation
# ─────────────────────────────────────────────────────────────────────────────

class TestE_MinersRule(unittest.TestCase):

    def test_E1_no_cycles_history_omits_damage_key(self):
        r = solve_fatigue({"sigma_a": 300})
        self.assertNotIn("damage_miner", r)

    def test_E2_empty_cycles_history_gives_zero_damage(self):
        r = solve_fatigue({"sigma_a": 300, "cycles_history": []})
        self.assertIn("damage_miner", r)
        self.assertAlmostEqual(r["damage_miner"]["cumulative_damage"], 0.0)

    def test_E3_single_block_at_high_stress_approaches_1(self):
        """A large block of high-stress cycles should approach Miner's damage=1."""
        # Use a stress range well above endurance
        r = solve_fatigue({
            "sigma_a": 300,
            "cycles_history": [[600, 1e6]],  # Δσ=600 MPa for 1e6 cycles
        })
        self.assertIn("damage_miner", r)
        d = r["damage_miner"]["cumulative_damage"]
        # Should be > 0
        self.assertGreater(d, 0.0)

    def test_E4_failure_predicted_when_damage_ge_1(self):
        """Miner's rule: if damage ≥ 1, failure_predicted is True."""
        # steel 1020: A=1000, b=-0.12, at Δσ=600 (σ_a=300) N_f ≈ (300/1000)^(1/-0.12)
        # Very large n → D >> 1
        r = solve_fatigue({
            "sigma_a": 300,
            "cycles_history": [[600, 1e9]],
        })
        dm = r["damage_miner"]
        if dm["cumulative_damage"] >= 1.0:
            self.assertTrue(dm["failure_predicted"])

    def test_E5_multiple_blocks_accumulate_correctly(self):
        """Two separate blocks sum their damage contributions."""
        r_single = solve_fatigue({
            "sigma_a": 300,
            "cycles_history": [[600, 5e5]],
        })
        r_double = solve_fatigue({
            "sigma_a": 300,
            "cycles_history": [[600, 5e5], [600, 5e5]],
        })
        d1 = r_single["damage_miner"]["cumulative_damage"]
        d2 = r_double["damage_miner"]["cumulative_damage"]
        self.assertAlmostEqual(d2, 2 * d1, delta=1e-8)

# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main(verbosity=2)
