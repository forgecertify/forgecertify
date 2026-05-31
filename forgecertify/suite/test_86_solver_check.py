"""
test_86_solver_check.py — Sprint 59 cert suite
Solver binary detection + install guidance

Groups:
  A (5) — SOLVER_META structure and content
  B (5) — check_solver_availability() return shape + types
  C (5) — solver_run_job FileNotFoundError → FAILED with actionable log
  D (5) — solver_check_installation RPC response contract
  E (5) — regression: no more silent dev-mode faking on missing binary

All 25 tests run without any real solver binary installed.
"""

import pytest
import sys
import os
import types
import importlib
import unittest
from unittest.mock import patch, MagicMock

# ── path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))

from forgecad.io.external_solver_connectors import (
    SOLVER_META,
    SolverType,
    SolverJob,
    JobStatus,
    check_solver_availability,
    solver_check_installation,
    _run_solver_subprocess,
)

pytestmark = [pytest.mark.forgekernel_only]

# ─────────────────────────────────────────────────────────────────────────────
#  Group A — SOLVER_META structure
# ─────────────────────────────────────────────────────────────────────────────

class TestA_SolverMeta(unittest.TestCase):

    def test_A1_all_three_solvers_present(self):
        """SOLVER_META has entries for all three solver types."""
        self.assertIn(SolverType.ABAQUS,   SOLVER_META)
        self.assertIn(SolverType.NASTRAN,  SOLVER_META)
        self.assertIn(SolverType.OPENFOAM, SOLVER_META)

    def test_A2_required_keys_present(self):
        """Every SOLVER_META entry has binary, name, install_url, license, hint."""
        required = {"binary", "name", "install_url", "license", "hint"}
        for stype, meta in SOLVER_META.items():
            with self.subTest(solver=stype.value):
                self.assertTrue(required.issubset(meta.keys()),
                    f"Missing keys in {stype.value}: {required - meta.keys()}")

    def test_A3_hint_has_three_platforms(self):
        """Every hint dict covers linux, darwin, and windows."""
        platforms = {"linux", "darwin", "windows"}
        for stype, meta in SOLVER_META.items():
            with self.subTest(solver=stype.value):
                self.assertEqual(set(meta["hint"].keys()), platforms)

    def test_A4_install_urls_are_https(self):
        """Install URLs start with https://."""
        for stype, meta in SOLVER_META.items():
            with self.subTest(solver=stype.value):
                self.assertTrue(meta["install_url"].startswith("https://"),
                    f"Bad URL for {stype.value}: {meta['install_url']}")

    def test_A5_license_values(self):
        """license field is 'commercial' or 'open-source'."""
        valid = {"commercial", "open-source"}
        for stype, meta in SOLVER_META.items():
            with self.subTest(solver=stype.value):
                self.assertIn(meta["license"], valid)

# ─────────────────────────────────────────────────────────────────────────────
#  Group B — check_solver_availability()
# ─────────────────────────────────────────────────────────────────────────────

class TestB_CheckSolverAvailability(unittest.TestCase):

    def _run_with_no_binaries(self):
        """Run check_solver_availability with shutil.which always returning None."""
        with patch("forgecad.io.external_solver_connectors.shutil" if False else "shutil.which",
                   return_value=None):
            import shutil as _shutil
            orig = _shutil.which
            _shutil.which = lambda *a, **kw: None
            try:
                result = check_solver_availability()
            finally:
                _shutil.which = orig
        return result

    def test_B1_returns_dict_keyed_by_solver_name(self):
        """check_solver_availability returns dict with 'abaqus', 'nastran', 'openfoam' keys."""
        result = self._run_with_no_binaries()
        self.assertIsInstance(result, dict)
        self.assertIn("abaqus",   result)
        self.assertIn("nastran",  result)
        self.assertIn("openfoam", result)

    def test_B2_each_entry_has_available_field(self):
        """Each entry has 'available' bool."""
        result = self._run_with_no_binaries()
        for key, entry in result.items():
            with self.subTest(solver=key):
                self.assertIn("available", entry)
                self.assertIsInstance(entry["available"], bool)

    def test_B3_missing_binary_sets_available_false(self):
        """When no binary found, available=False for all solvers."""
        result = self._run_with_no_binaries()
        for key, entry in result.items():
            with self.subTest(solver=key):
                self.assertFalse(entry["available"])

    def test_B4_missing_binary_includes_hint(self):
        """When binary missing, entry includes 'hint' string."""
        result = self._run_with_no_binaries()
        for key, entry in result.items():
            with self.subTest(solver=key):
                self.assertIn("hint", entry)
                self.assertIsInstance(entry["hint"], str)
                self.assertGreater(len(entry["hint"]), 0)

    def test_B5_found_binary_no_hint(self):
        """When binary is found, 'hint' key is NOT in the entry (not needed)."""
        import shutil as _shutil
        orig = _shutil.which
        _shutil.which = lambda binary, **kw: f"/usr/bin/{binary}"
        try:
            result = check_solver_availability()
        finally:
            _shutil.which = orig
        for key, entry in result.items():
            with self.subTest(solver=key):
                self.assertTrue(entry["available"])
                self.assertNotIn("hint", entry)

# ─────────────────────────────────────────────────────────────────────────────
#  Group C — solver_run_job FileNotFoundError → FAILED
# ─────────────────────────────────────────────────────────────────────────────

class TestC_RunJobFileNotFound(unittest.TestCase):

    def _make_job(self, solver_type=SolverType.ABAQUS):
        return SolverJob(
            job_id="test-abc",
            solver=solver_type,
            input_file="/tmp/model.inp",
            output_dir="/tmp",
        )

    def _run_missing(self, solver_type=SolverType.ABAQUS):
        job = self._make_job(solver_type)
        import subprocess
        orig_popen = subprocess.Popen
        def fake_popen(*a, **kw):
            raise FileNotFoundError("No such file or directory: 'abaqus'")
        subprocess.Popen = fake_popen
        try:
            _run_solver_subprocess(job)
        finally:
            subprocess.Popen = orig_popen
        return job

    def test_C1_status_is_failed_not_complete(self):
        """FileNotFoundError sets job.status = FAILED, not COMPLETE."""
        job = self._run_missing()
        self.assertEqual(job.status, JobStatus.FAILED)

    def test_C2_exit_code_is_127(self):
        """Exit code 127 (command not found) when binary missing."""
        job = self._run_missing()
        self.assertEqual(job.exit_code, 127)

    def test_C3_log_tail_contains_install_url(self):
        """log_tail includes the install URL for the missing solver."""
        job = self._run_missing(SolverType.ABAQUS)
        self.assertIn("https://www.3ds.com/products/simulia/abaqus", job.log_tail)

    def test_C4_log_tail_for_nastran_has_nastran_url(self):
        """Nastran job failure references the Nastran install URL."""
        job = self._run_missing(SolverType.NASTRAN)
        self.assertIn("mscsoftware.com", job.log_tail)

    def test_C5_log_tail_for_openfoam_has_openfoam_url(self):
        """OpenFOAM job failure references the OpenFOAM install URL."""
        job = self._run_missing(SolverType.OPENFOAM)
        self.assertIn("openfoam.org", job.log_tail)

# ─────────────────────────────────────────────────────────────────────────────
#  Group D — solver_check_installation RPC
# ─────────────────────────────────────────────────────────────────────────────

class TestD_SolverCheckInstallationRPC(unittest.TestCase):

    def _call_rpc(self, patch_found=False):
        import shutil as _shutil
        orig = _shutil.which
        _shutil.which = (lambda b, **kw: f"/usr/bin/{b}") if patch_found else (lambda b, **kw: None)
        try:
            result = solver_check_installation(engine=None, params={})
        finally:
            _shutil.which = orig
        return result

    def test_D1_returns_ok_true(self):
        """solver_check_installation returns {'ok': True, ...}."""
        result = self._call_rpc()
        self.assertTrue(result.get("ok"), result)

    def test_D2_top_level_solvers_key(self):
        """Result has 'solvers' key containing a dict."""
        result = self._call_rpc()
        self.assertIn("solvers", result)
        self.assertIsInstance(result["solvers"], dict)

    def test_D3_all_three_solvers_in_result(self):
        """'solvers' dict has abaqus, nastran, openfoam keys."""
        result = self._call_rpc()
        solvers = result["solvers"]
        self.assertIn("abaqus",   solvers)
        self.assertIn("nastran",  solvers)
        self.assertIn("openfoam", solvers)

    def test_D4_install_url_present_in_every_entry(self):
        """Every solver entry exposes 'install_url'."""
        result = self._call_rpc()
        for solver, entry in result["solvers"].items():
            with self.subTest(solver=solver):
                self.assertIn("install_url", entry)

    def test_D5_rpc_with_found_binary_reports_available_true(self):
        """When binary found, RPC reports available=True and no hint."""
        result = self._call_rpc(patch_found=True)
        for solver, entry in result["solvers"].items():
            with self.subTest(solver=solver):
                self.assertTrue(entry["available"])

# ─────────────────────────────────────────────────────────────────────────────
#  Group E — regression: no silent dev-mode faking
# ─────────────────────────────────────────────────────────────────────────────

class TestE_NoDevModeFaking(unittest.TestCase):

    def _run_missing(self, solver_type):
        job = SolverJob(
            job_id="reg-test",
            solver=solver_type,
            input_file="/nonexistent/model.inp",
            output_dir="/tmp",
        )
        import subprocess

        orig = subprocess.Popen
        subprocess.Popen = lambda *a, **kw: (_ for _ in ()).throw(
            FileNotFoundError("binary not found"))
        try:
            _run_solver_subprocess(job)
        finally:
            subprocess.Popen = orig
        return job

    def test_E1_status_never_complete_on_missing_abaqus(self):
        """Abaqus missing → status=FAILED, never COMPLETE."""
        job = self._run_missing(SolverType.ABAQUS)
        self.assertNotEqual(job.status, JobStatus.COMPLETE)
        self.assertEqual(job.status, JobStatus.FAILED)

    def test_E2_status_never_complete_on_missing_nastran(self):
        """Nastran missing → status=FAILED, never COMPLETE."""
        job = self._run_missing(SolverType.NASTRAN)
        self.assertNotEqual(job.status, JobStatus.COMPLETE)

    def test_E3_status_never_complete_on_missing_openfoam(self):
        """OpenFOAM missing → status=FAILED, never COMPLETE."""
        job = self._run_missing(SolverType.OPENFOAM)
        self.assertNotEqual(job.status, JobStatus.COMPLETE)

    def test_E4_exit_code_not_zero_on_missing_binary(self):
        """exit_code must not be 0 when binary is missing (was 0 in dev-mode bug)."""
        for stype in SolverType:
            with self.subTest(solver=stype.value):
                job = self._run_missing(stype)
                self.assertNotEqual(job.exit_code, 0,
                    f"exit_code should not be 0 for missing {stype.value}")

    def test_E5_log_tail_not_dev_mode_string(self):
        """log_tail must not contain the old '[DEV MODE]' placeholder string."""
        for stype in SolverType:
            with self.subTest(solver=stype.value):
                job = self._run_missing(stype)
                self.assertNotIn("[DEV MODE]", job.log_tail,
                    f"Old dev-mode string still present for {stype.value}")

# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main(verbosity=2)
