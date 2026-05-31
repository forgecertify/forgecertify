"""
test_87_solver_import.py — Sprint 60 cert suite
solver_import_results: no mock data, real parsers, honest unparsed state

Groups:
  A (5) — _parse_nastran_f06: extracts correct quantities from synthetic f06 text
  B (5) — _parse_abaqus_log: extracts correct quantities from synthetic Abaqus log
  C (5) — _extract_result_summary: aggregates across files, returns parsed=True/False
  D (5) — solver_import_results RPC: contract, no mock numbers, honest state
  E (5) — regression: hardcoded 0.042 / 185.3 / 192.1 values never appear

All 25 tests run without any solver binary installed.
"""

import pytest
import sys
import os
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))

from forgecad.io.external_solver_connectors import (
    _parse_nastran_f06,
    _parse_abaqus_log,
    _extract_result_summary,
    solver_import_results,
    SolverJob,
    SolverType,
    JobStatus,
    _jobs,
)

pytestmark = [pytest.mark.forgekernel_only]

# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _write_tmp(content: str, suffix: str) -> Path:
    fd, name = tempfile.mkstemp(suffix=suffix)
    os.write(fd, content.encode())
    os.close(fd)
    return Path(name)

SAMPLE_F06 = """\
NASTRAN EXECUTIVE CONTROL DECK
MAX DISPLACEMENT = 1.234E+00
TOTAL STRAIN ENERGY = 5.678E-02
VON MISES STRESS = 210.5
"""

SAMPLE_LOG = """\
Abaqus/Standard solver output
MAX DISP = 2.500E-01
MISES = 175.8
ALLSE = 3.21E-03
"""

SAMPLE_LOG_PARTIAL = """\
Abaqus job started
MISES = 88.2
"""

# ─────────────────────────────────────────────────────────────────────────────
#  Group A — _parse_nastran_f06
# ─────────────────────────────────────────────────────────────────────────────

class TestA_ParseNastranF06(unittest.TestCase):

    def setUp(self):
        self.path = _write_tmp(SAMPLE_F06, ".f06")

    def tearDown(self):
        self.path.unlink(missing_ok=True)

    def test_A1_extracts_displacement(self):
        result = _parse_nastran_f06(self.path)
        self.assertAlmostEqual(result["max_displacement_mm"], 1.234, places=2)

    def test_A2_extracts_strain_energy(self):
        result = _parse_nastran_f06(self.path)
        self.assertAlmostEqual(result["total_strain_energy_mJ"], 0.05678, places=4)

    def test_A3_extracts_von_mises(self):
        result = _parse_nastran_f06(self.path)
        self.assertAlmostEqual(result["max_von_mises_mpa"], 210.5, places=1)

    def test_A4_empty_file_returns_empty_dict(self):
        p = _write_tmp("", ".f06")
        try:
            result = _parse_nastran_f06(p)
            self.assertIsInstance(result, dict)
            self.assertEqual(len(result), 0)
        finally:
            p.unlink(missing_ok=True)

    def test_A5_missing_file_returns_empty_dict(self):
        result = _parse_nastran_f06(Path("/nonexistent/path.f06"))
        self.assertIsInstance(result, dict)

# ─────────────────────────────────────────────────────────────────────────────
#  Group B — _parse_abaqus_log
# ─────────────────────────────────────────────────────────────────────────────

class TestB_ParseAbaqusLog(unittest.TestCase):

    def setUp(self):
        self.path = _write_tmp(SAMPLE_LOG, ".log")

    def tearDown(self):
        self.path.unlink(missing_ok=True)

    def test_B1_extracts_displacement(self):
        result = _parse_abaqus_log(self.path)
        self.assertAlmostEqual(result["max_displacement_mm"], 0.25, places=3)

    def test_B2_extracts_von_mises(self):
        result = _parse_abaqus_log(self.path)
        self.assertAlmostEqual(result["max_von_mises_mpa"], 175.8, places=1)

    def test_B3_extracts_strain_energy(self):
        result = _parse_abaqus_log(self.path)
        self.assertAlmostEqual(result["total_strain_energy_mJ"], 0.00321, places=5)

    def test_B4_partial_log_extracts_available_fields(self):
        p = _write_tmp(SAMPLE_LOG_PARTIAL, ".log")
        try:
            result = _parse_abaqus_log(p)
            self.assertIn("max_von_mises_mpa", result)
            # Displacement not in partial log — should not be present
            self.assertNotIn("max_displacement_mm", result)
        finally:
            p.unlink(missing_ok=True)

    def test_B5_empty_log_returns_empty_dict(self):
        p = _write_tmp("", ".log")
        try:
            result = _parse_abaqus_log(p)
            self.assertEqual(len(result), 0)
        finally:
            p.unlink(missing_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  Group C — _extract_result_summary
# ─────────────────────────────────────────────────────────────────────────────

class TestC_ExtractResultSummary(unittest.TestCase):

    def test_C1_parsed_true_when_f06_has_data(self):
        p = _write_tmp(SAMPLE_F06, ".f06")
        try:
            result = _extract_result_summary([str(p)])
            self.assertTrue(result.get("parsed"), result)
        finally:
            p.unlink(missing_ok=True)

    def test_C2_parsed_false_when_no_files(self):
        result = _extract_result_summary([])
        self.assertFalse(result.get("parsed"))

    def test_C3_parsed_false_when_files_missing(self):
        result = _extract_result_summary(["/nonexistent/model.f06"])
        self.assertFalse(result.get("parsed"))

    def test_C4_note_present_when_unparsed(self):
        result = _extract_result_summary([])
        self.assertIn("note", result)
        self.assertIsInstance(result["note"], str)
        self.assertGreater(len(result["note"]), 10)

    def test_C5_multiple_files_merged(self):
        pf = _write_tmp(SAMPLE_F06, ".f06")
        pl = _write_tmp(SAMPLE_LOG, ".log")
        try:
            result = _extract_result_summary([str(pf), str(pl)])
            self.assertTrue(result.get("parsed"))
            # Both files should contribute — at minimum displacement from each
            self.assertIn("max_displacement_mm", result)
        finally:
            pf.unlink(missing_ok=True)
            pl.unlink(missing_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  Group D — solver_import_results RPC contract
# ─────────────────────────────────────────────────────────────────────────────

class TestD_SolverImportResultsRPC(unittest.TestCase):

    def _register_complete_job(self, files=None) -> str:
        import uuid
        job = SolverJob(
            job_id=str(uuid.uuid4())[:8],
            solver=SolverType.NASTRAN,
            input_file="/tmp/model.bdf",
            output_dir="/tmp",
        )
        job.status = JobStatus.COMPLETE
        job.result_files = files or []
        _jobs[job.job_id] = job
        return job.job_id

    def tearDown(self):
        # Clean up test jobs
        keys = [k for k in list(_jobs.keys()) if _jobs[k].solver == SolverType.NASTRAN]
        for k in keys:
            _jobs.pop(k, None)

    def test_D1_incomplete_job_returns_error(self):
        import uuid

        job = SolverJob(
            job_id=str(uuid.uuid4())[:8],
            solver=SolverType.NASTRAN,
            input_file="/tmp/x.bdf",
            output_dir="/tmp",
        )
        job.status = JobStatus.RUNNING
        _jobs[job.job_id] = job
        result = solver_import_results(None, {"job_id": job.job_id})
        self.assertFalse(result["ok"])
        _jobs.pop(job.job_id, None)

    def test_D2_complete_job_no_files_returns_ok_unparsed(self):
        jid = self._register_complete_job(files=[])
        result = solver_import_results(None, {"job_id": jid})
        self.assertTrue(result["ok"])
        self.assertFalse(result["result_summary"].get("parsed"))

    def test_D3_result_summary_key_always_present(self):
        jid = self._register_complete_job()
        result = solver_import_results(None, {"job_id": jid})
        self.assertIn("result_summary", result)

    def test_D4_imported_files_key_always_present(self):
        jid = self._register_complete_job()
        result = solver_import_results(None, {"job_id": jid})
        self.assertIn("imported_files", result)
        self.assertIsInstance(result["imported_files"], list)

    def test_D5_standalone_result_file_path(self):
        p = _write_tmp(SAMPLE_F06, ".f06")
        try:
            result = solver_import_results(None, {"result_file": str(p)})
            self.assertTrue(result["ok"])
            self.assertIn("result_summary", result)
        finally:
            p.unlink(missing_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  Group E — regression: hardcoded mock values never appear
# ─────────────────────────────────────────────────────────────────────────────

class TestE_NoMockValues(unittest.TestCase):

    BANNED_VALUES = {0.042, 185.3, 192.1, -12.4, 0.0347}

    def _value_set(self, d: dict) -> set:
        """Recursively collect all numeric values from a dict."""
        values = set()
        for v in d.values():
            if isinstance(v, (int, float)):
                values.add(float(v))
            elif isinstance(v, dict):
                values |= self._value_set(v)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        values |= self._value_set(item)
        return values

    def test_E1_no_mock_values_when_no_files(self):
        result = solver_import_results(None, {})
        nums = self._value_set(result)
        self.assertTrue(nums.isdisjoint(self.BANNED_VALUES),
            f"Mock value found in empty-files result: {nums & self.BANNED_VALUES}")

    def test_E2_no_mock_values_when_missing_file(self):
        result = solver_import_results(None, {"result_file": "/nonexistent/model.f06"})
        nums = self._value_set(result)
        self.assertTrue(nums.isdisjoint(self.BANNED_VALUES),
            f"Mock value found: {nums & self.BANNED_VALUES}")

    def test_E3_extract_summary_empty_has_no_mock_values(self):
        result = _extract_result_summary([])
        nums = self._value_set(result)
        self.assertTrue(nums.isdisjoint(self.BANNED_VALUES))

    def test_E4_extract_summary_missing_path_has_no_mock_values(self):
        result = _extract_result_summary(["/dev/null/nothing.f06"])
        nums = self._value_set(result)
        self.assertTrue(nums.isdisjoint(self.BANNED_VALUES))

    def test_E5_real_parse_does_not_return_mock_values(self):
        """Real parse returns file-derived values, not the old hardcoded ones."""
        p = _write_tmp(SAMPLE_F06, ".f06")
        try:
            result = _extract_result_summary([str(p)])
            nums = self._value_set(result)
            # The parsed displacement (1.234) and mises (210.5) are not the old mocks
            self.assertTrue(nums.isdisjoint(self.BANNED_VALUES),
                f"Mock value leaked into real parse: {nums & self.BANNED_VALUES}")
        finally:
            p.unlink(missing_ok=True)

# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main(verbosity=2)
