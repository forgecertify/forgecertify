"""
test_91_forgeops_integration.py — Sprint 65 cert suite
ForgeOps ↔ ForgeCAD digital thread integration.

Tests the full inbound/outbound pipeline handled by ForgeOpsBridgeEngine:
  - Fabrication briefs (forgeops_obsolescence source)
  - Engineering design briefs (forgeops_engineering source)
  - design_complete push-back to ForgeOps
  - list_pending_briefs queue reflection
  - get_part_dimensions response format

Groups:
  A (5) — Fabrication brief inbound: handle, accept, queue file, status poll, open brief
  B (5) — Engineering brief inbound: handle, accept, queue file, status poll, complete
  C (5) — design_complete closes the loop: accepted, BOM shape, status → complete
  D (5) — list_pending_briefs reflects queue state correctly
  E (5) — get_part_dimensions: found in fab job, missing part, dim format, dim_type, fallback

All 25 tests run without OCC, FreeCAD, or any external binary.
No real WebSocket server is started — the engine methods are called directly.
"""

from __future__ import annotations
import pytest

import asyncio
import json
import sys
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

# ── Path setup ───────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))

# Redirect queue directory to a temp dir so tests don't touch the real queue
_TMP_QUEUE = tempfile.mkdtemp(prefix="forge_test_queue_")

# Patch _QUEUE_DIR before the module is imported
import forgecad.server.forgeops_bridge as _bridge_mod
_orig_queue = _bridge_mod._QUEUE_DIR
_bridge_mod._QUEUE_DIR = Path(_TMP_QUEUE)

from forgecad.server.forgeops_bridge import (
    ForgeOpsBridgeEngine,
    _fab_jobs,
    _eng_jobs,
    _open_docs,
    handle_forgeops_inbound as _handle_forgeops_inbound,
)

pytestmark = [pytest.mark.forgekernel_only]

# ─────────────────────────────────────────────────────────────────────────────
#  Helper — run coroutine synchronously
# ─────────────────────────────────────────────────────────────────────────────

def _run(coro):
    # asyncio.run() creates a fresh event loop each time — safe in Python 3.10+
    # where asyncio.get_event_loop() may fail after a prior sync test closed
    # the default loop (e.g. when test_91 runs after sync unittest.TestCase tests).
    return asyncio.run(coro)

# ─────────────────────────────────────────────────────────────────────────────
#  Shared fabrication-brief params (reused across groups A, C, D, E)
# ─────────────────────────────────────────────────────────────────────────────

_FAB_JOB_ID   = f"job-{uuid.uuid4().hex[:8]}"
_FAB_PART_NUM = "PART-TEST-9100"
_FAB_PARAMS   = {
    "text": (
        f"Create fabrication specification for obsolete replacement part: {_FAB_PART_NUM}. "
        "Material specification: 304 Stainless. "
        "Dimensions: OD=42.0, ID=35.0, L=120.0. "
        "Function: coolant pipe coupling. Tolerance class: standard. Priority: high. "
        f"ForgeOps fabrication job ID: {_FAB_JOB_ID}."
    ),
    "context": {
        "source":      "forgeops_obsolescence",
        "part_number": _FAB_PART_NUM,
        "device_id":   "device-test-001",
        "job_id":      _FAB_JOB_ID,
        "full_spec": {
            "part_number":    _FAB_PART_NUM,
            "part_name":      "Coolant pipe coupling",
            "material_spec":  "304 Stainless",
            "dimensions":     {"OD": 42.0, "ID": 35.0, "L": 120.0},
            "function_notes": "Coolant pipe coupling between heat exchanger and pump",
            "tolerance_class": "standard",
            "priority":       "high",
            "device_id":      "device-test-001",
        },
    },
}

_ENG_JOB_ID  = f"job-{uuid.uuid4().hex[:8]}"
_ENG_PROJ_ID = f"proj-{uuid.uuid4().hex[:8]}"
_ENG_PARAMS  = {
    "text": (
        "Open engineering design project for machine 'Line 4 Press': "
        "Component 'Main cam follower bearing' is a chronic high-failure point — "
        "14 failures recorded, MTBF 312.5 hours. "
        "Known failure modes: overheating, lubricant starvation. Priority: high. "
        f"ForgeOps engineering project ID: {_ENG_PROJ_ID}."
    ),
    "context": {
        "source":         "forgeops_engineering",
        "project_id":     _ENG_PROJ_ID,
        "machine_id":     "machine-test-001",
        "component_id":   "component-test-001",
        "component_name": "Main cam follower bearing",
        "failure_count":  14,
        "mtbf_hours":     312.5,
        "priority":       "high",
        "job_id":         _ENG_JOB_ID,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
#  Group A — Fabrication brief inbound (5 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestA_FabricationBriefInbound(unittest.TestCase):

    def setUp(self):
        _fab_jobs.clear()
        _eng_jobs.clear()
        _open_docs.clear()
        # Remove any previous queue files from this temp dir
        for f in Path(_TMP_QUEUE).glob("*.json"):
            f.unlink(missing_ok=True)
        self.engine = ForgeOpsBridgeEngine()

    def test_A1_inbound_handler_returns_accepted(self):
        """_handle_forgeops_inbound returns status=accepted for a fabrication brief."""
        result = _handle_forgeops_inbound(_FAB_PARAMS)
        self.assertEqual(result.get("status"), "accepted",
                         f"Expected 'accepted', got: {result}")

    def test_A2_inbound_creates_job_record(self):
        """Accepted fabrication brief creates an entry in _fab_jobs."""
        _handle_forgeops_inbound(_FAB_PARAMS)
        self.assertIn(_FAB_JOB_ID, _fab_jobs,
                      "_fab_jobs should contain the accepted job_id")

    def test_A3_queue_file_written(self):
        """A queue JSON file is created in forgeops_queue/ for the accepted brief."""
        _handle_forgeops_inbound(_FAB_PARAMS)
        queue_files = list(Path(_TMP_QUEUE).glob("fab_*.json"))
        self.assertGreater(len(queue_files), 0,
                           "Expected at least one fab_*.json in the queue directory")

    def test_A4_status_pending_before_open(self):
        """get_fabrication_status returns status=pending before the brief is opened."""
        _handle_forgeops_inbound(_FAB_PARAMS)
        result = _run(self.engine.rpc_handlers()["forgeops.get_fabrication_status"](
            {"job_id": _FAB_JOB_ID}
        ))
        status = result.get("status") or result.get("result", {}).get("status", "")
        self.assertEqual(status, "pending",
                         f"Status before opening should be 'pending', got: {result}")

    def test_A5_open_brief_moves_to_in_progress(self):
        """forgeops.open_brief transitions a fabrication job to in_progress."""
        _handle_forgeops_inbound(_FAB_PARAMS)
        # Re-init the engine so it picks up the queue file that was just written
        engine = ForgeOpsBridgeEngine()
        result = _run(engine.rpc_handlers()["forgeops.open_brief"](
            {"job_id": _FAB_JOB_ID, "engineer": "test.engineer"}
        ))
        ok = result.get("ok") or result.get("result", {}).get("ok", False)
        self.assertTrue(ok, f"open_brief should return ok=True, got: {result}")
        # Status should now be in_progress
        status_result = _run(engine.rpc_handlers()["forgeops.get_fabrication_status"](
            {"job_id": _FAB_JOB_ID}
        ))
        status = (status_result.get("status")
                  or status_result.get("result", {}).get("status", ""))
        self.assertEqual(status, "in_progress",
                         f"Status after open_brief should be 'in_progress', got: {status_result}")

# ─────────────────────────────────────────────────────────────────────────────
#  Group B — Engineering brief inbound (5 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestB_EngineeringBriefInbound(unittest.TestCase):

    def setUp(self):
        _fab_jobs.clear()
        _eng_jobs.clear()
        _open_docs.clear()
        for f in Path(_TMP_QUEUE).glob("*.json"):
            f.unlink(missing_ok=True)
        self.engine = ForgeOpsBridgeEngine()

    def test_B1_engineering_brief_accepted(self):
        """_handle_forgeops_inbound returns status=accepted for an engineering brief."""
        result = _handle_forgeops_inbound(_ENG_PARAMS)
        self.assertEqual(result.get("status"), "accepted",
                         f"Expected 'accepted', got: {result}")

    def test_B2_creates_eng_job_record(self):
        """Accepted engineering brief creates an entry in _eng_jobs."""
        _handle_forgeops_inbound(_ENG_PARAMS)
        self.assertIn(_ENG_JOB_ID, _eng_jobs,
                      "_eng_jobs should contain the accepted job_id")

    def test_B3_eng_queue_file_written(self):
        """A queue JSON file is written to forgeops_queue/ for an engineering brief."""
        _handle_forgeops_inbound(_ENG_PARAMS)
        queue_files = list(Path(_TMP_QUEUE).glob("eng_*.json"))
        self.assertGreater(len(queue_files), 0,
                           "Expected at least one eng_*.json in queue")

    def test_B4_engineering_status_pending(self):
        """get_engineering_status returns pending before the brief is opened."""
        _handle_forgeops_inbound(_ENG_PARAMS)
        result = _run(self.engine.rpc_handlers()["forgeops.get_engineering_status"](
            {"job_id": _ENG_JOB_ID}
        ))
        status = result.get("status") or result.get("result", {}).get("status", "")
        self.assertEqual(status, "pending",
                         f"Status should be 'pending', got: {result}")

    def test_B5_engineering_brief_has_component_context(self):
        """Accepted engineering brief records component_name in the job record."""
        _handle_forgeops_inbound(_ENG_PARAMS)
        rec = _eng_jobs.get(_ENG_JOB_ID, {})
        self.assertEqual(rec.get("component_name"), "Main cam follower bearing",
                         f"component_name should be set in the job record: {rec}")

# ─────────────────────────────────────────────────────────────────────────────
#  Group C — design_complete closes the loop (5 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestC_DesignComplete(unittest.TestCase):

    _JOB_ID  = f"job-{uuid.uuid4().hex[:8]}"
    _PART    = "PART-COMPLETE-9100"

    def setUp(self):
        _fab_jobs.clear()
        _eng_jobs.clear()
        _open_docs.clear()
        for f in Path(_TMP_QUEUE).glob("*.json"):
            f.unlink(missing_ok=True)
        self.engine = ForgeOpsBridgeEngine()
        # Seed a fab job directly so design_complete has something to close
        _fab_jobs[self._JOB_ID] = {
            "job_id":      self._JOB_ID,
            "part_number": self._PART,
            "source":      "forgeops_obsolescence",
            "status":      "in_progress",
            "session_id":  str(uuid.uuid4()),
            "engineer":    "test.engineer",
        }

    def test_C1_design_complete_returns_ok(self):
        """forgeops.design_complete returns ok=True."""
        result = _run(self.engine.rpc_handlers()["forgeops.design_complete"]({
            "job_id":      self._JOB_ID,
            "source":      "forgeops_obsolescence",
            "part_number": self._PART,
            "session_id":  "session-xyz",
            "bom": [{"part": self._PART, "description": "Coolant coupling",
                     "material": "304 SS", "qty": 1}],
            "drawing_path": f"/ForgeCAD/drawings/{self._PART}_RevA.pdf",
            "step_path":    f"/ForgeCAD/models/{self._PART}_RevA.step",
        }))
        ok = result.get("ok") or result.get("result", {}).get("ok", False)
        self.assertTrue(ok, f"design_complete should return ok=True, got: {result}")

    def test_C2_status_becomes_complete(self):
        """Job status transitions to 'complete' after design_complete is called."""
        _run(self.engine.rpc_handlers()["forgeops.design_complete"]({
            "job_id":      self._JOB_ID,
            "source":      "forgeops_obsolescence",
            "part_number": self._PART,
            "session_id":  "session-xyz",
            "bom": [],
        }))
        result = _run(self.engine.rpc_handlers()["forgeops.get_fabrication_status"](
            {"job_id": self._JOB_ID}
        ))
        status = result.get("status") or result.get("result", {}).get("status", "")
        self.assertEqual(status, "complete",
                         f"Status should be 'complete', got: {result}")

    def test_C3_bom_is_stored(self):
        """design_complete stores the BOM in the job record."""
        bom = [{"part": self._PART, "material": "304 SS", "qty": 1}]
        _run(self.engine.rpc_handlers()["forgeops.design_complete"]({
            "job_id": self._JOB_ID,
            "source": "forgeops_obsolescence",
            "part_number": self._PART,
            "bom": bom,
        }))
        rec = _fab_jobs.get(self._JOB_ID, {})
        stored_bom = rec.get("bom") or rec.get("result", {}).get("bom")
        self.assertEqual(stored_bom, bom,
                         f"BOM should be stored in the job record: {rec}")

    def test_C4_drawing_path_stored(self):
        """design_complete records the drawing_path."""
        drawing = f"/ForgeCAD/drawings/{self._PART}_RevA.pdf"
        _run(self.engine.rpc_handlers()["forgeops.design_complete"]({
            "job_id": self._JOB_ID,
            "source": "forgeops_obsolescence",
            "part_number": self._PART,
            "drawing_path": drawing,
        }))
        rec = _fab_jobs.get(self._JOB_ID, {})
        self.assertEqual(rec.get("drawing_path"), drawing,
                         f"drawing_path should be stored: {rec}")

    def test_C5_design_complete_unknown_job_graceful(self):
        """design_complete with an unknown job_id is handled gracefully — no exception raised.

        The engine logs a warning but still returns a dict response (ok=True or error).
        This test verifies the method does not raise rather than checking ok/error polarity,
        because the bridge intentionally accepts unknown jobs without hard-failing so that
        ForgeOps doesn't have to deal with error propagation on a fire-and-forget path.
        """
        try:
            result = _run(self.engine.rpc_handlers()["forgeops.design_complete"]({
                "job_id":      "job-does-not-exist",
                "source":      "forgeops_obsolescence",
                "part_number": "PART-UNKNOWN",
            }))
            self.assertIsInstance(result, dict,
                                  "design_complete should always return a dict, never raise")
        except Exception as exc:
            self.fail(f"design_complete raised unexpectedly for unknown job: {exc}")

# ─────────────────────────────────────────────────────────────────────────────
#  Group D — list_pending_briefs (5 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestD_ListPendingBriefs(unittest.TestCase):

    def setUp(self):
        _fab_jobs.clear()
        _eng_jobs.clear()
        _open_docs.clear()
        for f in Path(_TMP_QUEUE).glob("*.json"):
            f.unlink(missing_ok=True)
        self.engine = ForgeOpsBridgeEngine()

    def test_D1_empty_queue_returns_empty_list(self):
        """list_pending_briefs returns [] when no queue files exist."""
        result = _run(self.engine.rpc_handlers()["forgeops.list_pending_briefs"]({}))
        briefs = result if isinstance(result, list) else result.get("briefs", result.get("result", []))
        self.assertEqual(briefs, [],
                         f"Empty queue should return [], got: {result}")

    def test_D2_fab_brief_appears_in_list(self):
        """A pending fabrication brief appears in list_pending_briefs."""
        _handle_forgeops_inbound(_FAB_PARAMS)
        result = _run(self.engine.rpc_handlers()["forgeops.list_pending_briefs"]({}))
        briefs = result if isinstance(result, list) else result.get("briefs", result.get("result", []))
        self.assertGreater(len(briefs), 0,
                           f"At least one pending brief expected, got: {result}")

    def test_D3_eng_brief_appears_in_list(self):
        """A pending engineering brief appears in list_pending_briefs."""
        _handle_forgeops_inbound(_ENG_PARAMS)
        result = _run(self.engine.rpc_handlers()["forgeops.list_pending_briefs"]({}))
        briefs = result if isinstance(result, list) else result.get("briefs", result.get("result", []))
        self.assertGreater(len(briefs), 0,
                           f"Engineering brief should appear in list: {result}")

    def test_D4_both_briefs_counted(self):
        """Both a fab and an eng brief appear when both are pending."""
        _handle_forgeops_inbound(_FAB_PARAMS)
        _handle_forgeops_inbound(_ENG_PARAMS)
        result = _run(self.engine.rpc_handlers()["forgeops.list_pending_briefs"]({}))
        briefs = result if isinstance(result, list) else result.get("briefs", result.get("result", []))
        self.assertGreaterEqual(len(briefs), 2,
                                f"Both briefs should be in list, got: {result}")

    def test_D5_list_returns_job_ids(self):
        """Each entry in the pending list exposes a job_id field."""
        _handle_forgeops_inbound(_FAB_PARAMS)
        result = _run(self.engine.rpc_handlers()["forgeops.list_pending_briefs"]({}))
        briefs = result if isinstance(result, list) else result.get("briefs", result.get("result", []))
        for brief in briefs:
            self.assertIn("job_id", brief,
                          f"Each pending brief should have a job_id key: {brief}")

# ─────────────────────────────────────────────────────────────────────────────
#  Group E — get_part_dimensions (5 tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestE_GetPartDimensions(unittest.TestCase):

    def setUp(self):
        _fab_jobs.clear()
        _eng_jobs.clear()
        _open_docs.clear()
        for f in Path(_TMP_QUEUE).glob("*.json"):
            f.unlink(missing_ok=True)
        self.engine = ForgeOpsBridgeEngine()

    def test_E1_unknown_part_returns_ok_false(self):
        """get_part_dimensions for an unknown part returns ok=False."""
        result = _run(self.engine.rpc_handlers()["forgeops.get_part_dimensions"]({
            "part_number": "PART-DOES-NOT-EXIST-99"
        }))
        ok = result.get("ok")
        self.assertFalse(ok,
                         f"Unknown part should return ok=False, got: {result}")

    def test_E2_dimensions_list_present_in_fallback(self):
        """Even when the part is not found, the response includes a 'dimensions' key."""
        result = _run(self.engine.rpc_handlers()["forgeops.get_part_dimensions"]({
            "part_number": "PART-MISSING"
        }))
        self.assertIn("dimensions", result,
                      f"Response must always include 'dimensions' key: {result}")

    def test_E3_fab_brief_dimensions_returned(self):
        """Part dimensions from an accepted fabrication brief are returned."""
        _handle_forgeops_inbound(_FAB_PARAMS)
        # Re-init engine so it loads the queue file written by the inbound handler
        engine = ForgeOpsBridgeEngine()
        result = _run(engine.rpc_handlers()["forgeops.get_part_dimensions"]({
            "part_number": _FAB_PART_NUM
        }))
        self.assertTrue(result.get("ok"),
                        f"Expected ok=True for known part, got: {result}")
        dims = result.get("dimensions", [])
        self.assertGreater(len(dims), 0,
                           f"Should return at least one dimension, got: {result}")

    def test_E4_dimension_entries_have_required_keys(self):
        """Each dimension entry has all ForgeOps inspection_fixture required keys."""
        _handle_forgeops_inbound(_FAB_PARAMS)
        result = _run(self.engine.rpc_handlers()["forgeops.get_part_dimensions"]({
            "part_number": _FAB_PART_NUM
        }))
        dims = result.get("dimensions", [])
        required_keys = {"name", "nominal_mm", "tol_plus_mm", "tol_minus_mm",
                         "drawing_ref", "dim_type"}
        for dim in dims:
            missing = required_keys - dim.keys()
            self.assertEqual(missing, set(),
                             f"Dimension entry missing keys {missing}: {dim}")

    def test_E5_dim_type_values_are_valid(self):
        """dim_type values are from the ForgeOps-accepted set."""
        _handle_forgeops_inbound(_FAB_PARAMS)
        result = _run(self.engine.rpc_handlers()["forgeops.get_part_dimensions"]({
            "part_number": _FAB_PART_NUM
        }))
        valid_types = {"edge_caliper", "circle_finder", "blob_extent", "angle_measure"}
        for dim in result.get("dimensions", []):
            self.assertIn(dim.get("dim_type"), valid_types,
                          f"dim_type '{dim.get('dim_type')}' not in valid set: {dim}")

# ─────────────────────────────────────────────────────────────────────────────
#  Teardown — restore queue directory
# ─────────────────────────────────────────────────────────────────────────────

def tearDownModule():
    _bridge_mod._QUEUE_DIR = _orig_queue
    import shutil

    shutil.rmtree(_TMP_QUEUE, ignore_errors=True)

if __name__ == "__main__":
    unittest.main(verbosity=2)
