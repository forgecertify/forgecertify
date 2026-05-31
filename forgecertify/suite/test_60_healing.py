"""
test_60_healing.py — Sprint 33 stub-awareness tests for forge_kernel_healing.py

Coverage:
  A — ForgeKernelHealer instantiation and attributes (4 tests)
  B — heal() without OCC: returns (shape, HealingReport), is_valid=False, warning set (5 tests)
  C — check() without OCC: returns HealingReport, is_valid=False, warning set (4 tests)
  D — HealingReport dataclass fields and defaults (4 tests)
  E — HealingStage enum completeness (3 tests)
  F — heal_stage() without OCC returns shape unchanged (3 tests)
  G — tolerance and aggressive settings (3 tests)

All tests are OCC-free: they verify the no-OCC code path behaves correctly and
returns a well-structured HealingReport rather than silently failing or raising.

Sprint 33 remediation note (parity matrix):
  forge_kernel_healing is OCC-tier only. Without OCC the heal() and check() paths
  return the shape unmodified and set is_valid=False with an explanatory warning.
  This test suite verifies that contract and confirms the module ships a correct
  stub-awareness posture (never claims valid, never crashes).
"""

from __future__ import annotations

import time
import pytest

from forgecad.kernel.forge_kernel_healing import (
    ForgeKernelHealer,
    HealingReport,
    HealingStage,
)

pytestmark = [pytest.mark.forgekernel_only]

# ---------------------------------------------------------------------------
# Sentinel shape object — stands in for any OCC shape handle.
# ---------------------------------------------------------------------------

class _SentinelShape:
    """Minimal stand-in for an OCC TopoDS_Shape — carries no geometry."""
    identity = "sentinel"


_SHAPE = _SentinelShape()


# ---------------------------------------------------------------------------
# Group A — Instantiation
# ---------------------------------------------------------------------------

def test_A1_healer_instantiates_default():
    """ForgeKernelHealer() constructs with default tolerance=0.01."""
    h = ForgeKernelHealer()
    assert h is not None
    assert h.tolerance == pytest.approx(0.01)


def test_A2_healer_custom_tolerance():
    """ForgeKernelHealer(tolerance=0.001) stores the value."""
    h = ForgeKernelHealer(tolerance=0.001)
    assert h.tolerance == pytest.approx(0.001)


def test_A3_healer_aggressive_flag():
    """aggressive=True is stored correctly."""
    h = ForgeKernelHealer(aggressive=True)
    assert h.aggressive is True


def test_A4_healer_occ_flag_is_bool():
    """_occ_available is a bool (True if OCC installed, False otherwise)."""
    h = ForgeKernelHealer()
    assert isinstance(h._occ_available, bool)


# ---------------------------------------------------------------------------
# Group B — heal() without OCC
# ---------------------------------------------------------------------------

def _healer_no_occ() -> ForgeKernelHealer:
    """Return a healer with _occ_available forced False."""
    h = ForgeKernelHealer()
    h._occ_available = False
    return h


def test_B1_heal_returns_two_tuple():
    """heal() returns a 2-tuple (shape, HealingReport)."""
    h = _healer_no_occ()
    result = h.heal(_SHAPE)
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_B2_heal_shape_returned_unmodified():
    """Without OCC the original shape object is returned unchanged."""
    h = _healer_no_occ()
    returned_shape, _ = h.heal(_SHAPE)
    assert returned_shape is _SHAPE


def test_B3_heal_report_is_valid_false():
    """HealingReport.is_valid is False when OCC is absent."""
    h = _healer_no_occ()
    _, report = h.heal(_SHAPE)
    assert report.is_valid is False


def test_B4_heal_report_has_warning():
    """HealingReport.warnings is non-empty and mentions OCC."""
    h = _healer_no_occ()
    _, report = h.heal(_SHAPE)
    assert len(report.warnings) > 0
    combined = " ".join(report.warnings).lower()
    assert "occ" in combined


def test_B5_heal_report_time_ms_non_negative():
    """HealingReport.time_ms is set and ≥ 0."""
    h = _healer_no_occ()
    _, report = h.heal(_SHAPE)
    assert report.time_ms >= 0.0


# ---------------------------------------------------------------------------
# Group C — check() without OCC
# ---------------------------------------------------------------------------

def test_C1_check_returns_healing_report():
    """check() returns a HealingReport instance."""
    h = _healer_no_occ()
    report = h.check(_SHAPE)
    assert isinstance(report, HealingReport)


def test_C2_check_is_valid_false():
    """check() returns is_valid=False without OCC."""
    h = _healer_no_occ()
    report = h.check(_SHAPE)
    assert report.is_valid is False


def test_C3_check_has_warning():
    """check() populates warnings mentioning OCC or validity."""
    h = _healer_no_occ()
    report = h.check(_SHAPE)
    assert len(report.warnings) > 0


def test_C4_check_does_not_raise():
    """check() with arbitrary non-OCC object never raises."""
    h = _healer_no_occ()
    try:
        report = h.check(None)
        assert isinstance(report, HealingReport)
    except Exception:
        pytest.fail("check() raised unexpectedly on non-OCC input")


# ---------------------------------------------------------------------------
# Group D — HealingReport dataclass
# ---------------------------------------------------------------------------

def test_D1_healing_report_default_fields():
    """HealingReport() constructs with correct defaults."""
    r = HealingReport(is_valid=True)
    assert r.is_valid is True
    assert r.stages_applied == []
    assert r.errors_before == 0
    assert r.errors_after == 0
    assert r.warnings == []


def test_D2_healing_report_tolerance_field():
    """HealingReport stores tolerance_used."""
    r = HealingReport(is_valid=False, tolerance_used=0.005)
    assert r.tolerance_used == pytest.approx(0.005)


def test_D3_healing_report_time_ms_field():
    """HealingReport stores time_ms."""
    r = HealingReport(is_valid=False, time_ms=12.5)
    assert r.time_ms == pytest.approx(12.5)


def test_D4_healing_report_stages_populated():
    """stages_applied list stores stage names."""
    r = HealingReport(is_valid=True, stages_applied=["tolerance_relaxation"])
    assert "tolerance_relaxation" in r.stages_applied


# ---------------------------------------------------------------------------
# Group E — HealingStage enum
# ---------------------------------------------------------------------------

def test_E1_healing_stage_all_seven_values():
    """HealingStage has the 7 documented stages."""
    expected = {
        "tolerance_relaxation",
        "wire_healing",
        "face_healing",
        "shell_sewing",
        "small_feature_removal",
        "normal_unification",
        "brep_check",
    }
    actual = {s.value for s in HealingStage}
    assert expected == actual


def test_E2_healing_stage_tolerance_member():
    """HealingStage.TOLERANCE is accessible and has correct value."""
    assert HealingStage.TOLERANCE.value == "tolerance_relaxation"


def test_E3_healing_stage_check_member():
    """HealingStage.CHECK is accessible and has correct value."""
    assert HealingStage.CHECK.value == "brep_check"


# ---------------------------------------------------------------------------
# Group F — heal_stage() without OCC
# ---------------------------------------------------------------------------

def test_F1_heal_stage_tolerance_returns_shape():
    """heal_stage(TOLERANCE) returns original shape without OCC."""
    h = _healer_no_occ()
    result = h.heal_stage(_SHAPE, HealingStage.TOLERANCE)
    assert result is _SHAPE


def test_F2_heal_stage_wire_returns_shape():
    """heal_stage(WIRE) returns original shape without OCC."""
    h = _healer_no_occ()
    result = h.heal_stage(_SHAPE, HealingStage.WIRE)
    assert result is _SHAPE


def test_F3_heal_stage_all_return_shape():
    """All 7 heal_stage calls return shape unchanged without OCC."""
    h = _healer_no_occ()
    for stage in HealingStage:
        result = h.heal_stage(_SHAPE, stage)
        assert result is _SHAPE, f"heal_stage({stage}) did not return original shape"


# ---------------------------------------------------------------------------
# Group G — Tolerance and aggressive settings
# ---------------------------------------------------------------------------

def test_G1_tight_tolerance_stored():
    """Very tight tolerance is stored without modification."""
    h = ForgeKernelHealer(tolerance=1e-7)
    assert h.tolerance == pytest.approx(1e-7)


def test_G2_aggressive_default_false():
    """aggressive defaults to False."""
    h = ForgeKernelHealer()
    assert h.aggressive is False


def test_G3_heal_report_tolerance_matches_healer():
    """HealingReport.tolerance_used matches the healer's tolerance."""
    h = _healer_no_occ()
    h.tolerance = 0.005
    _, report = h.heal(_SHAPE)
    assert report.tolerance_used == pytest.approx(0.005)
