"""
test_82_toolpath_postproc.py — Sprint 55 tests for toolpath.post_process
promoted from stub → real via PostProcessorRegistry (12 controller dialects).

Coverage
--------
  A — basics:      ok, required keys, elapsed > 0, nc_code non-empty          (4 tests)
  B — controllers: Fanuc, Haas, Siemens 840D, generic each produce ok output  (4 tests)
  C — strategies:  pocket, drill, contour, bore all produce nc_code            (4 tests)
  D — nc content:  G00 rapid present, G01 linear present, spindle M03 present  (3 tests)
  E — line nums:   line_count > 0, n_moves > 0, nc_code has multiple lines     (3 tests)
  F — aliases:     "fanuc"/"haas"/"siemens" aliases resolve to correct machine  (3 tests)
  G — edge cases:  unknown controller falls back gracefully, bore strategy ok,
                   label param appears in header                                (3 tests)
"""

from __future__ import annotations

import pytest

from forgecad.cam.toolpath_postproc import post_process_toolpath

pytestmark = [pytest.mark.forgekernel_only]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _pocket(controller="fanuc", w=50, h=50, depth=5, tool_d=6.0):
    return {
        "controller":    controller,
        "strategy":      "pocket",
        "tool_diameter": tool_d,
        "geometry":      {"bbox": (0, 0, w, h), "depth": depth},
    }


def _drill(controller="fanuc"):
    return {
        "controller":    controller,
        "strategy":      "drill",
        "tool_diameter": 8.0,
        "geometry":      {"holes": [(10, 10), (30, 10), (30, 30)], "depth": 15},
    }


def _contour(controller="fanuc"):
    return {
        "controller": controller,
        "strategy":   "contour",
        "tool_diameter": 6.0,
        "geometry": {"profile": [(0,0),(50,0),(50,50),(0,50),(0,0)], "depth": 8},
    }


def _bore(controller="fanuc"):
    return {
        "controller":    controller,
        "strategy":      "bore",
        "tool_diameter": 10.0,
        "geometry":      {"cx": 25, "cy": 25, "depth": 20},
    }


# ──────────────────────────────────────────────────────────────────────────────
# Group A — basics
# ──────────────────────────────────────────────────────────────────────────────

def test_A1_returns_ok():
    r = post_process_toolpath(_pocket())
    assert r["ok"] is True


def test_A2_required_keys_present():
    r = post_process_toolpath(_pocket())
    for key in ("nc_code", "line_count", "controller", "machine_id",
                "machine_name", "file_extension", "n_moves", "elapsed_s"):
        assert key in r, f"missing key: {key}"


def test_A3_elapsed_positive():
    r = post_process_toolpath(_pocket())
    assert r["elapsed_s"] > 0


def test_A4_nc_code_non_empty():
    r = post_process_toolpath(_pocket())
    assert len(r["nc_code"]) > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group B — controllers
# ──────────────────────────────────────────────────────────────────────────────

def test_B1_fanuc_produces_output():
    r = post_process_toolpath(_pocket("fanuc"))
    assert r["ok"] is True
    assert "fanuc" in r["machine_name"].lower() or "0i" in r["machine_name"].lower()


def test_B2_haas_produces_output():
    r = post_process_toolpath(_pocket("haas"))
    assert r["ok"] is True
    assert "haas" in r["machine_name"].lower()


def test_B3_siemens_840d_produces_output():
    r = post_process_toolpath(_pocket("siemens_840d"))
    assert r["ok"] is True
    assert "840" in r["machine_name"] or "siemens" in r["machine_name"].lower()


def test_B4_generic_produces_output():
    r = post_process_toolpath(_pocket("generic"))
    assert r["ok"] is True


# ──────────────────────────────────────────────────────────────────────────────
# Group C — strategies
# ──────────────────────────────────────────────────────────────────────────────

def test_C1_pocket_strategy():
    r = post_process_toolpath(_pocket())
    assert r["ok"] is True
    assert r["n_moves"] > 0


def test_C2_drill_strategy():
    r = post_process_toolpath(_drill())
    assert r["ok"] is True
    assert r["n_moves"] > 0


def test_C3_contour_strategy():
    r = post_process_toolpath(_contour())
    assert r["ok"] is True
    assert r["n_moves"] > 0


def test_C4_bore_strategy():
    r = post_process_toolpath(_bore())
    assert r["ok"] is True
    assert r["n_moves"] > 0


# ──────────────────────────────────────────────────────────────────────────────
# Group D — NC code content
# ──────────────────────────────────────────────────────────────────────────────

def test_D1_rapid_move_G00_present():
    """NC code for a pocket must contain rapid (G00 or G0) moves."""
    r = post_process_toolpath(_pocket())
    nc = r["nc_code"]
    assert "G00" in nc or "G0 " in nc or "G0\n" in nc, "No G00/G0 rapid found"


def test_D2_linear_move_G01_present():
    """NC code must contain linear (G01 or G1) feed moves."""
    r = post_process_toolpath(_pocket())
    nc = r["nc_code"]
    assert "G01" in nc or "G1 " in nc or "G1\n" in nc, "No G01/G1 linear found"


def test_D3_spindle_on_present():
    """NC code must start the spindle (M03, M3, S command, or SPOS)."""
    r = post_process_toolpath(_pocket())
    nc = r["nc_code"]
    has_spindle = any(tok in nc for tok in ("M03", "M3 ", "M3\n", "SPOS", "M04", "M4 "))
    assert has_spindle, "No spindle start command found"


# ──────────────────────────────────────────────────────────────────────────────
# Group E — line counts and move counts
# ──────────────────────────────────────────────────────────────────────────────

def test_E1_line_count_positive():
    r = post_process_toolpath(_pocket())
    assert r["line_count"] > 0


def test_E2_n_moves_positive():
    r = post_process_toolpath(_pocket())
    assert r["n_moves"] > 0


def test_E3_larger_pocket_more_lines():
    """A wider pocket with more passes should produce more NC lines."""
    r_small = post_process_toolpath(_pocket(w=20, h=20))
    r_large = post_process_toolpath(_pocket(w=80, h=80))
    assert r_large["line_count"] >= r_small["line_count"]


# ──────────────────────────────────────────────────────────────────────────────
# Group F — controller aliases
# ──────────────────────────────────────────────────────────────────────────────

def test_F1_fanuc_alias_resolves():
    """Short alias 'fanuc' resolves to the Fanuc 0i/30i controller."""
    r = post_process_toolpath(_pocket("fanuc"))
    assert r["ok"] is True
    assert "fanuc" in r["machine_id"].lower()


def test_F2_haas_alias_resolves():
    """Short alias 'haas' resolves to haas_vf2."""
    r = post_process_toolpath(_pocket("haas"))
    assert r["machine_id"] == "haas_vf2"


def test_F3_siemens_aliases_consistent():
    """'siemens' and 'siemens_840d' produce output from the same machine."""
    r1 = post_process_toolpath(_pocket("siemens"))
    r2 = post_process_toolpath(_pocket("siemens_840d"))
    assert r1["machine_id"] == r2["machine_id"]


# ──────────────────────────────────────────────────────────────────────────────
# Group G — edge cases
# ──────────────────────────────────────────────────────────────────────────────

def test_G1_unknown_controller_falls_back():
    """Unknown controller name falls back to generic_3axis gracefully."""
    r = post_process_toolpath({
        "controller": "xyzzy_cnc_2000",
        "strategy": "pocket",
        "geometry": {"bbox": (0, 0, 30, 30), "depth": 5},
    })
    assert r["ok"] is True
    assert "generic" in r["machine_id"].lower()


def test_G2_label_appears_in_header():
    """Custom label param should appear somewhere in the NC program."""
    r = post_process_toolpath({**_pocket(), "label": "WIDGET_TOP"})
    assert r["ok"] is True
    assert "WIDGET_TOP" in r["nc_code"] or "WIDGET" in r["nc_code"]


def test_G3_file_extension_varies_by_controller():
    """Different controllers should produce different file extensions."""
    r_fanuc = post_process_toolpath(_pocket("fanuc"))
    r_haas  = post_process_toolpath(_pocket("haas"))
    r_sim   = post_process_toolpath(_pocket("siemens"))
    # At least two of the three should differ (Fanuc .tap vs Haas .nc vs Siemens .mpf)
    exts = {r_fanuc["file_extension"], r_haas["file_extension"], r_sim["file_extension"]}
    assert len(exts) >= 2, f"All controllers same extension: {exts}"
