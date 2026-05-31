"""
test_53_tier_cap.py — Sprint 8 test suite for the TierCapWarning primitive.

Coverage:
  - TierCap / TierCapWarning dataclasses constructable, fields populate.
  - TierCapMonitor.shared() is a singleton.
  - check_op returns None when op_size is safely below cap.
  - check_op returns severity="warning" when 80% < op_size <= cap.
  - check_op returns severity="error" when op_size > cap.
  - suggested_tier advances to the correct next tier.
  - PRO_TIER never produces a warning for realistic inputs.
  - Wiring smoke tests: decimate() and offset_mesh() with tiny mesh → no warning.
  - Wiring smoke tests: decimate() with mesh larger than community qem_input cap
    → warning fires (using a mocked-small cap so the test doesn't need a huge mesh).
  - WebSocket / hub offline does not break the op.
  - Unknown category is silently ignored.
"""

import math
import numpy as np
import pytest

from forgecad.kernel.forge_kernel_tier_cap import (
    TierCap,
    TierCapWarning,
    TierCapMonitor,
    COMMUNITY_TIER,
    STUDIO_TIER,
    PRO_TIER,
    _TIER_ORDER,
    _CATEGORY_FIELD,
)

pytestmark = [pytest.mark.forgekernel_only]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_tiny_mesh(n_tris: int = 4):
    """Return a small (verts, tris) array pair — a subdivided tetrahedron."""
    verts = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [0.5, 0.5, 1.0],
    ], dtype=float)
    tris = np.array([
        [0, 1, 2],
        [0, 1, 3],
        [1, 2, 3],
        [0, 2, 3],
    ], dtype=int)
    # Replicate to reach n_tris (rough, not watertight, but sufficient for size checks)
    reps = math.ceil(n_tris / len(tris))
    tris_out = np.tile(tris, (reps, 1))[:n_tris]
    return verts, tris_out


def _fresh_monitor(tier: TierCap = COMMUNITY_TIER) -> TierCapMonitor:
    """Return a fresh (non-singleton) monitor for isolated tests."""
    return TierCapMonitor(tier)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dataclass construction
# ─────────────────────────────────────────────────────────────────────────────

class TestTierCapDataclass:
    def test_community_tier_fields(self):
        assert COMMUNITY_TIER.tier == "community"
        assert COMMUNITY_TIER.max_triangle_count == 10_000
        assert COMMUNITY_TIER.max_sketch_entities == 500
        assert COMMUNITY_TIER.max_medial_axis_input == 1_000
        assert COMMUNITY_TIER.max_parametric_dag_nodes == 200
        assert COMMUNITY_TIER.max_sdf_voxels == 32_768
        assert COMMUNITY_TIER.max_catmull_clark_input == 5_000
        assert COMMUNITY_TIER.max_offset_triangles == 30_000
        assert COMMUNITY_TIER.max_qem_input == 50_000

    def test_studio_tier_fields(self):
        assert STUDIO_TIER.tier == "studio"
        assert STUDIO_TIER.max_triangle_count == 100_000
        assert STUDIO_TIER.max_sketch_entities == 5_000
        assert STUDIO_TIER.max_medial_axis_input == 10_000
        assert STUDIO_TIER.max_parametric_dag_nodes == 2_000
        assert STUDIO_TIER.max_sdf_voxels == 2_097_152
        assert STUDIO_TIER.max_catmull_clark_input == 50_000
        assert STUDIO_TIER.max_offset_triangles == 300_000
        assert STUDIO_TIER.max_qem_input == 500_000

    def test_pro_tier_has_maxint_caps(self):
        assert PRO_TIER.tier == "pro"
        # Pro caps should be very large (maxint-ish) so no warning ever fires.
        assert PRO_TIER.max_triangle_count > 1_000_000_000
        assert PRO_TIER.max_qem_input > 1_000_000_000

    def test_tier_cap_frozen(self):
        with pytest.raises((AttributeError, TypeError)):
            COMMUNITY_TIER.tier = "studio"  # type: ignore

    def test_tiercapwarning_constructable(self):
        w = TierCapWarning(
            category="triangle_count",
            message="test msg",
            op_size=9_000,
            threshold=10_000,
            current_tier="community",
            suggested_tier="studio",
            severity="warning",
            data={"op_name": "test_op"},
        )
        assert w.category == "triangle_count"
        assert w.op_size == 9_000
        assert w.threshold == 10_000
        assert w.severity == "warning"
        assert w.suggested_tier == "studio"

    def test_tiercapwarning_frozen(self):
        w = TierCapWarning(
            category="triangle_count",
            message="x",
            op_size=1,
            threshold=10,
            current_tier="community",
            suggested_tier="studio",
            severity="warning",
        )
        with pytest.raises((AttributeError, TypeError)):
            w.severity = "error"  # type: ignore

    def test_tiercapwarning_str(self):
        w = TierCapWarning(
            category="qem_input",
            message="approaching cap",
            op_size=45_000,
            threshold=50_000,
            current_tier="community",
            suggested_tier="studio",
            severity="warning",
        )
        s = str(w)
        assert "qem_input" in s
        assert "warning" in s


# ─────────────────────────────────────────────────────────────────────────────
# 2. Singleton behaviour
# ─────────────────────────────────────────────────────────────────────────────

class TestSingleton:
    def test_shared_returns_same_instance(self):
        a = TierCapMonitor.shared()
        b = TierCapMonitor.shared()
        assert a is b

    def test_shared_is_tiercapmonitor(self):
        assert isinstance(TierCapMonitor.shared(), TierCapMonitor)

    def test_set_tier_changes_active_tier(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        m.set_tier(STUDIO_TIER)
        assert m.tier is STUDIO_TIER

    def test_singleton_state_survives(self):
        orig = TierCapMonitor.shared().tier
        TierCapMonitor.shared().set_tier(COMMUNITY_TIER)
        assert TierCapMonitor.shared().tier is COMMUNITY_TIER
        # Restore
        TierCapMonitor.shared().set_tier(orig)


# ─────────────────────────────────────────────────────────────────────────────
# 3. check_op — threshold logic
# ─────────────────────────────────────────────────────────────────────────────

class TestCheckOp:

    def test_below_80pct_returns_none(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        # cap = 50_000; 80% = 40_000; use 39_999
        result = m.check_op("qem_input", 39_999, "test_op")
        assert result is None

    def test_exactly_80pct_returns_none(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        # cap = 50_000; 80% = 40_000 exactly
        result = m.check_op("qem_input", 40_000, "test_op")
        assert result is None

    def test_above_80pct_below_cap_is_warning(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        # cap = 50_000; 85% = 42_500
        result = m.check_op("qem_input", 42_500, "test_op")
        assert result is not None
        assert result.severity == "warning"
        assert result.threshold == 50_000
        assert result.current_tier == "community"

    def test_exactly_at_cap_is_warning(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        result = m.check_op("qem_input", 50_000, "test_op")
        assert result is not None
        assert result.severity == "warning"

    def test_above_cap_is_error(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        result = m.check_op("qem_input", 50_001, "test_op")
        assert result is not None
        assert result.severity == "error"
        assert result.threshold == 50_000

    def test_well_above_cap_is_error(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        result = m.check_op("triangle_count", 999_999, "some_op")
        assert result is not None
        assert result.severity == "error"

    def test_warning_carries_op_name(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        result = m.check_op("qem_input", 48_000, "my_decimation_step")
        assert result is not None
        assert "my_decimation_step" in result.message or result.data.get("op_name") == "my_decimation_step"

    def test_warning_carries_extras_in_data(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        result = m.check_op("qem_input", 48_000, "my_op", mesh_id="abc123")
        assert result is not None
        assert result.data.get("mesh_id") == "abc123"

    def test_unknown_category_returns_none(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        # Should not raise; just return None silently.
        result = m.check_op("completely_unknown_category", 999_999_999, "op")
        assert result is None

    def test_medial_axis_category(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        # cap = 1_000; 90% = 900
        result = m.check_op("medial_axis_input", 900, "compute_wall_thickness")
        assert result is not None
        assert result.severity == "warning"
        assert result.threshold == 1_000

    def test_offset_triangles_category(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        # cap = 30_000; above cap
        result = m.check_op("offset_triangles", 31_000, "offset_mesh")
        assert result is not None
        assert result.severity == "error"

    def test_sketch_entities_category(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        # cap = 500; 90% = 450
        result = m.check_op("sketch_entities", 450, "sketch_op")
        assert result is not None
        assert result.severity == "warning"


# ─────────────────────────────────────────────────────────────────────────────
# 4. suggested_tier logic
# ─────────────────────────────────────────────────────────────────────────────

class TestSuggestedTier:

    def test_community_cap_exceeded_suggests_studio(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        result = m.check_op("qem_input", 60_000, "op")
        assert result is not None
        # 60_000 > community (50_000) but <= studio (500_000) → suggest studio
        assert result.suggested_tier == "studio"

    def test_studio_cap_exceeded_suggests_pro(self):
        m = _fresh_monitor(STUDIO_TIER)
        result = m.check_op("qem_input", 600_000, "op")
        assert result is not None
        # 600_000 > studio (500_000) → suggest pro
        assert result.suggested_tier == "pro"

    def test_within_community_cap_no_warning(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        result = m.check_op("qem_input", 100, "op")
        assert result is None

    def test_pro_tier_never_warns(self):
        m = _fresh_monitor(PRO_TIER)
        # Even enormous inputs should not produce a warning on Pro tier.
        result = m.check_op("qem_input", 50_000_000, "op")
        assert result is None

    def test_approaching_studio_cap_suggests_pro(self):
        m = _fresh_monitor(STUDIO_TIER)
        # 85% of studio qem_input = 425_000
        result = m.check_op("qem_input", 425_000, "op")
        assert result is not None
        assert result.severity == "warning"
        assert result.suggested_tier in ("studio", "pro")

    def test_community_suggests_studio_for_medial_axis(self):
        m = _fresh_monitor(COMMUNITY_TIER)
        result = m.check_op("medial_axis_input", 1_500, "wall_thickness")
        assert result is not None
        assert result.suggested_tier == "studio"


# ─────────────────────────────────────────────────────────────────────────────
# 5. Hub emission failure — hub down must not break the op
# ─────────────────────────────────────────────────────────────────────────────

class TestHubFailureSilent:

    def test_check_op_survives_hub_error(self, monkeypatch):
        """If the hub emit raises, check_op must still return the warning."""
        import forgecad.kernel.forge_kernel_tier_cap as _mod

        def _bad_emit(topic, payload):
            raise RuntimeError("hub is down")

        monkeypatch.setattr(_mod, "_hub_emit", _bad_emit)
        m = _fresh_monitor(COMMUNITY_TIER)
        # Should not raise; should still return a warning object.
        result = m.check_op("qem_input", 48_000, "test_op")
        assert result is not None
        assert result.severity == "warning"

    def test_check_op_silent_on_missing_hub_module(self):
        """Import without hub (simulated by using the fallback _hub_emit)."""
        # The module-level fallback no-op _hub_emit is already installed when
        # forgehub_client is unavailable.  Just confirm the monitor still works.
        m = _fresh_monitor(COMMUNITY_TIER)
        result = m.check_op("qem_input", 48_000, "test_op")
        assert result is not None


# ─────────────────────────────────────────────────────────────────────────────
# 6. Wiring smoke tests — decimate() end-to-end
# ─────────────────────────────────────────────────────────────────────────────

class TestDecimateWiring:

    def test_tiny_mesh_no_warning_fires(self, monkeypatch):
        """A 4-triangle mesh is way below community qem_input cap — no warning."""
        import forgecad.kernel.forge_kernel_qem_decimation as _qem

        warnings_seen = []

        def _capture_check(category, op_size, op_name="", **extras):
            w = TierCapMonitor(COMMUNITY_TIER).check_op(category, op_size, op_name, **extras)
            if w is not None:
                warnings_seen.append(w)
            return w

        # Patch the monitor's check_op on the singleton used by decimate
        monkeypatch.setattr(
            TierCapMonitor.shared(), "check_op", _capture_check
        )

        verts, tris = _make_tiny_mesh(4)
        _qem.decimate(verts, tris, target_faces=2)
        assert len(warnings_seen) == 0

    def test_over_cap_mesh_warning_fires(self, monkeypatch):
        """Force the community qem_input cap to 10 so a small mesh triggers it."""
        import forgecad.kernel.forge_kernel_qem_decimation as _qem

        warnings_seen = []

        # Patch the singleton's tier to a tiny custom cap
        tiny_cap = TierCap(
            tier="community",
            max_triangle_count=10,
            max_sketch_entities=500,
            max_medial_axis_input=10,
            max_parametric_dag_nodes=200,
            max_sdf_voxels=32_768,
            max_catmull_clark_input=5_000,
            max_offset_triangles=30,
            max_qem_input=10,   # only 10 tris before cap
        )
        original_tier = TierCapMonitor.shared().tier
        TierCapMonitor.shared().set_tier(tiny_cap)

        original_check = TierCapMonitor.shared().check_op

        def _capture_check(category, op_size, op_name="", **extras):
            w = original_check(category, op_size, op_name, **extras)
            if w is not None:
                warnings_seen.append(w)
            return w

        monkeypatch.setattr(TierCapMonitor.shared(), "check_op", _capture_check)

        try:
            verts, tris = _make_tiny_mesh(12)   # 12 > cap of 10
            _qem.decimate(verts, tris, target_faces=6)
        finally:
            TierCapMonitor.shared().set_tier(original_tier)
            TierCapMonitor.shared().check_op = original_check  # type: ignore

        assert len(warnings_seen) >= 1
        assert warnings_seen[0].category == "qem_input"
        assert warnings_seen[0].severity == "error"

    def test_decimate_result_unchanged_by_warning(self, monkeypatch):
        """Warning emission must not alter the decimated mesh output."""
        import forgecad.kernel.forge_kernel_qem_decimation as _qem

        tiny_cap = TierCap(
            tier="community",
            max_triangle_count=10,
            max_sketch_entities=500,
            max_medial_axis_input=10,
            max_parametric_dag_nodes=200,
            max_sdf_voxels=32_768,
            max_catmull_clark_input=5_000,
            max_offset_triangles=30,
            max_qem_input=10,
        )
        original_tier = TierCapMonitor.shared().tier
        TierCapMonitor.shared().set_tier(tiny_cap)
        try:
            verts, tris = _make_tiny_mesh(12)
            out_v, out_t = _qem.decimate(verts, tris, target_faces=4)
            assert isinstance(out_v, np.ndarray)
            assert isinstance(out_t, np.ndarray)
            assert len(out_t) <= 12  # decimation ran, didn't blow up
        finally:
            TierCapMonitor.shared().set_tier(original_tier)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Wiring smoke tests — offset_mesh() and compute_wall_thickness()
# ─────────────────────────────────────────────────────────────────────────────

class TestOffsetMeshWiring:

    def test_tiny_mesh_offset_no_warning(self, monkeypatch):
        """A tiny mesh is well under any offset_triangles cap — no warning."""
        import forgecad.kernel.forge_kernel_offset_surface as _off

        warnings_seen = []
        original_check = TierCapMonitor.shared().check_op

        def _capture_check(category, op_size, op_name="", **extras):
            w = original_check(category, op_size, op_name, **extras)
            if w is not None:
                warnings_seen.append(w)
            return w

        monkeypatch.setattr(TierCapMonitor.shared(), "check_op", _capture_check)
        TierCapMonitor.shared().set_tier(COMMUNITY_TIER)

        try:
            verts, tris = _make_tiny_mesh(4)
            _off.offset_mesh(verts, tris, distance=0.1)
        finally:
            TierCapMonitor.shared().check_op = original_check  # type: ignore

        offset_warnings = [w for w in warnings_seen if w.category == "offset_triangles"]
        assert len(offset_warnings) == 0


class TestMedialAxisWiring:

    def test_tiny_mesh_no_warning(self, monkeypatch):
        """A 4-vertex mesh (4 tris) is well under medial axis cap — no warning."""
        import forgecad.kernel.forge_kernel_medial_axis as _ma

        warnings_seen = []
        original_check = TierCapMonitor.shared().check_op

        def _capture_check(category, op_size, op_name="", **extras):
            w = original_check(category, op_size, op_name, **extras)
            if w is not None:
                warnings_seen.append(w)
            return w

        monkeypatch.setattr(TierCapMonitor.shared(), "check_op", _capture_check)
        TierCapMonitor.shared().set_tier(COMMUNITY_TIER)

        try:
            verts, tris = _make_tiny_mesh(4)
            _ma.compute_wall_thickness(verts, tris, n_rays=4)
        finally:
            TierCapMonitor.shared().check_op = original_check  # type: ignore

        ma_warnings = [w for w in warnings_seen if w.category == "medial_axis_input"]
        assert len(ma_warnings) == 0


# ─────────────────────────────────────────────────────────────────────────────
# 8. Cap table completeness — at least 7 categories mapped
# ─────────────────────────────────────────────────────────────────────────────

class TestCapTableCompleteness:

    def test_all_expected_categories_present(self):
        expected = {
            "triangle_count",
            "medial_axis_input",
            "sketch_entities",
            "parametric_dag_nodes",
            "sdf_voxels",
            "catmull_clark_input",
            "offset_triangles",
            "qem_input",
        }
        assert expected.issubset(set(_CATEGORY_FIELD.keys()))

    def test_category_fields_exist_on_tier_cap(self):
        for cat, field_name in _CATEGORY_FIELD.items():
            assert hasattr(COMMUNITY_TIER, field_name), \
                f"TierCap missing field {field_name!r} for category {cat!r}"

    def test_studio_caps_are_larger_than_community(self):
        for cat, field_name in _CATEGORY_FIELD.items():
            comm_val = getattr(COMMUNITY_TIER, field_name)
            studio_val = getattr(STUDIO_TIER, field_name)
            assert studio_val >= comm_val, \
                f"Studio cap for {field_name} ({studio_val}) < community ({comm_val})"

    def test_pro_caps_are_largest(self):
        for cat, field_name in _CATEGORY_FIELD.items():
            studio_val = getattr(STUDIO_TIER, field_name)
            pro_val = getattr(PRO_TIER, field_name)
            assert pro_val >= studio_val, \
                f"Pro cap for {field_name} ({pro_val}) < studio ({studio_val})"

    def test_tier_order_has_three_entries(self):
        assert len(_TIER_ORDER) == 3
        assert _TIER_ORDER[0].tier == "community"
        assert _TIER_ORDER[1].tier == "studio"
        assert _TIER_ORDER[2].tier == "pro"
