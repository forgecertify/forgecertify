"""
test_54_parametric_rebuild_bridge.py — Sprint 10 tests for ParametricRebuildBridge.

Coverage:
  - [smoke] Bridge instantiates with a ParametricDocument and exposes its public API.
  - [smoke] Bridge instantiates with a ModelGraph (legacy path) without error.
  - [e2e]   Parameter change via GlobalParameterStore.propagate() flows through the
            bridge: feature params updated, features marked dirty, rebuild_sync() runs
            the executor, both downstream features rebuilt.
  - [e2e]   push_all() on initial setup syncs all registered features from the store.
  - [fail]  Missing feature_id → _set_feature_param raises KeyError; _on_propagate
            logs a warning and does NOT crash (bridge stays alive).
  - [fail]  Missing store parameter → bridge logs warning and does NOT crash.
  - [fail]  No executor set → rebuild_sync() returns False, features stay dirty.
  - [legacy] ModelGraph path: set_parameter called, dirty_subgraph propagated,
             rebuild_sync() returns True and acknowledges (no executor needed).
"""

from __future__ import annotations

import asyncio
import pytest

from forgecad.parametric.parametric_rebuild_bridge import (
    ParametricRebuildBridge,
    FeatureParamMapping,
    handle_bridge_register,
    handle_bridge_unregister,
    handle_bridge_list,
    handle_bridge_push_all,
    handle_bridge_rebuild_sync,
)
from forgecad.parametric.parameters import GlobalParameterStore
from forgecad.parametric.forge_parametric_kernel import ParametricDocument, FeatureRecord
from forgecad.parametric.model_graph import ModelGraph

pytestmark = [pytest.mark.forgekernel_only]


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers / Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def _make_store_with_docs(*doc_ids: str):
    """Return a GlobalParameterStore with the given document IDs registered."""
    store = GlobalParameterStore()
    for doc_id in doc_ids:
        store.add_document(doc_id)
    return store


async def _stub_executor(record: FeatureRecord, params) -> str:
    """Minimal stub executor: returns a fake body_id and records which features ran.

    Also populates record.entity_dicts via FeatureNamer.entity_dicts so that
    rematch_after_rebuild Step 1 (derivation-path pass) fires during rebuild.
    """
    from forgecad.kernel.forge_kernel_topo_naming import FeatureNamer
    body_id = f"body_{record.id[:8]}"
    _stub_executor.rebuilt.add(record.id)
    record.entity_dicts = FeatureNamer.entity_dicts(record.id, record.type,
                                                     body_id=body_id)
    return body_id


_stub_executor.rebuilt: set = set()


def _reset_stub():
    _stub_executor.rebuilt = set()


def _make_parametric_doc_with_features():
    """
    Build a ParametricDocument with:
      - One named parameter 'width' = 10.0
      - Two features: feat_a (pad) and feat_b (pocket), each with a 'size' param
    """
    doc = ParametricDocument(name="TestDoc")
    doc.define_param("width", 10.0)
    feat_a = doc.add_feature("pad",    {"size": 10.0, "height": 5.0})
    feat_b = doc.add_feature("pocket", {"size": 10.0, "depth": 3.0})
    return doc, feat_a, feat_b


# ─────────────────────────────────────────────────────────────────────────────
#  1. Smoke tests — instantiation and public API surface
# ─────────────────────────────────────────────────────────────────────────────

class TestBridgeSmoke:
    def test_instantiates_with_parametric_doc(self):
        store = _make_store_with_docs("chassis")
        doc = ParametricDocument()
        bridge = ParametricRebuildBridge(store, doc)
        assert bridge is not None
        assert bridge._is_parametric_doc is True

    def test_instantiates_with_model_graph(self):
        store = _make_store_with_docs("chassis")
        graph = ModelGraph()
        bridge = ParametricRebuildBridge(store, graph)
        assert bridge is not None
        assert bridge._is_parametric_doc is False

    def test_public_api_exists(self):
        store = _make_store_with_docs("chassis")
        doc = ParametricDocument()
        bridge = ParametricRebuildBridge(store, doc)
        # All public methods must exist and be callable
        assert callable(bridge.register)
        assert callable(bridge.unregister)
        assert callable(bridge.list_registrations)
        assert callable(bridge.push_all)
        assert callable(bridge.rebuild_sync)
        assert callable(bridge.set_executor)
        assert callable(bridge.remove_hook)

    def test_executor_set_via_constructor(self):
        store = _make_store_with_docs("chassis")
        doc = ParametricDocument()
        bridge = ParametricRebuildBridge(store, doc, executor=_stub_executor)
        assert bridge._executor is _stub_executor

    def test_executor_set_via_set_executor(self):
        store = _make_store_with_docs("chassis")
        doc = ParametricDocument()
        bridge = ParametricRebuildBridge(store, doc)
        bridge.set_executor(_stub_executor)
        assert bridge._executor is _stub_executor

    def test_register_and_list(self):
        store = _make_store_with_docs("chassis")
        doc = ParametricDocument()
        bridge = ParametricRebuildBridge(store, doc)
        bridge.register("feat-abc", "chassis", {"size": "frame_width"})
        regs = bridge.list_registrations()
        assert len(regs) == 1
        assert regs[0]["feature_id"] == "feat-abc"
        assert regs[0]["doc_id"] == "chassis"
        assert regs[0]["param_map"] == {"size": "frame_width"}

    def test_unregister(self):
        store = _make_store_with_docs("chassis")
        doc = ParametricDocument()
        bridge = ParametricRebuildBridge(store, doc)
        bridge.register("feat-abc", "chassis", {"size": "frame_width"})
        removed = bridge.unregister("feat-abc")
        assert removed is True
        assert bridge.list_registrations() == []

    def test_unregister_nonexistent_returns_false(self):
        store = _make_store_with_docs("chassis")
        doc = ParametricDocument()
        bridge = ParametricRebuildBridge(store, doc)
        removed = bridge.unregister("no-such-id")
        assert removed is False

    def test_hook_installed_on_store(self):
        """After construction, store.propagate should be the patched version."""
        store = _make_store_with_docs("chassis")
        doc = ParametricDocument()
        _ = ParametricRebuildBridge(store, doc)
        # The patched method is an instance method, not the unbound class method
        import types
        assert isinstance(store.propagate, types.MethodType)


# ─────────────────────────────────────────────────────────────────────────────
#  2. End-to-end: parameter change drives feature rebuild
# ─────────────────────────────────────────────────────────────────────────────

class TestBridgeEndToEnd:
    def setup_method(self):
        _reset_stub()

    def test_propagate_updates_feature_params_and_marks_dirty(self):
        """
        When a GlobalParameterStore param changes, the bridge should:
        - Update the FeatureRecord.params dict
        - Mark the feature dirty
        """
        store = _make_store_with_docs("chassis")
        store.set_param("chassis", "frame_width", "10.0")

        doc, feat_a, feat_b = _make_parametric_doc_with_features()
        # Clear dirty state from feature creation
        doc.rebuilder._dirty.clear()

        bridge = ParametricRebuildBridge(store, doc)
        bridge.register(feat_a.id, "chassis", {"size": "frame_width"})
        bridge.register(feat_b.id, "chassis", {"size": "frame_width"})

        # Change the parameter in the store
        store.set_param("chassis", "frame_width", "25.0")
        result = store.propagate("chassis", "frame_width")
        assert result["ok"] is True

        # Both features' params should now be updated
        assert feat_a.params["size"] == 25.0
        assert feat_b.params["size"] == 25.0

        # Both features should be dirty
        pending = doc.rebuilder.pending()
        assert feat_a.id in pending
        assert feat_b.id in pending

    def test_rebuild_sync_runs_executor_for_dirty_features(self):
        """
        rebuild_sync() with an executor should run the executor for all dirty
        features and return True.
        """
        _reset_stub()
        store = _make_store_with_docs("chassis")
        store.set_param("chassis", "frame_width", "10.0")

        doc, feat_a, feat_b = _make_parametric_doc_with_features()
        doc.rebuilder._dirty.clear()

        bridge = ParametricRebuildBridge(store, doc, executor=_stub_executor)
        bridge.register(feat_a.id, "chassis", {"size": "frame_width"})
        bridge.register(feat_b.id, "chassis", {"size": "frame_width"})

        # Trigger propagation to mark features dirty
        store.set_param("chassis", "frame_width", "30.0")
        store.propagate("chassis", "frame_width")

        # Confirm rebuild is pending
        assert bridge._pending_rebuild is True

        ran = bridge.rebuild_sync()
        assert ran is True

        # Both features should have been rebuilt by the stub executor
        assert feat_a.id in _stub_executor.rebuilt
        assert feat_b.id in _stub_executor.rebuilt

        # No longer dirty
        assert doc.rebuilder.pending() == []

    def test_two_docs_cross_parameter_drives_two_features(self):
        """
        chassis::frame_width → bracket::slot_width via a link.
        When chassis::frame_width changes, the bridge should update both features.
        """
        _reset_stub()
        store = _make_store_with_docs("chassis", "bracket")
        store.set_param("chassis", "frame_width", "20.0")
        store.set_param("bracket", "slot_width",  "20.0")

        # Link: bracket::slot_width = {chassis}::frame_width
        store.add_link("chassis", "frame_width", "bracket", "slot_width",
                       "{chassis}::frame_width")

        doc, feat_a, feat_b = _make_parametric_doc_with_features()
        doc.rebuilder._dirty.clear()

        bridge = ParametricRebuildBridge(store, doc, executor=_stub_executor)
        # feat_a is in "chassis" doc, driven by frame_width
        bridge.register(feat_a.id, "chassis", {"size": "frame_width"})
        # feat_b is in "bracket" doc, driven by slot_width
        bridge.register(feat_b.id, "bracket", {"size": "slot_width"})

        # Change the source parameter
        store.set_param("chassis", "frame_width", "42.0")
        store.propagate("chassis", "frame_width")

        # feat_a driven directly, feat_b driven via the link
        assert feat_a.params["size"] == 42.0
        assert feat_b.params["size"] == 42.0

        ran = bridge.rebuild_sync()
        assert ran is True
        assert feat_a.id in _stub_executor.rebuilt
        assert feat_b.id in _stub_executor.rebuilt

    def test_push_all_syncs_all_registered_features(self):
        """push_all() should push current store values without a propagation event."""
        _reset_stub()
        store = _make_store_with_docs("chassis")
        store.set_param("chassis", "frame_width", "55.0")

        doc, feat_a, feat_b = _make_parametric_doc_with_features()
        doc.rebuilder._dirty.clear()

        bridge = ParametricRebuildBridge(store, doc, executor=_stub_executor)
        bridge.register(feat_a.id, "chassis", {"size": "frame_width"})
        bridge.register(feat_b.id, "chassis", {"size": "frame_width"})

        result = bridge.push_all()
        assert result["pushed"] == 2
        assert result["errors"] == []

        assert feat_a.params["size"] == 55.0
        assert feat_b.params["size"] == 55.0

        ran = bridge.rebuild_sync()
        assert ran is True
        assert feat_a.id in _stub_executor.rebuilt
        assert feat_b.id in _stub_executor.rebuilt


# ─────────────────────────────────────────────────────────────────────────────
#  3. Failure paths — graceful degradation, no crash
# ─────────────────────────────────────────────────────────────────────────────

class TestBridgeFailurePaths:
    def test_missing_feature_id_logs_warning_does_not_crash(self):
        """
        Registering a feature_id that doesn't exist in the document graph should
        NOT crash the bridge — _on_propagate catches the KeyError and logs a warning.
        The bridge should remain usable afterward.
        """
        store = _make_store_with_docs("chassis")
        store.set_param("chassis", "frame_width", "10.0")

        doc = ParametricDocument()
        bridge = ParametricRebuildBridge(store, doc)

        # Register a phantom feature_id
        bridge.register("phantom-uuid-does-not-exist", "chassis", {"size": "frame_width"})

        store.set_param("chassis", "frame_width", "99.0")
        # Must not raise
        result = store.propagate("chassis", "frame_width")
        assert result["ok"] is True

        # Bridge should still be alive and have no pending rebuild (nothing got dirty)
        regs = bridge.list_registrations()
        assert len(regs) == 1  # registration persists

    def test_missing_store_parameter_does_not_crash(self):
        """
        Registering a mapping to a store param that doesn't exist should silently
        skip (get_param returns None) and not crash.
        """
        store = _make_store_with_docs("chassis")
        # Note: we do NOT define "nonexistent_param" in the store

        doc, feat_a, _ = _make_parametric_doc_with_features()
        doc.rebuilder._dirty.clear()

        bridge = ParametricRebuildBridge(store, doc)
        bridge.register(feat_a.id, "chassis", {"size": "nonexistent_param"})

        # Propagate something that exists but doesn't match the registered param
        store.set_param("chassis", "frame_width", "10.0")
        result = store.propagate("chassis", "frame_width")
        assert result["ok"] is True

        # feat_a should NOT have been dirtied (the mapped param doesn't exist)
        assert feat_a.id not in doc.rebuilder.pending()

    def test_no_executor_rebuild_sync_returns_false(self):
        """
        Without an executor, rebuild_sync() should return False and leave
        features dirty.
        """
        store = _make_store_with_docs("chassis")
        store.set_param("chassis", "frame_width", "10.0")

        doc, feat_a, _ = _make_parametric_doc_with_features()
        doc.rebuilder._dirty.clear()

        bridge = ParametricRebuildBridge(store, doc)  # no executor
        bridge.register(feat_a.id, "chassis", {"size": "frame_width"})

        store.set_param("chassis", "frame_width", "77.0")
        store.propagate("chassis", "frame_width")

        # Feature got dirty
        assert feat_a.id in doc.rebuilder.pending()

        ran = bridge.rebuild_sync()
        assert ran is False

        # Feature remains dirty
        assert feat_a.id in doc.rebuilder.pending()

    def test_nothing_pending_rebuild_sync_returns_false(self):
        """rebuild_sync() with no pending rebuild should return False immediately."""
        store = _make_store_with_docs("chassis")
        doc = ParametricDocument()
        bridge = ParametricRebuildBridge(store, doc, executor=_stub_executor)
        assert bridge.rebuild_sync() is False

    def test_set_feature_param_raises_key_error_for_unknown_feature(self):
        """_set_feature_param() with an unknown feature_id must raise KeyError."""
        store = _make_store_with_docs("chassis")
        doc = ParametricDocument()
        bridge = ParametricRebuildBridge(store, doc)
        with pytest.raises(KeyError, match="not found"):
            bridge._set_feature_param("no-such-feature", "length", 42.0)

    def test_push_all_records_error_for_unknown_feature(self):
        """push_all() should record an error entry for unmapped feature_ids."""
        store = _make_store_with_docs("chassis")
        store.set_param("chassis", "frame_width", "10.0")

        doc = ParametricDocument()
        bridge = ParametricRebuildBridge(store, doc)
        bridge.register("phantom-id", "chassis", {"size": "frame_width"})

        result = bridge.push_all()
        assert result["pushed"] == 0
        assert len(result["errors"]) == 1
        assert "phantom-id" in result["errors"][0]

    def test_remove_hook_restores_original_propagate(self):
        """remove_hook() should restore the original propagate behaviour."""
        store = _make_store_with_docs("chassis")
        store.set_param("chassis", "frame_width", "10.0")
        doc = ParametricDocument()

        bridge = ParametricRebuildBridge(store, doc)
        bridge.remove_hook()

        # After removing the hook, propagate should still work normally
        result = store.propagate("chassis", "frame_width")
        assert result["ok"] is True

        # But _pending_rebuild should NOT be set (bridge is disconnected)
        store.set_param("chassis", "frame_width", "50.0")
        store.propagate("chassis", "frame_width")
        assert bridge._pending_rebuild is False


# ─────────────────────────────────────────────────────────────────────────────
#  4. Legacy ModelGraph path
# ─────────────────────────────────────────────────────────────────────────────

class TestBridgeModelGraphLegacy:
    def test_model_graph_set_parameter_called_on_propagate(self):
        """
        On the ModelGraph path, propagation should call graph.set_parameter()
        with the local_key and new value, marking downstream nodes dirty.
        """
        store = _make_store_with_docs("chassis")
        store.set_param("chassis", "frame_width", "10.0")

        graph = ModelGraph()
        bridge = ParametricRebuildBridge(store, graph)

        # Register using a local_key that doubles as a graph-level parameter name
        bridge.register("ignored-feature-id", "chassis", {"frame_width": "frame_width"})

        store.set_param("chassis", "frame_width", "88.0")
        result = store.propagate("chassis", "frame_width")
        assert result["ok"] is True

        # The graph should have the parameter set
        assert graph.get_parameter("frame_width") == 88.0

    def test_model_graph_rebuild_sync_returns_true(self):
        """rebuild_sync() on ModelGraph path should return True (acknowledges dirty)."""
        store = _make_store_with_docs("chassis")
        store.set_param("chassis", "frame_width", "10.0")

        graph = ModelGraph()
        bridge = ParametricRebuildBridge(store, graph)
        bridge.register("ignored", "chassis", {"frame_width": "frame_width"})

        store.set_param("chassis", "frame_width", "99.0")
        store.propagate("chassis", "frame_width")

        assert bridge._pending_rebuild is True
        ran = bridge.rebuild_sync()
        assert ran is True
        assert bridge._pending_rebuild is False


# ─────────────────────────────────────────────────────────────────────────────
#  5. RPC handler wrappers
# ─────────────────────────────────────────────────────────────────────────────

class TestRpcHandlers:
    def _make_bridge(self):
        store = _make_store_with_docs("chassis")
        doc = ParametricDocument()
        return ParametricRebuildBridge(store, doc), store

    def test_handle_register(self):
        bridge, _ = self._make_bridge()
        r = handle_bridge_register(bridge, {
            "feature_id": "f1", "doc_id": "chassis",
            "param_map": {"length": "frame_width"},
        })
        assert r["ok"] is True
        assert r["feature_id"] == "f1"

    def test_handle_register_missing_fields(self):
        bridge, _ = self._make_bridge()
        r = handle_bridge_register(bridge, {"param_map": {}})
        assert r["ok"] is False

    def test_handle_unregister(self):
        bridge, _ = self._make_bridge()
        handle_bridge_register(bridge, {
            "feature_id": "f2", "doc_id": "chassis", "param_map": {},
        })
        r = handle_bridge_unregister(bridge, {"feature_id": "f2"})
        assert r["ok"] is True
        assert r["removed"] is True

    def test_handle_list(self):
        bridge, _ = self._make_bridge()
        handle_bridge_register(bridge, {
            "feature_id": "f3", "doc_id": "chassis", "param_map": {"x": "y"},
        })
        r = handle_bridge_list(bridge, {})
        assert r["ok"] is True
        assert len(r["registrations"]) == 1

    def test_handle_push_all_empty(self):
        bridge, _ = self._make_bridge()
        r = handle_bridge_push_all(bridge, {})
        assert r["ok"] is True
        assert r["pushed"] == 0

    def test_handle_rebuild_sync_no_pending(self):
        bridge, _ = self._make_bridge()
        r = handle_bridge_rebuild_sync(bridge, {})
        assert r["ok"] is True
        assert r["rebuild_ran"] is False
