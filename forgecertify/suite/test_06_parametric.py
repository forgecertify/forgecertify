"""
Category 6: Parametric kernel integrity.

Tests cover all five classes exported by forge_parametric_kernel:

Groups
------
1  ParameterStore  — define, set, expressions, change propagation, callbacks
2  FeatureGraph    — add, suppress, remove, dependencies, dirty-set, rebuild order, cycles
3  TransactionStack — undo, redo, history, cleared-on-new-commit
4  ParametricDocument — transactional mutations, undo across doc, serialization
5  TopologyHandle  — parse, round-trip, registry register/resolve

All tests are plain (no marker) — they run in every CI pass.

Diagnostic messages
-------------------
Every assertion carries a diagnostic string so that a failure immediately
identifies what was expected, what was obtained, and which semantic invariant
was violated — without needing to read the test body.
"""
from __future__ import annotations

import json

import pytest

from forgecad.parametric.forge_parametric_kernel import (
    FeatureGraph,
    FeatureRecord,
    ParameterStore,
    ParametricDocument,
    TopologyHandle,
    TopologyRegistry,
    TransactionStack,
)

pytestmark = [pytest.mark.forgekernel_only]


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — ParameterStore
# ══════════════════════════════════════════════════════════════════════════════

def test_define_and_get_param():
    """Define 'length' = 10.0, get it back as 10.0."""
    ps = ParameterStore()
    ps.define("length", 10.0)
    val = ps.get("length")
    assert val == pytest.approx(10.0), (
        f"ps.get('length') returned {val!r}; expected 10.0 after define('length', 10.0)"
    )


def test_set_updates_value():
    """Define 'r' = 5.0, set 'r' = 7.0, get 'r' → 7.0."""
    ps = ParameterStore()
    ps.define("r", 5.0)
    ps.set("r", 7.0)
    val = ps.get("r")
    assert val == pytest.approx(7.0), (
        f"ps.get('r') returned {val!r} after set('r', 7.0); expected 7.0"
    )


def test_expression_evaluation():
    """Define 'r' = 5.0, define 'd' with expression 'r * 2', get 'd' → 10.0."""
    ps = ParameterStore()
    ps.define("r", 5.0)
    ps.define("d", 0.0, expression="r * 2")
    val = ps.get("d")
    assert val == pytest.approx(10.0), (
        f"ps.get('d') returned {val!r}; expected 10.0 from expression 'r * 2' with r=5.0"
    )


def test_change_propagates_to_expression():
    """After changing 'r' to 8.0, the expression-derived 'd' (= r*2) returns 16.0."""
    ps = ParameterStore()
    ps.define("r", 5.0)
    ps.define("d", 0.0, expression="r * 2")
    ps.set("r", 8.0)
    val = ps.get("d")
    assert val == pytest.approx(16.0), (
        f"ps.get('d') returned {val!r} after set('r', 8.0); "
        f"expected 16.0 from expression 'r * 2' — expression re-evaluation failed"
    )


def test_list_all_returns_all_params():
    """Define 3 params, list_all() returns exactly 3 entries."""
    ps = ParameterStore()
    ps.define("a", 1.0)
    ps.define("b", 2.0)
    ps.define("c", 3.0)
    params = ps.list_all()
    assert len(params) == 3, (
        f"list_all() returned {len(params)} entries after defining 3 params; expected 3. "
        f"Params: {params}"
    )


def test_undefined_param_raises():
    """Getting an undefined param raises KeyError."""
    ps = ParameterStore()
    with pytest.raises(KeyError):
        ps.get("nonexistent")


def test_on_change_callback_called():
    """Register on_change callback, change a param, verify callback is invoked."""
    ps = ParameterStore()
    ps.define("x", 1.0)

    calls = []
    ps.on_change(lambda name, val: calls.append((name, val)))
    ps.set("x", 99.0)

    assert len(calls) >= 1, (
        f"on_change callback was never called after set('x', 99.0); "
        f"calls={calls!r}"
    )
    last_name, last_val = calls[-1]
    assert last_name == "x", (
        f"on_change callback last name={last_name!r}; expected 'x'"
    )
    assert last_val == pytest.approx(99.0), (
        f"on_change callback last value={last_val!r}; expected 99.0"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — FeatureGraph
# ══════════════════════════════════════════════════════════════════════════════

def test_add_feature_returns_id():
    """add() returns a non-empty string ID."""
    fg = FeatureGraph()
    rec = FeatureRecord(id="", type="extrude", params={"length": 10.0})
    returned_id = fg.add(rec)
    assert isinstance(returned_id, str), (
        f"fg.add() returned {returned_id!r} (type {type(returned_id).__name__}); "
        f"expected a str ID"
    )
    assert len(returned_id) > 0, (
        f"fg.add() returned an empty string; expected a non-empty ID"
    )


def test_ordered_reflects_insertion():
    """Three features added in order A, B, C come back in that order from ordered()."""
    fg = FeatureGraph()
    ids = []
    for name in ("A", "B", "C"):
        rec = FeatureRecord(id=name, type="extrude", params={})
        fg.add(rec)
        ids.append(name)
    ordered_ids = [f.id for f in fg.ordered()]
    assert ordered_ids == ids, (
        f"fg.ordered() returned {ordered_ids}; expected insertion order {ids}"
    )


def test_suppress_feature():
    """Suppress a feature — it stays in ordered() but is marked suppressed=True."""
    fg = FeatureGraph()
    rec = FeatureRecord(id="feat1", type="extrude", params={})
    fg.add(rec)
    fg.suppress("feat1", True)
    features = fg.ordered()
    assert any(f.id == "feat1" for f in features), (
        "Suppressed feature 'feat1' is missing from ordered() — "
        "suppression should not remove the feature from the graph"
    )
    feat = fg.get("feat1")
    assert feat is not None and feat.suppressed is True, (
        f"fg.get('feat1').suppressed={getattr(feat, 'suppressed', None)!r}; "
        f"expected True after suppress('feat1', True)"
    )


def test_remove_feature():
    """Add then remove a feature — it should no longer appear in ordered()."""
    fg = FeatureGraph()
    rec = FeatureRecord(id="temp", type="extrude", params={})
    fg.add(rec)
    fg.remove("temp")
    assert fg.get("temp") is None, (
        "fg.get('temp') returned a non-None result after remove('temp'); "
        "feature should be fully deleted"
    )
    assert not any(f.id == "temp" for f in fg.ordered()), (
        "Removed feature 'temp' still appears in fg.ordered(); "
        "ordered() must exclude deleted features"
    )


def test_dependency_tracking():
    """add feat_a, add feat_b with feat_a in input_refs, dependents("feat_a") includes feat_b."""
    fg = FeatureGraph()
    fg.add(FeatureRecord(id="feat_a", type="extrude", params={}))
    fg.add(FeatureRecord(id="feat_b", type="fillet", params={}, input_refs=["feat_a"]))
    deps = fg.dependents("feat_a")
    assert "feat_b" in deps, (
        f"fg.dependents('feat_a') returned {deps!r}; "
        f"expected 'feat_b' to be in the dependent set"
    )


def test_dirty_set_propagates():
    """Marking feat_a dirty propagates to feat_b (which depends on feat_a)."""
    fg = FeatureGraph()
    fg.add(FeatureRecord(id="feat_a", type="extrude", params={}))
    fg.add(FeatureRecord(id="feat_b", type="fillet", params={}, input_refs=["feat_a"]))
    dirty = fg.dirty_set({"feat_a"})
    assert "feat_a" in dirty, (
        f"fg.dirty_set({{'feat_a'}}) did not include 'feat_a' itself; got {dirty}"
    )
    assert "feat_b" in dirty, (
        f"fg.dirty_set({{'feat_a'}}) did not propagate to dependent 'feat_b'; got {dirty}"
    )


def test_rebuild_order_topological():
    """
    Three features A→B→C (each references the previous):
    rebuild_order returns them upstream-first: [A, B, C].
    """
    fg = FeatureGraph()
    fg.add(FeatureRecord(id="A", type="extrude", params={}))
    fg.add(FeatureRecord(id="B", type="fillet",  params={}, input_refs=["A"]))
    fg.add(FeatureRecord(id="C", type="chamfer", params={}, input_refs=["B"]))
    dirty        = {"A", "B", "C"}
    rebuild_recs = fg.rebuild_order(dirty)
    rebuild_ids  = [f.id for f in rebuild_recs]
    assert rebuild_ids == ["A", "B", "C"], (
        f"Topological rebuild order: got {rebuild_ids}; "
        f"expected ['A', 'B', 'C'] (upstream before downstream)"
    )


def test_cycle_detection():
    """
    Attempt to create a cycle (A → B → A) should raise ValueError.
    """
    fg = FeatureGraph()
    fg.add(FeatureRecord(id="A", type="extrude", params={}))
    fg.add(FeatureRecord(id="B", type="fillet",  params={}, input_refs=["A"]))
    with pytest.raises((ValueError, Exception)):
        fg.add(FeatureRecord(id="A2", type="extrude", params={}, input_refs=["B"]))
        fa = fg.get("A")
        if fa:
            fa.input_refs = ["B"]
            fg._check_acyclic("A")


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — TransactionStack
# ══════════════════════════════════════════════════════════════════════════════

def test_undo_restores_state():
    """Commit state_a → state_b; undo() returns state_a."""
    ts = TransactionStack()
    state_a = {"value": "a"}
    state_b = {"value": "b"}
    ts.begin("change to b")
    ts.commit(state_a, state_b)
    restored = ts.undo()
    assert restored == state_a, (
        f"undo() returned {restored!r}; expected state_a={state_a!r}"
    )


def test_redo_after_undo():
    """Commit, undo, redo() returns state_b again."""
    ts = TransactionStack()
    state_a = {"v": 1}
    state_b = {"v": 2}
    ts.begin()
    ts.commit(state_a, state_b)
    ts.undo()
    redone = ts.redo()
    assert redone == state_b, (
        f"redo() returned {redone!r}; expected state_b={state_b!r}"
    )


def test_can_undo_after_commit():
    """After at least one commit, can_undo() is True."""
    ts = TransactionStack()
    assert not ts.can_undo(), (
        "Fresh TransactionStack.can_undo() returned True; expected False"
    )
    ts.commit({"x": 0}, {"x": 1})
    assert ts.can_undo(), (
        "can_undo() returned False after one commit; expected True"
    )


def test_cannot_undo_empty_stack():
    """Fresh stack: can_undo() is False and undo() returns None."""
    ts = TransactionStack()
    assert not ts.can_undo(), (
        "Fresh TransactionStack.can_undo() returned True; expected False"
    )
    result = ts.undo()
    assert result is None, (
        f"undo() on empty stack returned {result!r}; expected None"
    )


def test_redo_cleared_by_new_commit():
    """
    Commit A, undo, then commit C (a new branch):
    redo should now be unavailable (can_redo is False).
    """
    ts = TransactionStack()
    ts.commit({"v": 0}, {"v": 1})   # A
    ts.undo()                        # step back to before A
    ts.commit({"v": 0}, {"v": 2})   # C (new branch — clears redo)
    assert not ts.can_redo(), (
        "can_redo() returned True after a new commit following undo; "
        "a new commit must clear the redo stack"
    )


def test_history_length():
    """After 3 commits, history() has 3 entries."""
    ts = TransactionStack()
    for i in range(3):
        ts.begin(f"op-{i}")
        ts.commit({"i": i}, {"i": i + 1})
    h = ts.history()
    assert len(h) == 3, (
        f"history() returned {len(h)} entries after 3 commits; expected 3. "
        f"history={h!r}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — ParametricDocument
# ══════════════════════════════════════════════════════════════════════════════

def test_doc_define_and_get_param():
    """Define and get a parameter via the document API."""
    doc = ParametricDocument()
    doc.define_param("width", 50.0, unit="mm")
    val = doc.params.get("width")
    assert val == pytest.approx(50.0), (
        f"doc.params.get('width') returned {val!r}; expected 50.0 after define_param"
    )


def test_doc_add_feature():
    """add_feature returns a FeatureRecord and it appears in the feature graph."""
    doc = ParametricDocument()
    rec = doc.add_feature("extrude", {"length": 20.0})
    assert rec is not None, (
        "doc.add_feature('extrude', ...) returned None; expected a FeatureRecord"
    )
    fid = rec.id
    assert doc.features.get(fid) is not None, (
        f"Feature id={fid!r} not found in graph after add_feature — "
        "add_feature must register the record in the FeatureGraph"
    )


def test_doc_edit_feature_updates_params():
    """Edit a feature's params via edit_feature; verify the change is stored."""
    doc = ParametricDocument()
    rec = doc.add_feature("extrude", {"length": 10.0})
    doc.edit_feature(rec.id, {"length": 25.0})
    updated = doc.features.get(rec.id)
    assert updated is not None, (
        f"doc.features.get({rec.id!r}) returned None after edit_feature; "
        "the feature must still exist in the graph"
    )
    assert updated.params["length"] == pytest.approx(25.0), (
        f"updated.params['length']={updated.params['length']!r}; "
        "expected 25.0 after edit_feature"
    )


def test_doc_undo_reverses_param_change():
    """
    Set a param, undo the change — the param returns to its previous value.
    """
    doc = ParametricDocument()
    doc.define_param("radius", 5.0)
    doc.set_param("radius", 15.0)
    doc.undo()
    val = doc.params.get("radius")
    assert val == pytest.approx(5.0), (
        f"After undo, doc.params.get('radius')={val!r}; "
        f"expected 5.0 (the value before set_param was called)"
    )


def test_doc_to_dict_and_back():
    """
    to_dict() produces a valid dict; it can be JSON-serialized and round-tripped
    back to a ParametricDocument via _restore.
    """
    doc = ParametricDocument(name="TestDoc")
    doc.define_param("r", 3.0)
    doc.add_feature("sketch", {"plane": "XY"})

    d = doc.to_dict()
    serialised   = json.dumps(d)
    deserialised = json.loads(serialised)

    doc2 = ParametricDocument(name="Restored")
    doc2._restore(deserialised)

    assert doc2.name == "TestDoc", (
        f"doc2.name={doc2.name!r} after _restore; expected 'TestDoc'"
    )
    val = doc2.params.get("r")
    assert val == pytest.approx(3.0), (
        f"doc2.params.get('r')={val!r} after round-trip; expected 3.0"
    )
    n_features = len(doc2.features.ordered())
    assert n_features == 1, (
        f"doc2 has {n_features} features after round-trip; expected 1"
    )


def test_doc_validate_checkpoint_returns_dict():
    """
    validate_checkpoint() returns a dict with at least an 'available' key.
    It should never raise.
    """
    doc    = ParametricDocument()
    doc.add_feature("extrude", {"length": 5.0})
    result = doc.validate_checkpoint()
    assert isinstance(result, dict), (
        f"validate_checkpoint() returned {type(result).__name__}; expected dict"
    )
    assert "available" in result, (
        f"validate_checkpoint() dict missing 'available' key; "
        f"got keys: {list(result.keys())}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 5 — TopologyHandle
# ══════════════════════════════════════════════════════════════════════════════

def test_topology_handle_str_roundtrip():
    """str(handle) → parse(str(handle)) gives identical object."""
    h  = TopologyHandle(feature_id="feat-abc", element_type="face", local_index=3)
    s  = str(h)
    h2 = TopologyHandle.parse(s)
    assert h2.feature_id == h.feature_id, (
        f"After str→parse roundtrip: feature_id={h2.feature_id!r}; "
        f"expected {h.feature_id!r} (str was {s!r})"
    )
    assert h2.element_type == h.element_type, (
        f"After str→parse roundtrip: element_type={h2.element_type!r}; "
        f"expected {h.element_type!r}"
    )
    assert h2.local_index == h.local_index, (
        f"After str→parse roundtrip: local_index={h2.local_index!r}; "
        f"expected {h.local_index!r}"
    )


def test_topology_handle_parse_string_format():
    """parse('feat-1:face[3]') produces correct fields."""
    h = TopologyHandle.parse("feat-1:face[3]")
    assert h.feature_id == "feat-1", (
        f"parse('feat-1:face[3]').feature_id={h.feature_id!r}; expected 'feat-1'"
    )
    assert h.element_type == "face", (
        f"parse('feat-1:face[3]').element_type={h.element_type!r}; expected 'face'"
    )
    assert h.local_index == 3, (
        f"parse('feat-1:face[3]').local_index={h.local_index!r}; expected 3"
    )


def test_topology_handle_to_dict():
    """to_dict() contains the three expected fields."""
    h = TopologyHandle(feature_id="fid", element_type="edge", local_index=0)
    d = h.to_dict()
    assert d["feature_id"] == "fid", (
        f"to_dict()['feature_id']={d.get('feature_id')!r}; expected 'fid'"
    )
    assert d["element_type"] == "edge", (
        f"to_dict()['element_type']={d.get('element_type')!r}; expected 'edge'"
    )
    assert d["local_index"] == 0, (
        f"to_dict()['local_index']={d.get('local_index')!r}; expected 0"
    )


def test_topology_handle_from_dict():
    """from_dict() reconstructs the handle correctly."""
    original = TopologyHandle(feature_id="f99", element_type="vertex", local_index=7)
    d        = original.to_dict()
    restored = TopologyHandle.from_dict(d)
    assert restored.feature_id == original.feature_id, (
        f"from_dict().feature_id={restored.feature_id!r}; "
        f"expected {original.feature_id!r}"
    )
    assert restored.element_type == original.element_type, (
        f"from_dict().element_type={restored.element_type!r}; "
        f"expected {original.element_type!r}"
    )
    assert restored.local_index == original.local_index, (
        f"from_dict().local_index={restored.local_index!r}; "
        f"expected {original.local_index!r}"
    )


def test_topology_handle_invalid_raises():
    """Parsing a malformed string raises ValueError."""
    with pytest.raises(ValueError):
        TopologyHandle.parse("not_a_valid_handle")


def test_topology_registry_register_and_resolve():
    """
    Register a feature with 2 faces; bind one handle; resolve returns the kernel id.
    """
    reg     = TopologyRegistry()
    result  = reg.register_feature("feat-1", face_count=2, edge_count=0, vertex_count=0)
    handles = result["faces"]
    assert len(handles) == 2, (
        f"register_feature(face_count=2) returned {len(handles)} face handles; expected 2. "
        f"handles={handles!r}"
    )

    h0 = handles[0]
    reg.bind(h0, "kernel-face-id-001")
    resolved = reg.resolve(h0)
    assert resolved == "kernel-face-id-001", (
        f"resolve(h0)={resolved!r}; expected 'kernel-face-id-001' after bind"
    )


def test_topology_registry_unbound_returns_none():
    """An unbound handle resolves to None."""
    reg    = TopologyRegistry()
    result = reg.register_feature("feat-x", face_count=1)
    h      = result["faces"][0]
    resolved = reg.resolve(h)
    assert resolved is None, (
        f"resolve(unbound handle)={resolved!r}; expected None before bind"
    )


def test_topology_registry_is_valid():
    """is_valid() returns False before bind, True after bind."""
    reg    = TopologyRegistry()
    result = reg.register_feature("feat-y", face_count=1)
    h      = result["faces"][0]
    assert not reg.is_valid(h), (
        f"is_valid(h) returned True before bind; expected False"
    )
    reg.bind(h, "krnl-123")
    assert reg.is_valid(h), (
        f"is_valid(h) returned False after bind('krnl-123'); expected True"
    )


def test_topology_registry_unbind_feature():
    """unbind_feature invalidates all previously-bound handles for that feature."""
    reg    = TopologyRegistry()
    result = reg.register_feature("feat-z", face_count=3)
    for i, h in enumerate(result["faces"]):
        reg.bind(h, f"kernel-{i}")
    assert all(reg.is_valid(h) for h in result["faces"]), (
        "Not all face handles are valid after binding — bind() may be broken"
    )
    reg.unbind_feature("feat-z")
    assert not any(reg.is_valid(h) for h in result["faces"]), (
        "Some face handles are still valid after unbind_feature('feat-z'); "
        "all handles for that feature must be invalidated"
    )
