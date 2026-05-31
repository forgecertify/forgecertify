"""
test_58_sfc_format.py — Sprint 17 `.SFC` v1 native-format round-trip tests.

`.SFC` v1 is the open-documented native container that preserves the six
pieces of state STEP / Parasolid round-trips drop today.  See:
    forge_docs/sfc_format_spec.md
    forge_docs/kernel_weakness_atlas.md   (Implications for .SFC section)

Each test below maps to one of the six atlas-derived requirements:

  1. Per-entity tolerance provenance      — test_sfc_preserves_tolerance_source
  2. Topo-name derivation paths           — test_sfc_preserves_topo_names
  3. RPC / diagnostics audit trail        — test_sfc_preserves_audit_trail
  4. Parametric history graph             — test_sfc_preserves_feature_graph_with_suppression
  5. Multi-representation bodies          — test_sfc_multi_representation_body
  6. Healing / SI annotations             — test_sfc_si_annotation_roundtrip

Plus container-level guarantees:
  - test_sfc_roundtrip_simple_box           (mandatory triangle_mesh round-trip)
  - test_sfc_missing_optional_representation (decoder defensive defaults)
  - test_sfc_version_field_present          (version always written + readable)
  - test_sfc_to_kernel_session_restore      (best-effort triangle_mesh restore)

Total: 10 tests.  Mirrors the test_57 atlas-driven format (terse docstrings,
no emojis, helpers at top).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from forgecad.io.forge_sfc import (
    SFC_VERSION,
    SFCAuditEntry,
    SFCBody,
    SFCDocument,
    SFCFeature,
    kernel_session_to_document,
    make_audit_entry,
    read_sfc,
    write_sfc,
)
from forgecad.kernel.forge_kernel_boolean import KernelSession

pytestmark = [pytest.mark.forgekernel_only]


# ── helpers ───────────────────────────────────────────────────────────────────

def _tmp_sfc() -> Path:
    """Return a fresh temp .sfc path; caller is responsible for cleanup."""
    fh = tempfile.NamedTemporaryFile(suffix=".sfc", delete=False)
    fh.close()
    return Path(fh.name)


def _unit_cube_mesh():
    """A tiny closed unit cube — 8 verts, 12 tris, outward CCW winding."""
    verts = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],     # -Z
            [4, 5, 6], [4, 6, 7],     # +Z
            [0, 1, 5], [0, 5, 4],     # -Y
            [1, 2, 6], [1, 6, 5],     # +X
            [2, 3, 7], [2, 7, 6],     # +Y
            [3, 0, 4], [3, 4, 7],     # -X
        ],
        dtype=np.int32,
    )
    return verts, tris


def _body_with_triangle_mesh(body_id: str = "b0", label: str = "box") -> SFCBody:
    verts, tris = _unit_cube_mesh()
    return SFCBody(
        id=body_id,
        label=label,
        tolerance=1e-7,
        tolerance_source="box_primitive",
        representations={"triangle_mesh": {"verts": verts, "tris": tris}},
    )


# ══════════════════════════════════════════════════════════════════════════════
# Container basics
# ══════════════════════════════════════════════════════════════════════════════

def test_sfc_roundtrip_simple_box():
    """
    Write a one-body document with a unit-cube triangle mesh, re-read it,
    and verify the mesh arrays round-trip bit-exact (float64 verts, int32 tris).

    Atlas link: triangle_mesh is the single MANDATORY representation in v1.
    """
    verts, tris = _unit_cube_mesh()
    doc = SFCDocument(bodies=[_body_with_triangle_mesh()])

    path = _tmp_sfc()
    try:
        write_sfc(doc, path)
        loaded = read_sfc(path)

        assert len(loaded.bodies) == 1
        body = loaded.bodies[0]
        tri = body.representations["triangle_mesh"]
        assert tri["n_verts"] == 8
        assert tri["n_tris"] == 12

        # Bit-exact: float64 verts and int32 tris must round-trip without loss.
        assert np.array_equal(tri["_verts_array"], verts)
        assert np.array_equal(tri["_tris_array"], tris)
    finally:
        path.unlink(missing_ok=True)


def test_sfc_version_field_present():
    """
    Atlas-implied: every `.sfc` carries `sfc_version` so v2+ readers can
    decide forward-compat behaviour.  The writer must always emit it; the
    reader returns it on the document.
    """
    doc = SFCDocument(bodies=[_body_with_triangle_mesh()])
    path = _tmp_sfc()
    try:
        write_sfc(doc, path)
        loaded = read_sfc(path)
        assert loaded.sfc_version == SFC_VERSION
        assert loaded.sfc_version.startswith("1.")
        # kernel_version + created_at also auto-populated by the writer.
        assert loaded.kernel_version != ""
        assert loaded.created_at != ""
    finally:
        path.unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Atlas requirement 1 — Per-entity tolerance provenance
# ══════════════════════════════════════════════════════════════════════════════

def test_sfc_preserves_tolerance_source():
    """
    Atlas requirement 1 — Per-entity tolerance provenance.

    Each body carries `tolerance` AND a `tolerance_source` label (creation
    op).  STEP and Parasolid both lose the source label.
    """
    body = SFCBody(
        id="b_fillet",
        label="fillet_result",
        tolerance=5e-7,
        tolerance_source="fillet_v1",
        representations={"triangle_mesh": dict(zip(("verts", "tris"), _unit_cube_mesh()))},
    )
    doc = SFCDocument(bodies=[body])

    path = _tmp_sfc()
    try:
        write_sfc(doc, path)
        loaded = read_sfc(path)
        b = loaded.body_by_id("b_fillet")
        assert b is not None
        assert b.tolerance == 5e-7
        assert b.tolerance_source == "fillet_v1"
    finally:
        path.unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Atlas requirement 2 — Topo-name derivation paths
# ══════════════════════════════════════════════════════════════════════════════

def test_sfc_preserves_topo_names():
    """
    Atlas requirement 2 — Topo-name derivation paths.

    Each named face/edge/vertex carries its creation-history chain
    (`derivation`) so it survives a parametric rebuild on the other side.
    STEP loses this; Parasolid loses it across product versions.
    """
    body = _body_with_triangle_mesh()
    body.topo_names = [
        {
            "entity_type": "face",
            "entity_id": 0,
            "name": "face_top",
            "derivation": ["box.create", "face[top]"],
        },
        {
            "entity_type": "edge",
            "entity_id": 7,
            "name": "edge_top_front",
            "derivation": ["box.create", "edge[+Y,+Z]"],
        },
        {
            "entity_type": "vertex",
            "entity_id": 6,
            "name": "corner_xyz_max",
            "derivation": ["box.create", "vertex[+X,+Y,+Z]"],
        },
    ]
    doc = SFCDocument(bodies=[body])

    path = _tmp_sfc()
    try:
        write_sfc(doc, path)
        loaded = read_sfc(path)
        b = loaded.bodies[0]
        assert len(b.topo_names) == 3
        names_by_type = {n["entity_type"]: n for n in b.topo_names}
        assert names_by_type["face"]["derivation"] == ["box.create", "face[top]"]
        assert names_by_type["edge"]["name"] == "edge_top_front"
        assert names_by_type["vertex"]["derivation"][-1] == "vertex[+X,+Y,+Z]"
    finally:
        path.unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Atlas requirement 3 — RPC / diagnostics audit trail
# ══════════════════════════════════════════════════════════════════════════════

def test_sfc_preserves_audit_trail():
    """
    Atlas requirement 3 — RPC / diagnostics audit trail.

    Each op (timestamp, op_name, canonical params hash, warnings emitted)
    is preserved across save/load.  Warnings include BoolWarning,
    TierCapWarning, DirectEditWarning.  STEP has no slot for this.
    """
    audit = [
        make_audit_entry("create_box", {"x": 10, "y": 10, "z": 10}),
        make_audit_entry(
            "boolean_union",
            {"a": "b0", "b": "b1"},
            warnings=["BoolWarning:coincident_input"],
        ),
        make_audit_entry(
            "fillet",
            {"body": "b2", "radius": 0.5},
            warnings=["TierCapWarning:fillet_v1", "DirectEditWarning:si_detected"],
        ),
    ]
    doc = SFCDocument(bodies=[_body_with_triangle_mesh()], audit_trail=audit)

    path = _tmp_sfc()
    try:
        write_sfc(doc, path)
        loaded = read_sfc(path)

        assert len(loaded.audit_trail) == 3
        ops = [e.op for e in loaded.audit_trail]
        assert ops == ["create_box", "boolean_union", "fillet"]

        # Params hash must round-trip verbatim (it is computed once, at write).
        for orig, got in zip(audit, loaded.audit_trail):
            assert got.params_hash == orig.params_hash
            assert got.timestamp == orig.timestamp
            assert got.warnings == orig.warnings

        # All three known diagnostic channels survive.
        flat = [w for e in loaded.audit_trail for w in e.warnings]
        assert "BoolWarning:coincident_input" in flat
        assert "TierCapWarning:fillet_v1" in flat
        assert "DirectEditWarning:si_detected" in flat
    finally:
        path.unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Atlas requirement 4 — Parametric history graph (with suppression)
# ══════════════════════════════════════════════════════════════════════════════

def test_sfc_preserves_feature_graph_with_suppression():
    """
    Atlas requirement 4 — Parametric history graph.

    Full feature tree round-trips, INCLUDING suppressed nodes (suppression
    is a property, not a deletion).  Dependencies (`depends_on`) preserved.
    STEP exports evaluated result only; Parasolid carries history but in a
    private opaque blob.
    """
    features = [
        SFCFeature(id="feat_0", type="box",
                   params={"x": 100, "y": 50, "z": 25}),
        SFCFeature(id="feat_1", type="cylinder",
                   params={"r": 5, "h": 25}, suppressed=False),
        SFCFeature(id="feat_2", type="boolean_subtract",
                   params={"a": "feat_0", "b": "feat_1"},
                   depends_on=["feat_0", "feat_1"]),
        # Suppressed feature — must NOT be silently dropped.
        SFCFeature(id="feat_3", type="fillet",
                   params={"body": "feat_2", "radius": 2.0},
                   suppressed=True,
                   depends_on=["feat_2"]),
    ]
    doc = SFCDocument(bodies=[_body_with_triangle_mesh()], features=features)

    path = _tmp_sfc()
    try:
        write_sfc(doc, path)
        loaded = read_sfc(path)

        assert len(loaded.features) == 4
        ids = [f.id for f in loaded.features]
        assert ids == ["feat_0", "feat_1", "feat_2", "feat_3"]

        # Suppressed-ness survives.
        f3 = loaded.feature_by_id("feat_3")
        assert f3 is not None
        assert f3.suppressed is True
        assert f3.depends_on == ["feat_2"]

        # Non-suppressed default also stable.
        f2 = loaded.feature_by_id("feat_2")
        assert f2.suppressed is False
        assert f2.depends_on == ["feat_0", "feat_1"]
        assert f2.params == {"a": "feat_0", "b": "feat_1"}
    finally:
        path.unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Atlas requirement 5 — Multi-representation bodies
# ══════════════════════════════════════════════════════════════════════════════

def test_sfc_multi_representation_body():
    """
    Atlas requirement 5 — Multi-representation bodies.

    A single body may carry triangle_mesh + cc_mesh + sdf + nurbs + tspline
    simultaneously; the loader picks whichever the consumer needs.  STEP /
    JT force a single representation and drop the rest.

    Here we round-trip a body with triangle_mesh + sdf + cc_mesh and verify
    all three reappear on read.
    """
    verts, tris = _unit_cube_mesh()
    sdf_grid = np.zeros((4, 4, 4), dtype=np.float32)
    sdf_grid[1:3, 1:3, 1:3] = -1.0  # tiny interior region

    body = SFCBody(
        id="b_multi",
        label="multi_rep",
        tolerance=1e-7,
        tolerance_source="multi_rep_test",
        representations={
            "triangle_mesh": {"verts": verts, "tris": tris},
            "sdf": {
                "grid": sdf_grid,
                "bbox_min": [0.0, 0.0, 0.0],
                "bbox_max": [1.0, 1.0, 1.0],
            },
            "cc_mesh": {
                "verts": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                "faces": [[0, 1, 2, 3]],
                "crease_edges": {},
                "corner_vertices": set(),
            },
        },
    )
    doc = SFCDocument(bodies=[body])

    path = _tmp_sfc()
    try:
        write_sfc(doc, path)
        loaded = read_sfc(path)
        b = loaded.body_by_id("b_multi")
        assert b is not None

        # All three representations survive the round-trip.
        assert "triangle_mesh" in b.representations
        assert "sdf" in b.representations
        assert "cc_mesh" in b.representations

        # Triangle mesh blob hydrates with both shape + array.
        tri = b.representations["triangle_mesh"]
        assert tri["n_verts"] == 8
        assert tri["n_tris"] == 12
        assert np.array_equal(tri["_verts_array"], verts)

        # SDF blob hydrates with grid + bbox.
        sdf = b.representations["sdf"]
        assert tuple(sdf["res"]) == (4, 4, 4)
        assert sdf["_grid_array"].shape == (4, 4, 4)
        assert np.allclose(sdf["_grid_array"][1:3, 1:3, 1:3], -1.0)
        assert np.allclose(sdf["_bbox_min_array"], [0.0, 0.0, 0.0])
        assert np.allclose(sdf["_bbox_max_array"], [1.0, 1.0, 1.0])

        # CC mesh inline — verts + faces preserved.
        cc = b.representations["cc_mesh"]
        assert cc["faces"] == [[0, 1, 2, 3]]
        assert len(cc["verts"]) == 4
    finally:
        path.unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Atlas requirement 6 — Healing / SI annotations
# ══════════════════════════════════════════════════════════════════════════════

def test_sfc_si_annotation_roundtrip():
    """
    Atlas requirement 6 — Healing / self-intersection annotations.

    Any `detect_self_intersections` result observed during construction
    is recorded with timestamp + method so importers can re-validate
    without re-running the O(T²) scan.  Until the B6 pre-boolean guard
    lands (atlas Gap), this is the durable record.
    """
    body = _body_with_triangle_mesh()
    body.si_annotations = [
        {
            "timestamp": "2026-05-22T12:00:00+00:00",
            "n_pairs": 0,
            "method": "detect_self_intersections",
        },
        {
            "timestamp": "2026-05-22T12:05:33+00:00",
            "n_pairs": 17,
            "method": "detect_self_intersections",
        },
    ]
    doc = SFCDocument(bodies=[body])

    path = _tmp_sfc()
    try:
        write_sfc(doc, path)
        loaded = read_sfc(path)
        b = loaded.bodies[0]
        assert len(b.si_annotations) == 2
        assert b.si_annotations[0]["n_pairs"] == 0
        assert b.si_annotations[1]["n_pairs"] == 17
        assert b.si_annotations[1]["method"] == "detect_self_intersections"
    finally:
        path.unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Decoder defaults — defensive behaviour
# ══════════════════════════════════════════════════════════════════════════════

def test_sfc_missing_optional_representation():
    """
    Decoder defensive default: a body with ONLY the mandatory triangle_mesh
    representation must round-trip cleanly.  No KeyError, no implicit
    addition of optional representations, no warning that promotes to error.
    """
    body = _body_with_triangle_mesh(body_id="b_minimal", label="minimal")
    doc = SFCDocument(bodies=[body])

    path = _tmp_sfc()
    try:
        write_sfc(doc, path)
        loaded = read_sfc(path)
        b = loaded.body_by_id("b_minimal")
        assert b is not None
        # Mandatory rep present.
        assert "triangle_mesh" in b.representations
        # All optional reps absent and not silently materialised.
        for opt in ("sdf", "cc_mesh", "nurbs", "tspline"):
            assert opt not in b.representations
        # No topo names or SI annotations either — empty lists, not None.
        assert b.topo_names == []
        assert b.si_annotations == []
    finally:
        path.unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# KernelSession adapter — best-effort restore
# ══════════════════════════════════════════════════════════════════════════════

def test_sfc_to_kernel_session_restore():
    """
    `kernel_session_to_document` snapshots a live KernelSession; the
    resulting document's `to_kernel_session()` restores a session with
    the same bodies (triangle_mesh path, the v1 mandatory representation).

    Volume should match within mesh tolerance.
    """
    session = KernelSession()
    box = session.create_box(10.0, 10.0, 10.0)
    box_id = box["id"]
    expected_vol = float(session.get_body(box_id)["volume"])

    doc = kernel_session_to_document(
        session, tolerance=1e-7, tolerance_source="session_default",
    )
    assert any(b.id == box_id for b in doc.bodies)
    src_body = doc.body_by_id(box_id)
    assert src_body is not None
    assert src_body.tolerance_source == "session_default"

    path = _tmp_sfc()
    try:
        write_sfc(doc, path)
        loaded = read_sfc(path)

        restored_session, id_map = loaded.to_kernel_session()
        assert box_id in id_map
        new_id = id_map[box_id]
        new_vol = float(restored_session.get_body(new_id)["volume"])

        # Mesh-path volume — accept 0.1% relative error (matches REL_TOL_BOOLEAN).
        rel_err = abs(new_vol - expected_vol) / max(abs(expected_vol), 1.0)
        assert rel_err < 1e-3, (
            f"restored body volume {new_vol:.4f} differs from source "
            f"{expected_vol:.4f} (rel_err={rel_err:.4g})"
        )
    finally:
        path.unlink(missing_ok=True)
