"""
test_33_feature_recognition.py
Tests for forge_kernel_feature_recognition.py — mesh-to-B-rep feature recognition.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from forgecad.kernel.forge_kernel_feature_recognition import (
    SurfaceType,
    RecognizedFeature,
    compute_face_normals,
    compute_face_centroids,
    compute_face_areas,
    fit_plane,
    fit_cylinder,
    fit_sphere,
    region_grow,
    recognize_features,
)

pytestmark = [pytest.mark.forgekernel_only]


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_box():
    """Unit axis-aligned box: 8 verts, 12 tris (2 per face, 6 faces)."""
    v = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],  # bottom z=0
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],  # top    z=1
        ],
        dtype=float,
    )
    t = np.array(
        [
            [0, 1, 2], [0, 2, 3],   # bottom  (-z)
            [4, 5, 6], [4, 6, 7],   # top     (+z)
            [0, 1, 5], [0, 5, 4],   # front   (-y)
            [1, 2, 6], [1, 6, 5],   # right   (+x)
            [2, 3, 7], [2, 7, 6],   # back    (+y)
            [3, 0, 4], [3, 4, 7],   # left    (-x)
        ],
        dtype=int,
    )
    return v, t


def make_single_tri():
    """Single upward-facing triangle in the XY plane."""
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    t = np.array([[0, 1, 2]], dtype=int)
    return v, t


def make_two_planes():
    """Two triangulated planes meeting at a right angle (XY and XZ planes)."""
    # XY plane at z=0: two triangles
    # XZ plane at y=0: two triangles (different orientation)
    v = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],  # XY plane
            [0, 0, 1], [1, 0, 1],                          # XZ extra verts
        ],
        dtype=float,
    )
    t = np.array(
        [
            [0, 1, 2], [0, 2, 3],   # XY plane (+z normal)
            [0, 1, 5], [0, 5, 4],   # XZ plane (+y → -y normal depending on winding)
        ],
        dtype=int,
    )
    return v, t


# ── compute_face_normals ───────────────────────────────────────────────────────

def test_01_single_triangle_normal_is_z():
    """Single triangle in XY plane should have normal [0, 0, 1]."""
    v, t = make_single_tri()
    normals = compute_face_normals(v, t)
    assert normals.shape == (1, 3)
    np.testing.assert_allclose(np.abs(normals[0]), [0, 0, 1], atol=1e-10)


def test_02_box_normals_are_unit_length():
    """All normals of box triangles should have length 1.0."""
    v, t = make_box()
    normals = compute_face_normals(v, t)
    lengths = np.linalg.norm(normals, axis=1)
    np.testing.assert_allclose(lengths, np.ones(len(t)), atol=1e-10)


# ── compute_face_centroids ─────────────────────────────────────────────────────

def test_03_centroid_of_unit_triangle():
    """Centroid of triangle (0,0,0),(1,0,0),(0,1,0) = (1/3, 1/3, 0)."""
    v, t = make_single_tri()
    centroids = compute_face_centroids(v, t)
    assert centroids.shape == (1, 3)
    np.testing.assert_allclose(centroids[0], [1 / 3, 1 / 3, 0], atol=1e-10)


# ── compute_face_areas ─────────────────────────────────────────────────────────

def test_04_area_of_unit_right_triangle():
    """Right triangle with legs 1 has area 0.5."""
    v, t = make_single_tri()
    areas = compute_face_areas(v, t)
    assert areas.shape == (1,)
    np.testing.assert_allclose(areas[0], 0.5, atol=1e-10)


# ── fit_plane ─────────────────────────────────────────────────────────────────

def test_05_fit_plane_normal_close_to_z():
    """Four coplanar points in XY plane → plane normal ≈ [0,0,1]."""
    centroids = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))
    pn, pp, err = fit_plane(centroids, normals)
    np.testing.assert_allclose(np.abs(pn[2]), 1.0, atol=0.05)


def test_06_fit_plane_normal_is_unit_length():
    """Fitted plane normal must be a unit vector."""
    centroids = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], dtype=float)
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))
    pn, pp, err = fit_plane(centroids, normals)
    np.testing.assert_allclose(np.linalg.norm(pn), 1.0, atol=1e-6)


def test_07_fit_plane_returns_three_tuple():
    """fit_plane returns a 3-tuple: (normal, point, fit_error)."""
    centroids = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))
    result = fit_plane(centroids, normals)
    assert len(result) == 3
    normal, point, err = result
    assert normal.shape == (3,)
    assert point.shape == (3,)
    assert isinstance(float(err), float)


def test_08_fit_plane_returns_normal_and_point_keys():
    """fit_plane: returned normal and point are arrays with 3 elements."""
    centroids = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))
    pn, pp, _ = fit_plane(centroids, normals)
    assert len(pn) == 3
    assert len(pp) == 3


# ── fit_sphere ────────────────────────────────────────────────────────────────

def test_09_fit_sphere_unit_sphere():
    """6 axis-aligned points on unit sphere → center≈[0,0,0], radius≈1.0."""
    pts = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=float,
    )
    # outward normals = the points themselves (unit sphere)
    normals = pts.copy()
    center, radius, err = fit_sphere(pts, normals)
    np.testing.assert_allclose(center, [0, 0, 0], atol=0.1)
    np.testing.assert_allclose(radius, 1.0, atol=0.1)


def test_10_fit_sphere_returns_three_tuple():
    """fit_sphere returns (center, radius, fit_error)."""
    pts = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=float)
    normals = pts.copy()
    result = fit_sphere(pts, normals)
    assert len(result) == 3
    center, radius, err = result
    assert len(center) == 3


# ── fit_cylinder ──────────────────────────────────────────────────────────────

def test_11_fit_cylinder_radius_close_to_expected():
    """Points on cylinder wall (radius=2, axis=Z) → fitted radius close to 2."""
    angles = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    centroids = np.column_stack(
        [2 * np.cos(angles), 2 * np.sin(angles), np.zeros(24)]
    )
    # normals point radially outward (perpendicular to axis)
    normals = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(24)])
    axis, center, radius, err = fit_cylinder(centroids, normals)
    assert abs(radius - 2.0) < 0.5  # generous tolerance for RANSAC method


# ── region_grow ───────────────────────────────────────────────────────────────

def test_12_region_grow_single_face_one_region():
    """A single triangle mesh should produce exactly one region."""
    v, t = make_single_tri()
    groups = region_grow(v, t)
    assert len(groups) == 1
    assert sorted(groups[0]) == [0]


def test_13_region_grow_two_orthogonal_planes_two_regions():
    """Two orthogonal planes should produce at least 2 distinct regions."""
    v, t = make_two_planes()
    groups = region_grow(v, t, normal_tol=0.05, dist_tol=0.01)
    # May produce more than 2 groups but each orthogonal set must be separate
    assert len(groups) >= 2


def test_14_region_grow_box_top_face_same_region():
    """The two top-face triangles of the box share the same normal → one region."""
    v, t = make_box()
    groups = region_grow(v, t, normal_tol=0.05, dist_tol=0.01)
    # Find the group(s) that contain triangle 2 and 3 (top face)
    for g in groups:
        if 2 in g and 3 in g:
            # Both top triangles are in the same group
            return
    pytest.fail("Top-face triangles (indices 2, 3) not found in same region")


# ── recognize_features ────────────────────────────────────────────────────────

def test_15_recognize_features_returns_nonempty_list():
    """recognize_features on any valid mesh returns at least one feature."""
    v, t = make_box()
    features = recognize_features(v, t, min_faces=1)
    assert len(features) > 0


def test_16_recognize_features_box_all_plane():
    """All recognized features of a box should be PLANE type."""
    v, t = make_box()
    features = recognize_features(v, t, min_faces=1)
    for f in features:
        assert f.surface_type == SurfaceType.PLANE, (
            f"Expected PLANE, got {f.surface_type} for face_indices={f.face_indices}"
        )


def test_17_recognize_features_fit_error_small_for_box():
    """Plane fit error for a perfectly planar face should be very small."""
    v, t = make_box()
    features = recognize_features(v, t, min_faces=1)
    for f in features:
        assert f.fit_error < 0.1, f"fit_error {f.fit_error} too large for a planar face"


def test_18_recognize_features_plane_parameters_has_normal_key():
    """PLANE features must have 'normal' in their parameters dict."""
    v, t = make_box()
    features = recognize_features(v, t, min_faces=1)
    plane_features = [f for f in features if f.surface_type == SurfaceType.PLANE]
    assert len(plane_features) > 0
    for f in plane_features:
        assert "normal" in f.parameters
        assert "point" in f.parameters


# ── SurfaceType enum ──────────────────────────────────────────────────────────

def test_19_surface_type_enum_values():
    """SurfaceType enum must have PLANE, CYLINDER, SPHERE members."""
    assert SurfaceType.PLANE.value    == "plane"
    assert SurfaceType.CYLINDER.value == "cylinder"
    assert SurfaceType.SPHERE.value   == "sphere"


# ── RecognizedFeature dataclass ───────────────────────────────────────────────

def test_20_recognized_feature_has_expected_fields():
    """RecognizedFeature dataclass must have surface_type, face_indices, fit_error, parameters."""
    feat = RecognizedFeature(
        surface_type=SurfaceType.PLANE,
        face_indices=[0, 1],
        fit_error=0.001,
        parameters={"normal": [0, 0, 1], "point": [0, 0, 0]},
    )
    assert feat.surface_type == SurfaceType.PLANE
    assert feat.face_indices == [0, 1]
    assert feat.fit_error == 0.001
    assert "normal" in feat.parameters
    assert "point" in feat.parameters
