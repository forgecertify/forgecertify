"""
ForgeCertify — Blender (bpy) KernelAdapter.

Drives the ForgeCertify suite against Blender's BMesh-backed boolean engine.
Works both when run inside Blender's bundled Python and when ``bpy`` is
installed as a pip package against stock CPython.

Capability profile
~~~~~~~~~~~~~~~~~~
  COMMUNITY tier — mesh kernel only, no analytic primitives.

Install
~~~~~~~
    pip install bpy
    # or run from Blender's bundled Python interpreter.

References
~~~~~~~~~~
  * Blender Python API — https://docs.blender.org/api/current/index.html
"""
from __future__ import annotations

import base64
import math
import struct
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import bpy as _bpy
    import bmesh as _bmesh
    import mathutils as _mu
    _HAS_BPY = True
except ImportError:  # pragma: no cover
    _HAS_BPY = False

from adapters.base import KernelAdapter, KernelCapability, KernelCapabilityError


_SUPPORTED: frozenset[str] = frozenset({
    "primitives",
    "boolean_union", "boolean_subtract", "boolean_intersect", "boolean_union_many",
    "smooth", "decimation",
    "stl_export",
    "inertia_tensor", "moment_of_inertia",
})


# ── helpers ──────────────────────────────────────────────────────────────────

def _ensure_clean_scene():
    """Headless safety: make sure there's an empty scene to play in."""
    if not _HAS_BPY:
        return
    try:
        if _bpy.context.scene is None:
            _bpy.ops.wm.read_factory_settings(use_empty=True)
    except Exception:
        try:
            _bpy.ops.wm.read_factory_settings(use_empty=True)
        except Exception:
            pass


def _obj_to_arrays(obj) -> Tuple[np.ndarray, np.ndarray]:
    """Return (vertices_f32, triangles_i32) for a Blender mesh object."""
    me = obj.data
    me.calc_loop_triangles()
    verts = np.array([(v.co.x, v.co.y, v.co.z) for v in me.vertices],
                     dtype=np.float32)
    tris  = np.array([t.vertices[:] for t in me.loop_triangles],
                     dtype=np.int32)
    if verts.size == 0:
        verts = np.zeros((0, 3), dtype=np.float32)
    if tris.size == 0:
        tris  = np.zeros((0, 3), dtype=np.int32)
    return verts, tris


def _mesh_props(verts: np.ndarray, tris: np.ndarray) -> Dict[str, Any]:
    """Divergence-theorem mass properties (unit density)."""
    if len(tris) == 0:
        return {
            "volume": 0.0, "surface_area": 0.0,
            "centroid": [0.0, 0.0, 0.0],
            "inertia_tensor": [[0.0]*3 for _ in range(3)],
        }
    v = verts.astype(np.float64)
    t = tris
    v0, v1, v2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    cross = np.cross(v1, v2)
    d     = np.einsum("ij,ij->i", v0, cross)
    vol_signed = float(np.sum(d) / 6.0)
    volume = abs(vol_signed)
    sign   = 1.0 if vol_signed >= 0 else -1.0
    area   = float(np.sum(np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)) / 2.0)
    if volume < 1e-30:
        return {
            "volume": 0.0, "surface_area": area,
            "centroid": [0.0, 0.0, 0.0],
            "inertia_tensor": [[0.0]*3 for _ in range(3)],
        }
    cx = sign * np.sum((v0[:, 0] + v1[:, 0] + v2[:, 0]) * d) / (24.0 * volume)
    cy = sign * np.sum((v0[:, 1] + v1[:, 1] + v2[:, 1]) * d) / (24.0 * volume)
    cz = sign * np.sum((v0[:, 2] + v1[:, 2] + v2[:, 2]) * d) / (24.0 * volume)
    def _moi_axis(ai, bi):
        a0, a1, a2 = v0[:, ai], v1[:, ai], v2[:, ai]
        b0, b1, b2 = v0[:, bi], v1[:, bi], v2[:, bi]
        s_a = a0**2 + a1**2 + a2**2 + a0*a1 + a1*a2 + a0*a2
        s_b = b0**2 + b1**2 + b2**2 + b0*b1 + b1*b2 + b0*b2
        return float(sign * np.sum((s_a + s_b) * d) / 60.0)
    def _moi_cross(ai, bi):
        xa0, xa1, xa2 = v0[:, ai], v1[:, ai], v2[:, ai]
        xb0, xb1, xb2 = v0[:, bi], v1[:, bi], v2[:, bi]
        s = (2*xa0*xb0 + 2*xa1*xb1 + 2*xa2*xb2
             + xa0*xb1 + xa1*xb0 + xa1*xb2 + xa2*xb1
             + xa0*xb2 + xa2*xb0)
        return float(-sign * np.sum(s * d) / 120.0)
    ixx = _moi_axis(1, 2); iyy = _moi_axis(0, 2); izz = _moi_axis(0, 1)
    ixy = _moi_cross(0, 1); ixz = _moi_cross(0, 2); iyz = _moi_cross(1, 2)
    return {
        "volume": volume, "surface_area": area,
        "centroid": [cx, cy, cz],
        "inertia_tensor": [
            [ixx, ixy, ixz],
            [ixy, iyy, iyz],
            [ixz, iyz, izz],
        ],
    }


class BlenderAdapter(KernelAdapter):
    """ForgeCertify adapter backed by Blender's bmesh boolean engine."""

    def __init__(self) -> None:
        if not _HAS_BPY:
            raise ImportError(
                "Blender bpy is not importable. "
                "Install with: pip install bpy "
                "(or run inside Blender's bundled Python interpreter)."
            )
        _ensure_clean_scene()
        # ``_bodies`` maps a body-id string to a Blender Object instance.
        self._bodies: Dict[str, Any] = {}
        self._labels: Dict[str, str] = {}

    def kernel_name(self) -> str:
        return "blender"

    def kernel_version(self) -> str:
        try:
            return _bpy.app.version_string
        except Exception:
            return "unknown"

    def kernel_info(self) -> Dict[str, Any]:
        return {
            "name":       self.kernel_name(),
            "version":    self.kernel_version(),
            "backend":    "Blender bmesh boolean engine",
            "native_cpp": True,
            "tier":       "community",
        }

    def supports(self, capability: "str | KernelCapability") -> bool:
        cap = capability.value if hasattr(capability, "value") else str(capability)
        return cap in _SUPPORTED

    def reset(self) -> None:
        # Delete every mesh + curve + empty in the scene.
        try:
            _bpy.ops.object.select_all(action="SELECT")
            _bpy.ops.object.delete()
        except Exception:
            # Headless context: iterate manually.
            for obj in list(_bpy.data.objects):
                try:
                    _bpy.data.objects.remove(obj, do_unlink=True)
                except Exception:
                    pass
            for me in list(_bpy.data.meshes):
                try:
                    _bpy.data.meshes.remove(me, do_unlink=True)
                except Exception:
                    pass
        self._bodies.clear()
        self._labels.clear()

    # ── helpers ──────────────────────────────────────────────────────────────

    def _take_active(self, label: str) -> str:
        """Move the just-created active object into our registry."""
        obj = _bpy.context.active_object
        if obj is None:
            # Some headless contexts don't set active_object after primitive ops;
            # fall back to the last data.objects entry.
            obj = _bpy.data.objects[-1] if len(_bpy.data.objects) else None
        if obj is None:
            raise RuntimeError("Blender primitive op produced no object")
        # Apply any pending transform so vertices are baked in world space.
        try:
            _bpy.ops.object.transform_apply(
                location=True, rotation=True, scale=True
            )
        except Exception:
            pass
        bid = str(uuid.uuid4())
        self._bodies[bid] = obj
        self._labels[bid] = label or bid[:8]
        obj.name = self._labels[bid]
        return bid

    def _get(self, body_id: str):
        if body_id not in self._bodies:
            raise KeyError(f"Body {body_id!r} not found in BlenderAdapter session")
        return self._bodies[body_id]

    # ── Primitives ───────────────────────────────────────────────────────────

    def create_box(self, x: float, y: float, z: float,
                   center: bool = False, label: str = "") -> Dict[str, Any]:
        # primitive_cube_add uses ``size`` as the side length when scale is 1.
        loc = (0, 0, 0) if center else (x / 2, y / 2, z / 2)
        _bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        bid = self._take_active(label or f"box_{x}x{y}x{z}")
        obj = self._bodies[bid]
        obj.scale = (x, y, z)
        try:
            _bpy.ops.object.transform_apply(scale=True)
        except Exception:
            pass
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_sphere(self, radius: float, label: str = "") -> Dict[str, Any]:
        _bpy.ops.mesh.primitive_uv_sphere_add(
            radius=radius, segments=64, ring_count=32, location=(0, 0, 0)
        )
        return {"id": self._take_active(label or f"sphere_r{radius}"),
                "ok": True}

    def create_cylinder(self, height: float, radius: float,
                        label: str = "") -> Dict[str, Any]:
        _bpy.ops.mesh.primitive_cylinder_add(
            radius=radius, depth=height, vertices=64,
            location=(0, 0, height / 2.0),
        )
        return {"id": self._take_active(label or f"cyl_h{height}_r{radius}"),
                "ok": True}

    def create_cone(self, height: float, radius: float,
                    label: str = "") -> Dict[str, Any]:
        _bpy.ops.mesh.primitive_cone_add(
            radius1=radius, radius2=0.0, depth=height,
            vertices=64, location=(0, 0, height / 2.0),
        )
        return {"id": self._take_active(label or f"cone_h{height}_r{radius}"),
                "ok": True}

    def create_torus(self, major_radius: float, minor_radius: float,
                     label: str = "") -> Dict[str, Any]:
        _bpy.ops.mesh.primitive_torus_add(
            major_radius=major_radius, minor_radius=minor_radius,
            major_segments=64, minor_segments=32, location=(0, 0, 0),
        )
        return {"id": self._take_active(
            label or f"torus_R{major_radius}_r{minor_radius}"),
                "ok": True}

    # ── Boolean ──────────────────────────────────────────────────────────────

    def _bool(self, a_id: str, b_id: str, op: str, label: str) -> str:
        a = self._get(a_id)
        b = self._get(b_id)
        # Duplicate ``a`` so we don't destroy the input operand.
        new_data = a.data.copy()
        new_obj  = _bpy.data.objects.new(label, new_data)
        _bpy.context.collection.objects.link(new_obj)
        try:
            _bpy.context.view_layer.objects.active = new_obj
        except Exception:
            pass
        mod = new_obj.modifiers.new("bool", "BOOLEAN")
        mod.object    = b
        mod.operation = op       # "UNION" / "DIFFERENCE" / "INTERSECT"
        try:
            mod.solver = "EXACT"
        except Exception:
            pass
        try:
            _bpy.ops.object.modifier_apply(modifier="bool")
        except RuntimeError:
            # No active context — apply the modifier programmatically.
            depsgraph = _bpy.context.evaluated_depsgraph_get()
            eval_obj  = new_obj.evaluated_get(depsgraph)
            new_mesh  = _bpy.data.meshes.new_from_object(eval_obj)
            new_obj.modifiers.remove(mod)
            old = new_obj.data
            new_obj.data = new_mesh
            try:
                _bpy.data.meshes.remove(old)
            except Exception:
                pass
        bid = str(uuid.uuid4())
        self._bodies[bid] = new_obj
        self._labels[bid] = label
        return bid

    def boolean_union(self, a_id: str, b_id: str) -> Dict[str, Any]:
        return {"id": self._bool(a_id, b_id, "UNION", "union"), "ok": True}

    def boolean_subtract(self, a_id: str, b_id: str) -> Dict[str, Any]:
        return {"id": self._bool(a_id, b_id, "DIFFERENCE", "subtract"), "ok": True}

    def boolean_intersect(self, a_id: str, b_id: str) -> Dict[str, Any]:
        return {"id": self._bool(a_id, b_id, "INTERSECT", "intersect"), "ok": True}

    # ── Transforms ───────────────────────────────────────────────────────────

    def translate(self, body_id: str, x: float, y: float, z: float) -> Dict[str, Any]:
        obj = self._get(body_id)
        obj.location = (obj.location.x + x, obj.location.y + y, obj.location.z + z)
        try:
            _bpy.context.view_layer.objects.active = obj
            _bpy.ops.object.transform_apply(location=True)
        except Exception:
            pass
        return {"id": body_id, "ok": True}

    def rotate(self, body_id: str,
               x_deg: float, y_deg: float, z_deg: float) -> Dict[str, Any]:
        obj = self._get(body_id)
        obj.rotation_euler = (math.radians(x_deg),
                              math.radians(y_deg),
                              math.radians(z_deg))
        try:
            _bpy.context.view_layer.objects.active = obj
            _bpy.ops.object.transform_apply(rotation=True)
        except Exception:
            pass
        return {"id": body_id, "ok": True}

    def scale_body(self, body_id: str,
                   sx: float, sy: float, sz: float) -> Dict[str, Any]:
        obj = self._get(body_id)
        obj.scale = (sx, sy, sz)
        try:
            _bpy.context.view_layer.objects.active = obj
            _bpy.ops.object.transform_apply(scale=True)
        except Exception:
            pass
        return {"id": body_id, "ok": True}

    def mirror(self, body_id: str, normal: List[float]) -> Dict[str, Any]:
        # Implement via vertex transform — no global context required.
        obj = self._get(body_id)
        n = np.array(normal[:3], dtype=np.float64)
        n = n / max(np.linalg.norm(n), 1e-30)
        R = np.eye(3) - 2.0 * np.outer(n, n)
        me = obj.data
        for v in me.vertices:
            x, y, z = v.co
            x2, y2, z2 = R @ np.array([x, y, z])
            v.co = _mu.Vector((x2, y2, z2))
        # Flip face winding so normals stay outward.
        for poly in me.polygons:
            verts = list(poly.vertices)
            poly.vertices = list(reversed(verts))
        me.update()
        return {"id": body_id, "ok": True}

    # ── Query ────────────────────────────────────────────────────────────────

    def get_body(self, body_id: str) -> Dict[str, Any]:
        obj = self._get(body_id)
        verts, tris = _obj_to_arrays(obj)
        props = _mesh_props(verts, tris)
        bb = [obj.matrix_world @ _mu.Vector(c) for c in obj.bound_box]
        bb_xyz = np.array([[v.x, v.y, v.z] for v in bb])
        return {
            "id":             body_id,
            "label":          self._labels.get(body_id, ""),
            "volume":         props["volume"],
            "surface_area":   props["surface_area"],
            "centroid":       props["centroid"],
            "inertia_tensor": props["inertia_tensor"],
            "bounding_box": {
                "min": bb_xyz.min(axis=0).tolist(),
                "max": bb_xyz.max(axis=0).tolist(),
            },
            "vertex_count":   int(len(verts)),
            "triangle_count": int(len(tris)),
        }

    def get_mesh(self, body_id: str) -> Dict[str, Any]:
        verts, tris = _obj_to_arrays(self._get(body_id))
        return {
            "body_id":        body_id,
            "vertex_count":   int(len(verts)),
            "triangle_count": int(len(tris)),
            "vertices_b64":   base64.b64encode(verts.tobytes()).decode(),
            "triangles_b64":  base64.b64encode(tris.tobytes()).decode(),
            "vertex_dtype":   "float32",
            "triangle_dtype": "int32",
        }

    def list_bodies(self) -> List[str]:
        return list(self._bodies.keys())

    def delete_body(self, body_id: str) -> bool:
        if body_id not in self._bodies:
            return False
        obj = self._bodies.pop(body_id)
        self._labels.pop(body_id, None)
        try:
            _bpy.data.objects.remove(obj, do_unlink=True)
        except Exception:
            pass
        return True

    # ── Mesh ops ─────────────────────────────────────────────────────────────

    def smooth_out(self, body_id: str, iterations: int = 3,
                   strength: float = 0.5) -> Dict[str, Any]:
        obj = self._get(body_id)
        try:
            _bpy.context.view_layer.objects.active = obj
            mod = obj.modifiers.new("smooth", "SMOOTH")
            mod.factor      = strength
            mod.iterations  = iterations
            _bpy.ops.object.modifier_apply(modifier="smooth")
        except Exception:
            # Bake via depsgraph if op context is missing.
            depsgraph = _bpy.context.evaluated_depsgraph_get()
            eval_obj  = obj.evaluated_get(depsgraph)
            new_mesh  = _bpy.data.meshes.new_from_object(eval_obj)
            old = obj.data
            obj.data = new_mesh
            try:
                _bpy.data.meshes.remove(old)
            except Exception:
                pass
        return {"id": body_id, "ok": True}

    # ── I/O ──────────────────────────────────────────────────────────────────

    def export_stl(self, body_id: str, path: str,
                   binary: bool = True) -> str:
        verts, tris = _obj_to_arrays(self._get(body_id))
        with open(path, "wb") as fh:
            fh.write(b"\x00" * 80)
            fh.write(struct.pack("<I", len(tris)))
            for t in tris:
                v0, v1, v2 = verts[t[0]], verts[t[1]], verts[t[2]]
                n = np.cross(v1 - v0, v2 - v0)
                nlen = np.linalg.norm(n)
                if nlen > 0:
                    n = n / nlen
                fh.write(struct.pack("<3f", *n.astype(np.float32)))
                fh.write(struct.pack("<3f", *v0))
                fh.write(struct.pack("<3f", *v1))
                fh.write(struct.pack("<3f", *v2))
                fh.write(b"\x00\x00")
        return path
