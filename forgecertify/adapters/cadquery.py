"""
ForgeCertify — CadQuery KernelAdapter.

Drives the ForgeCertify suite against CadQuery 2.x, which wraps OCCT through
a higher-level fluent API.

Capability profile
~~~~~~~~~~~~~~~~~~
  PRO tier — same B-rep core as OCP plus CadQuery's strong extrude/revolve/
  sweep/loft helpers.

Install
~~~~~~~
    pip install cadquery
    # or
    conda install -c conda-forge cadquery

References
~~~~~~~~~~
  * CadQuery 2.x documentation — https://cadquery.readthedocs.io
"""
from __future__ import annotations

import base64
import math
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cadquery as _cq
    _HAS_CQ = True
except ImportError:  # pragma: no cover
    _HAS_CQ = False

from adapters.base import KernelAdapter, KernelCapability, KernelCapabilityError


_SUPPORTED: frozenset[str] = frozenset({
    "primitives", "extrude", "revolve", "sweep", "loft",
    "boolean_union", "boolean_subtract", "boolean_intersect", "boolean_union_many",
    "fillet", "chamfer",
    "stl_export", "step_export", "step_import",
    "inertia_tensor", "moment_of_inertia", "analytic_primitives",
})


def _solid_from(obj):
    """Extract the underlying cadquery.Solid/Compound from a Workplane or Solid."""
    if hasattr(obj, "val"):
        return obj.val()
    return obj


def _props(solid) -> Tuple[float, float, List[float], List[List[float]]]:
    """Return (volume, surface_area, centroid, inertia_tensor_3x3) for a
    cadquery Solid/Compound. Uses OCC mass-properties under the hood.
    """
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.BRepGProp import (
        brepgprop_VolumeProperties,
        brepgprop_SurfaceProperties,
    )
    shape = solid.wrapped     # underlying TopoDS_Shape
    vp = GProp_GProps()
    brepgprop_VolumeProperties(shape, vp)
    sp = GProp_GProps()
    brepgprop_SurfaceProperties(shape, sp)
    com = vp.CentreOfMass()
    mat = vp.MatrixOfInertia()
    return (
        float(vp.Mass()),
        float(sp.Mass()),
        [com.X(), com.Y(), com.Z()],
        [
            [mat.Value(1, 1), mat.Value(1, 2), mat.Value(1, 3)],
            [mat.Value(2, 1), mat.Value(2, 2), mat.Value(2, 3)],
            [mat.Value(3, 1), mat.Value(3, 2), mat.Value(3, 3)],
        ],
    )


def _tess(solid, deflection: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """Tessellate a CadQuery solid → (vertices_float32, triangles_int32)."""
    verts, tris = solid.tessellate(deflection)
    v_arr = np.array([[v.x, v.y, v.z] for v in verts], dtype=np.float32) \
            if hasattr(verts[0] if verts else None, "x") \
            else np.array(verts, dtype=np.float32)
    t_arr = np.array(tris, dtype=np.int32)
    if v_arr.ndim == 1:
        v_arr = v_arr.reshape(-1, 3)
    if t_arr.ndim == 1:
        t_arr = t_arr.reshape(-1, 3)
    return v_arr, t_arr


def _bbox(solid) -> Dict[str, List[float]]:
    bb = solid.BoundingBox()
    return {
        "min": [bb.xmin, bb.ymin, bb.zmin],
        "max": [bb.xmax, bb.ymax, bb.zmax],
    }


class CadQueryAdapter(KernelAdapter):
    """ForgeCertify adapter backed by the CadQuery 2.x fluent API."""

    def __init__(self) -> None:
        if not _HAS_CQ:
            raise ImportError(
                "cadquery is not installed. Install with: pip install cadquery"
            )
        self._bodies: Dict[str, Any] = {}   # store cadquery Solid / Compound objs
        self._labels: Dict[str, str] = {}

    def kernel_name(self) -> str:
        return "cadquery"

    def kernel_version(self) -> str:
        try:
            return _cq.__version__
        except Exception:
            try:
                import importlib.metadata
                return importlib.metadata.version("cadquery")
            except Exception:
                return "unknown"

    def kernel_info(self) -> Dict[str, Any]:
        return {
            "name":       self.kernel_name(),
            "version":    self.kernel_version(),
            "backend":    "CadQuery 2.x (OCCT B-rep)",
            "native_cpp": True,
            "tier":       "pro",
        }

    def supports(self, capability: "str | KernelCapability") -> bool:
        cap = capability.value if hasattr(capability, "value") else str(capability)
        return cap in _SUPPORTED

    def reset(self) -> None:
        self._bodies.clear()
        self._labels.clear()

    # ── helpers ──────────────────────────────────────────────────────────────

    def _store(self, obj, label: str = "") -> str:
        bid = str(uuid.uuid4())
        self._bodies[bid] = _solid_from(obj)
        self._labels[bid] = label or bid[:8]
        return bid

    def _get(self, body_id: str):
        if body_id not in self._bodies:
            raise KeyError(f"Body {body_id!r} not found in CadQueryAdapter session")
        return self._bodies[body_id]

    # ── Primitives ────────────────────────────────────────────────────────────

    def create_box(self, x: float, y: float, z: float,
                   center: bool = False, label: str = "") -> Dict[str, Any]:
        wp = _cq.Workplane("XY").box(x, y, z, centered=(center, center, center))
        bid = self._store(wp, label or f"box_{x}x{y}x{z}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_sphere(self, radius: float, label: str = "") -> Dict[str, Any]:
        wp = _cq.Workplane("XY").sphere(radius)
        bid = self._store(wp, label or f"sphere_r{radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_cylinder(self, height: float, radius: float,
                        label: str = "") -> Dict[str, Any]:
        wp = _cq.Workplane("XY").cylinder(height, radius)
        bid = self._store(wp, label or f"cyl_h{height}_r{radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_cone(self, height: float, radius: float,
                    label: str = "") -> Dict[str, Any]:
        # CadQuery has no native cone; use the OCC primitive directly.
        from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCone
        shape = BRepPrimAPI_MakeCone(radius, 0.0, height).Shape()
        solid = _cq.Solid(shape)
        bid = self._store(solid, label or f"cone_h{height}_r{radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_torus(self, major_radius: float, minor_radius: float,
                     label: str = "") -> Dict[str, Any]:
        from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeTorus
        shape = BRepPrimAPI_MakeTorus(major_radius, minor_radius).Shape()
        solid = _cq.Solid(shape)
        bid = self._store(solid, label or f"torus_R{major_radius}_r{minor_radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    # ── Boolean operations ────────────────────────────────────────────────────

    def boolean_union(self, a_id: str, b_id: str) -> Dict[str, Any]:
        out = self._get(a_id).fuse(self._get(b_id))
        bid = self._store(out, "union")
        return {"id": bid, "ok": True}

    def boolean_subtract(self, a_id: str, b_id: str) -> Dict[str, Any]:
        out = self._get(a_id).cut(self._get(b_id))
        bid = self._store(out, "subtract")
        return {"id": bid, "ok": True}

    def boolean_intersect(self, a_id: str, b_id: str) -> Dict[str, Any]:
        out = self._get(a_id).intersect(self._get(b_id))
        bid = self._store(out, "intersect")
        return {"id": bid, "ok": True}

    # ── Transforms ────────────────────────────────────────────────────────────

    def translate(self, body_id: str, x: float, y: float, z: float) -> Dict[str, Any]:
        moved = self._get(body_id).translate(_cq.Vector(x, y, z))
        self._bodies[body_id] = moved
        return {"id": body_id, "ok": True}

    def rotate(self, body_id: str,
               x_deg: float, y_deg: float, z_deg: float) -> Dict[str, Any]:
        obj = self._get(body_id)
        origin = _cq.Vector(0, 0, 0)
        for axis, ang in (
            (_cq.Vector(1, 0, 0), x_deg),
            (_cq.Vector(0, 1, 0), y_deg),
            (_cq.Vector(0, 0, 1), z_deg),
        ):
            if abs(ang) >= 1e-12:
                obj = obj.rotate(origin, axis, ang)
        self._bodies[body_id] = obj
        return {"id": body_id, "ok": True}

    def scale_body(self, body_id: str,
                   sx: float, sy: float, sz: float) -> Dict[str, Any]:
        # No native non-uniform scale in CadQuery — fall back to OCC.
        from OCC.Core.gp import gp_Trsf, gp_Pnt
        trsf = gp_Trsf()
        if abs(sx - sy) < 1e-12 and abs(sy - sz) < 1e-12:
            trsf.SetScale(gp_Pnt(0, 0, 0), float(sx))
        else:
            trsf.SetValues(sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, sz, 0)
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
        out = BRepBuilderAPI_Transform(self._get(body_id).wrapped, trsf, True).Shape()
        self._bodies[body_id] = _cq.Solid(out)
        return {"id": body_id, "ok": True}

    def mirror(self, body_id: str, normal: List[float]) -> Dict[str, Any]:
        from OCC.Core.gp import gp_Trsf, gp_Ax2, gp_Pnt, gp_Dir
        from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
        trsf = gp_Trsf()
        trsf.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0),
                              gp_Dir(normal[0], normal[1], normal[2])))
        out = BRepBuilderAPI_Transform(self._get(body_id).wrapped, trsf, True).Shape()
        self._bodies[body_id] = _cq.Solid(out)
        return {"id": body_id, "ok": True}

    # ── Query ─────────────────────────────────────────────────────────────────

    def get_body(self, body_id: str) -> Dict[str, Any]:
        solid = self._get(body_id)
        volume, area, centroid, inertia = _props(solid)
        verts, tris = _tess(solid)
        return {
            "id":             body_id,
            "label":          self._labels.get(body_id, ""),
            "volume":         volume,
            "surface_area":   area,
            "centroid":       centroid,
            "inertia_tensor": inertia,
            "bounding_box":   _bbox(solid),
            "vertex_count":   int(len(verts)),
            "triangle_count": int(len(tris)),
        }

    def get_mesh(self, body_id: str) -> Dict[str, Any]:
        verts, tris = _tess(self._get(body_id))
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
        if body_id in self._bodies:
            del self._bodies[body_id]
            self._labels.pop(body_id, None)
            return True
        return False

    # ── Edge ops ─────────────────────────────────────────────────────────────

    def fillet(self, body_id: str, radius: float,
               edge_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        wp = _cq.Workplane("XY").newObject([self._get(body_id)])
        if edge_indices is None:
            out = wp.edges().fillet(radius)
        else:
            edges = wp.edges().objects
            sel = [edges[i] for i in edge_indices if 0 <= i < len(edges)]
            out = wp.newObject(sel).fillet(radius)
        bid = self._store(out, "fillet")
        return {"id": bid, "ok": True}

    def chamfer(self, body_id: str, distance: float,
                edge_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        wp = _cq.Workplane("XY").newObject([self._get(body_id)])
        if edge_indices is None:
            out = wp.edges().chamfer(distance)
        else:
            edges = wp.edges().objects
            sel = [edges[i] for i in edge_indices if 0 <= i < len(edges)]
            out = wp.newObject(sel).chamfer(distance)
        bid = self._store(out, "chamfer")
        return {"id": bid, "ok": True}

    # ── Sweeps / Extrude / Revolve / Loft ────────────────────────────────────

    def extrude(self, profile_pts: List[Tuple[float, float]],
                height: float, label: str = "") -> Dict[str, Any]:
        wp = (_cq.Workplane("XY")
              .polyline(list(profile_pts))
              .close()
              .extrude(height))
        bid = self._store(wp, label or "extrude")
        return {"id": bid, "ok": True}

    def revolve(self, profile_pts: List[Tuple[float, float]],
                angle_deg: float = 360.0, label: str = "") -> Dict[str, Any]:
        wp = (_cq.Workplane("XZ")
              .polyline(list(profile_pts))
              .close()
              .revolve(angle_deg))
        bid = self._store(wp, label or "revolve")
        return {"id": bid, "ok": True}

    def sweep_along_path(self, profile_pts: List[Tuple[float, float]],
                         path_pts: List[Tuple[float, float, float]],
                         label: str = "") -> Dict[str, Any]:
        path = _cq.Workplane("XY").spline(list(path_pts)).wire()
        prof = (_cq.Workplane("XY")
                .polyline(list(profile_pts))
                .close())
        out = prof.sweep(path)
        bid = self._store(out, label or "sweep")
        return {"id": bid, "ok": True}

    def loft_sections(self, sections: List[List[Tuple[float, float, float]]],
                      label: str = "") -> Dict[str, Any]:
        if len(sections) < 2:
            raise ValueError("loft requires at least 2 sections")
        # Build wires for each section, then loft.
        wp = _cq.Workplane("XY")
        for sec in sections:
            wp = wp.workplaneFromTagged("XY") if False else wp
            wp = wp.polyline([(p[0], p[1]) for p in sec]).close()
        out = wp.loft(combine=True)
        bid = self._store(out, label or "loft")
        return {"id": bid, "ok": True}

    # ── I/O ───────────────────────────────────────────────────────────────────

    def export_stl(self, body_id: str, path: str,
                   binary: bool = True) -> str:
        solid = self._get(body_id)
        _cq.exporters.export(_cq.Workplane("XY").newObject([solid]), path,
                             exportType="STL")
        return path

    def export_step(self, body_id: str, path: str) -> str:
        solid = self._get(body_id)
        _cq.exporters.export(_cq.Workplane("XY").newObject([solid]), path,
                             exportType="STEP")
        return path

    def import_step(self, path: str, label: str = "") -> Dict[str, Any]:
        imp = _cq.importers.importStep(path)
        bid = self._store(imp, label or "step_import")
        return {"id": bid, "ok": True}
