"""
ForgeCertify — FreeCAD KernelAdapter.

Drives the ForgeCertify suite against FreeCAD's Part workbench (OCCT-backed).

Capability profile
~~~~~~~~~~~~~~~~~~
  PRO tier — full B-rep, NURBS, exact analytic primitives, STEP I/O.

Install
~~~~~~~
    conda install -c conda-forge freecad
    # or system package (Debian/Ubuntu):
    sudo apt install freecad
    # FreeCAD ships a ``FreeCAD`` Python module on its embedded interpreter.

If running under stock CPython, ensure FreeCAD's lib dir is on PYTHONPATH:
    export PYTHONPATH=/usr/lib/freecad/lib:$PYTHONPATH

References
~~~~~~~~~~
  * FreeCAD Part Module reference — https://wiki.freecad.org/Part_Module
"""
from __future__ import annotations

import base64
import math
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import FreeCAD as _FC
    import Part as _Part
    _HAS_FREECAD = True
except ImportError:  # pragma: no cover
    _HAS_FREECAD = False

from adapters.base import KernelAdapter, KernelCapability, KernelCapabilityError


_SUPPORTED: frozenset[str] = frozenset({
    "primitives", "extrude", "revolve", "sweep", "loft",
    "boolean_union", "boolean_subtract", "boolean_intersect", "boolean_union_many",
    "fillet", "chamfer",
    "stl_export", "step_export", "step_import",
    "inertia_tensor", "moment_of_inertia", "analytic_primitives",
    "healing",
})


class FreeCADAdapter(KernelAdapter):
    """ForgeCertify adapter backed by FreeCAD's Part workbench."""

    def __init__(self) -> None:
        if not _HAS_FREECAD:
            raise ImportError(
                "FreeCAD Python bindings are not importable. "
                "Install with: conda install -c conda-forge freecad "
                "(or set PYTHONPATH to your system FreeCAD lib dir)."
            )
        self._bodies: Dict[str, Any] = {}
        self._labels: Dict[str, str] = {}

    def kernel_name(self) -> str:
        return "freecad"

    def kernel_version(self) -> str:
        try:
            return ".".join(_FC.Version()[:3])
        except Exception:
            return "unknown"

    def kernel_info(self) -> Dict[str, Any]:
        return {
            "name":       self.kernel_name(),
            "version":    self.kernel_version(),
            "backend":    "FreeCAD Part workbench (OCCT)",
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

    def _store(self, shape, label: str = "") -> str:
        bid = str(uuid.uuid4())
        self._bodies[bid] = shape
        self._labels[bid] = label or bid[:8]
        return bid

    def _get(self, body_id: str):
        if body_id not in self._bodies:
            raise KeyError(f"Body {body_id!r} not found in FreeCADAdapter session")
        return self._bodies[body_id]

    @staticmethod
    def _props(shape) -> Tuple[float, float, List[float], List[List[float]]]:
        com = shape.CenterOfMass
        m = shape.MatrixOfInertia
        # FreeCAD.Matrix has elements A11..A44. Inertia is the upper-left 3×3.
        inertia = [
            [m.A11, m.A12, m.A13],
            [m.A21, m.A22, m.A23],
            [m.A31, m.A32, m.A33],
        ]
        return (
            float(shape.Volume),
            float(shape.Area),
            [com.x, com.y, com.z],
            inertia,
        )

    @staticmethod
    def _tess(shape, deflection: float = 0.1):
        points, facets = shape.tessellate(deflection)
        verts = np.array([[p.x, p.y, p.z] for p in points], dtype=np.float32)
        tris  = np.array(facets, dtype=np.int32)
        if verts.size == 0:
            verts = np.zeros((0, 3), dtype=np.float32)
        if tris.size == 0:
            tris  = np.zeros((0, 3), dtype=np.int32)
        return verts, tris

    @staticmethod
    def _bbox(shape) -> Dict[str, List[float]]:
        bb = shape.BoundBox
        return {
            "min": [bb.XMin, bb.YMin, bb.ZMin],
            "max": [bb.XMax, bb.YMax, bb.ZMax],
        }

    # ── Primitives ───────────────────────────────────────────────────────────

    def create_box(self, x: float, y: float, z: float,
                   center: bool = False, label: str = "") -> Dict[str, Any]:
        shape = _Part.makeBox(x, y, z)
        if center:
            shape.translate(_FC.Vector(-x / 2, -y / 2, -z / 2))
        bid = self._store(shape, label or f"box_{x}x{y}x{z}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_sphere(self, radius: float, label: str = "") -> Dict[str, Any]:
        shape = _Part.makeSphere(radius)
        bid = self._store(shape, label or f"sphere_r{radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_cylinder(self, height: float, radius: float,
                        label: str = "") -> Dict[str, Any]:
        shape = _Part.makeCylinder(radius, height)
        bid = self._store(shape, label or f"cyl_h{height}_r{radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_cone(self, height: float, radius: float,
                    label: str = "") -> Dict[str, Any]:
        # radius1 = base, radius2 = top.  Apex → radius2 = 0.
        shape = _Part.makeCone(radius, 0.0, height)
        bid = self._store(shape, label or f"cone_h{height}_r{radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_torus(self, major_radius: float, minor_radius: float,
                     label: str = "") -> Dict[str, Any]:
        shape = _Part.makeTorus(major_radius, minor_radius)
        bid = self._store(shape, label or f"torus_R{major_radius}_r{minor_radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    # ── Boolean ──────────────────────────────────────────────────────────────

    def boolean_union(self, a_id: str, b_id: str) -> Dict[str, Any]:
        out = self._get(a_id).fuse(self._get(b_id))
        bid = self._store(out, "union")
        return {"id": bid, "ok": True}

    def boolean_subtract(self, a_id: str, b_id: str) -> Dict[str, Any]:
        out = self._get(a_id).cut(self._get(b_id))
        bid = self._store(out, "subtract")
        return {"id": bid, "ok": True}

    def boolean_intersect(self, a_id: str, b_id: str) -> Dict[str, Any]:
        out = self._get(a_id).common(self._get(b_id))
        bid = self._store(out, "intersect")
        return {"id": bid, "ok": True}

    # ── Transforms ───────────────────────────────────────────────────────────

    def translate(self, body_id: str, x: float, y: float, z: float) -> Dict[str, Any]:
        s = self._get(body_id).copy()
        s.translate(_FC.Vector(x, y, z))
        self._bodies[body_id] = s
        return {"id": body_id, "ok": True}

    def rotate(self, body_id: str,
               x_deg: float, y_deg: float, z_deg: float) -> Dict[str, Any]:
        s = self._get(body_id).copy()
        origin = _FC.Vector(0, 0, 0)
        for axis, ang in (
            (_FC.Vector(1, 0, 0), x_deg),
            (_FC.Vector(0, 1, 0), y_deg),
            (_FC.Vector(0, 0, 1), z_deg),
        ):
            if abs(ang) >= 1e-12:
                s.rotate(origin, axis, ang)
        self._bodies[body_id] = s
        return {"id": body_id, "ok": True}

    def scale_body(self, body_id: str,
                   sx: float, sy: float, sz: float) -> Dict[str, Any]:
        s = self._get(body_id).copy()
        if abs(sx - sy) < 1e-12 and abs(sy - sz) < 1e-12:
            s.scale(float(sx))
        else:
            # FreeCAD has no built-in non-uniform scale; build a Placement-Matrix.
            mat = _FC.Matrix()
            mat.A11 = sx; mat.A22 = sy; mat.A33 = sz
            s = s.transformGeometry(mat)
        self._bodies[body_id] = s
        return {"id": body_id, "ok": True}

    def mirror(self, body_id: str, normal: List[float]) -> Dict[str, Any]:
        s = self._get(body_id).copy()
        out = s.mirror(_FC.Vector(0, 0, 0),
                       _FC.Vector(normal[0], normal[1], normal[2]))
        self._bodies[body_id] = out
        return {"id": body_id, "ok": True}

    # ── Query ────────────────────────────────────────────────────────────────

    def get_body(self, body_id: str) -> Dict[str, Any]:
        shape = self._get(body_id)
        volume, area, centroid, inertia = self._props(shape)
        verts, tris = self._tess(shape)
        return {
            "id":             body_id,
            "label":          self._labels.get(body_id, ""),
            "volume":         volume,
            "surface_area":   area,
            "centroid":       centroid,
            "inertia_tensor": inertia,
            "bounding_box":   self._bbox(shape),
            "vertex_count":   int(len(verts)),
            "triangle_count": int(len(tris)),
        }

    def get_mesh(self, body_id: str) -> Dict[str, Any]:
        verts, tris = self._tess(self._get(body_id))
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
        shape = self._get(body_id)
        edges = shape.Edges
        if edge_indices is None:
            target = edges
        else:
            target = [edges[i] for i in edge_indices if 0 <= i < len(edges)]
        out = shape.makeFillet(radius, target)
        bid = self._store(out, "fillet")
        return {"id": bid, "ok": True}

    def chamfer(self, body_id: str, distance: float,
                edge_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        shape = self._get(body_id)
        edges = shape.Edges
        if edge_indices is None:
            target = edges
        else:
            target = [edges[i] for i in edge_indices if 0 <= i < len(edges)]
        out = shape.makeChamfer(distance, target)
        bid = self._store(out, "chamfer")
        return {"id": bid, "ok": True}

    # ── Sweeps / Extrude / Revolve / Loft ────────────────────────────────────

    def extrude(self, profile_pts: List[Tuple[float, float]],
                height: float, label: str = "") -> Dict[str, Any]:
        pts = [_FC.Vector(x, y, 0) for (x, y) in profile_pts]
        if pts[0] != pts[-1]:
            pts.append(pts[0])
        wire = _Part.makePolygon(pts)
        face = _Part.Face(wire)
        out = face.extrude(_FC.Vector(0, 0, height))
        bid = self._store(out, label or "extrude")
        return {"id": bid, "ok": True}

    def revolve(self, profile_pts: List[Tuple[float, float]],
                angle_deg: float = 360.0, label: str = "") -> Dict[str, Any]:
        # XZ plane profile, revolve around Z axis.
        pts = [_FC.Vector(x, 0, y) for (x, y) in profile_pts]
        if pts[0] != pts[-1]:
            pts.append(pts[0])
        wire = _Part.makePolygon(pts)
        face = _Part.Face(wire)
        out = face.revolve(_FC.Vector(0, 0, 0), _FC.Vector(0, 0, 1), angle_deg)
        bid = self._store(out, label or "revolve")
        return {"id": bid, "ok": True}

    def loft_sections(self, sections: List[List[Tuple[float, float, float]]],
                      label: str = "") -> Dict[str, Any]:
        if len(sections) < 2:
            raise ValueError("loft requires at least 2 sections")
        wires = []
        for sec in sections:
            pts = [_FC.Vector(*p) for p in sec]
            if pts[0] != pts[-1]:
                pts.append(pts[0])
            wires.append(_Part.makePolygon(pts))
        out = _Part.makeLoft(wires, True, False)
        bid = self._store(out, label or "loft")
        return {"id": bid, "ok": True}

    # ── I/O ──────────────────────────────────────────────────────────────────

    def export_stl(self, body_id: str, path: str,
                   binary: bool = True) -> str:
        import Mesh
        mesh = Mesh.Mesh(self._get(body_id).tessellate(0.1))
        mesh.write(path)
        return path

    def export_step(self, body_id: str, path: str) -> str:
        _Part.export([self._get(body_id)], path)
        return path

    def import_step(self, path: str, label: str = "") -> Dict[str, Any]:
        # Part.read returns a compound shape.
        shape = _Part.read(path)
        bid = self._store(shape, label or "step_import")
        return {"id": bid, "ok": True}
