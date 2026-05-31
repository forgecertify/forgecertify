"""
ForgeCertify — OCP (OpenCASCADE) KernelAdapter.

Drives the ForgeCertify suite against ``pythonocc-core`` — the canonical
Python bindings for OpenCASCADE Technology (OCCT), the open-source B-rep
kernel used by FreeCAD, KiCad, and many others.

Capability profile
~~~~~~~~~~~~~~~~~~
  PRO tier — full B-rep, NURBS, exact analytic primitives, STEP I/O.

Install
~~~~~~~
    conda install -c conda-forge pythonocc-core
    # or
    pip install pythonocc-core

References
~~~~~~~~~~
  * Mounier, T. et al. — *OpenCASCADE Technology Reference Manual*, v7.7
  * Paviot, T. — *pythonocc-core* — https://github.com/tpaviot/pythonocc-core
"""
from __future__ import annotations

import base64
import struct
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from OCC.Core.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeSphere,
        BRepPrimAPI_MakeCylinder,
        BRepPrimAPI_MakeCone,
        BRepPrimAPI_MakeTorus,
        BRepPrimAPI_MakePrism,
        BRepPrimAPI_MakeRevol,
    )
    from OCC.Core.BRepAlgoAPI import (
        BRepAlgoAPI_Fuse,
        BRepAlgoAPI_Cut,
        BRepAlgoAPI_Common,
    )
    from OCC.Core.BRepFilletAPI import (
        BRepFilletAPI_MakeFillet,
        BRepFilletAPI_MakeChamfer,
    )
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.BRepGProp import (
        brepgprop_VolumeProperties,
        brepgprop_SurfaceProperties,
    )
    from OCC.Core.gp import (
        gp_Pnt, gp_Vec, gp_Dir, gp_Ax1, gp_Ax2, gp_Trsf, gp_Pln, gp_OZ,
    )
    from OCC.Core.BRepBuilderAPI import (
        BRepBuilderAPI_Transform,
        BRepBuilderAPI_MakePolygon,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_EDGE
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.TopLoc import TopLoc_Location
    from OCC.Core.StlAPI import StlAPI_Writer
    from OCC.Core.STEPControl import (
        STEPControl_Writer, STEPControl_Reader, STEPControl_AsIs,
    )
    from OCC.Core.IFSelect import IFSelect_RetDone
    from OCC.Core.TopoDS import TopoDS_Shape
    _HAS_OCP = True
except ImportError:  # pragma: no cover
    _HAS_OCP = False

from adapters.base import KernelAdapter, KernelCapability, KernelCapabilityError


# ── Capability set — PRO tier (mature B-rep kernel) ──────────────────────────

_SUPPORTED: frozenset[str] = frozenset({
    "primitives", "extrude", "revolve",
    "boolean_union", "boolean_subtract", "boolean_intersect", "boolean_union_many",
    "fillet", "chamfer",
    "stl_export", "step_export", "step_import",
    "inertia_tensor", "moment_of_inertia", "analytic_primitives",
    "healing", "surface_intersect", "nurbs_fitting",
})


def _mesh_shape(shape, deflection: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """Tessellate an OCC shape and return ``(vertices, triangles)`` arrays.

    Walks every TopAbs_FACE under the shape, pulls the cached Poly_Triangulation,
    and concatenates with per-face index offsets. Triangle indices use OCC's
    1-based convention internally — converted to 0-based here.
    """
    BRepMesh_IncrementalMesh(shape, deflection, False, 0.5, True)

    verts_all: List[List[float]] = []
    tris_all:  List[List[int]]   = []
    explorer  = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = explorer.Current()
        loc  = TopLoc_Location()
        tri  = BRep_Tool.Triangulation(face, loc)
        if tri is None:
            explorer.Next()
            continue
        trsf = loc.Transformation()
        offset = len(verts_all)
        n_nodes = tri.NbNodes()
        for i in range(1, n_nodes + 1):
            p = tri.Node(i)
            p.Transform(trsf)
            verts_all.append([p.X(), p.Y(), p.Z()])
        n_tris = tri.NbTriangles()
        # Face orientation flips triangle winding in OCC.
        from OCC.Core.TopAbs import TopAbs_REVERSED
        reversed_face = face.Orientation() == TopAbs_REVERSED
        for i in range(1, n_tris + 1):
            t = tri.Triangle(i)
            a, b, c = t.Get()
            if reversed_face:
                tris_all.append([offset + a - 1, offset + c - 1, offset + b - 1])
            else:
                tris_all.append([offset + a - 1, offset + b - 1, offset + c - 1])
        explorer.Next()

    if not verts_all:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    return (np.array(verts_all, dtype=np.float32),
            np.array(tris_all,  dtype=np.int32))


def _props(shape) -> Tuple[float, float, Tuple[float, float, float], List[List[float]]]:
    """Return (volume, surface_area, centroid, inertia_tensor_3x3)."""
    vp = GProp_GProps()
    brepgprop_VolumeProperties(shape, vp)
    volume = float(vp.Mass())  # for unit density, Mass == volume

    sp = GProp_GProps()
    brepgprop_SurfaceProperties(shape, sp)
    area = float(sp.Mass())

    com = vp.CentreOfMass()
    centroid = (com.X(), com.Y(), com.Z())

    mat = vp.MatrixOfInertia()
    inertia = [
        [mat.Value(1, 1), mat.Value(1, 2), mat.Value(1, 3)],
        [mat.Value(2, 1), mat.Value(2, 2), mat.Value(2, 3)],
        [mat.Value(3, 1), mat.Value(3, 2), mat.Value(3, 3)],
    ]
    return volume, area, centroid, inertia


def _bbox(shape) -> Dict[str, List[float]]:
    """Axis-aligned bbox via Bnd_Box."""
    from OCC.Core.Bnd import Bnd_Box
    from OCC.Core.BRepBndLib import brepbndlib_Add
    bb = Bnd_Box()
    brepbndlib_Add(shape, bb)
    xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
    return {"min": [xmin, ymin, zmin], "max": [xmax, ymax, zmax]}


class OCPAdapter(KernelAdapter):
    """ForgeCertify adapter backed by ``pythonocc-core`` (OCCT B-rep kernel)."""

    def __init__(self) -> None:
        if not _HAS_OCP:
            raise ImportError(
                "pythonocc-core is not installed. "
                "Install with: conda install -c conda-forge pythonocc-core"
            )
        self._bodies: Dict[str, "TopoDS_Shape"] = {}
        self._labels: Dict[str, str] = {}

    # ── Metadata ──────────────────────────────────────────────────────────────

    def kernel_name(self) -> str:
        return "ocp"

    def kernel_version(self) -> str:
        try:
            import OCC
            return OCC.__version__
        except Exception:
            return "unknown"

    def kernel_info(self) -> Dict[str, Any]:
        return {
            "name":       self.kernel_name(),
            "version":    self.kernel_version(),
            "backend":    "OpenCASCADE Technology via pythonocc-core",
            "native_cpp": True,
            "tier":       "pro",
        }

    def supports(self, capability: "str | KernelCapability") -> bool:
        cap = capability.value if hasattr(capability, "value") else str(capability)
        return cap in _SUPPORTED

    # ── Session lifecycle ─────────────────────────────────────────────────────

    def reset(self) -> None:
        self._bodies.clear()
        self._labels.clear()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _store(self, shape, label: str = "") -> str:
        bid = str(uuid.uuid4())
        self._bodies[bid] = shape
        self._labels[bid] = label or bid[:8]
        return bid

    def _get(self, body_id: str):
        if body_id not in self._bodies:
            raise KeyError(f"Body {body_id!r} not found in OCPAdapter session")
        return self._bodies[body_id]

    # ── Primitives ────────────────────────────────────────────────────────────

    def create_box(self, x: float, y: float, z: float,
                   center: bool = False, label: str = "") -> Dict[str, Any]:
        if center:
            corner = gp_Pnt(-x / 2.0, -y / 2.0, -z / 2.0)
            shape  = BRepPrimAPI_MakeBox(corner, x, y, z).Shape()
        else:
            shape  = BRepPrimAPI_MakeBox(x, y, z).Shape()
        bid = self._store(shape, label or f"box_{x}x{y}x{z}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_sphere(self, radius: float, label: str = "") -> Dict[str, Any]:
        shape = BRepPrimAPI_MakeSphere(radius).Shape()
        bid = self._store(shape, label or f"sphere_r{radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_cylinder(self, height: float, radius: float,
                        label: str = "") -> Dict[str, Any]:
        shape = BRepPrimAPI_MakeCylinder(radius, height).Shape()
        bid = self._store(shape, label or f"cyl_h{height}_r{radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_cone(self, height: float, radius: float,
                    label: str = "") -> Dict[str, Any]:
        # radius2 = 0 → apex at top
        shape = BRepPrimAPI_MakeCone(radius, 0.0, height).Shape()
        bid = self._store(shape, label or f"cone_h{height}_r{radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_torus(self, major_radius: float, minor_radius: float,
                     label: str = "") -> Dict[str, Any]:
        shape = BRepPrimAPI_MakeTorus(major_radius, minor_radius).Shape()
        bid = self._store(shape, label or f"torus_R{major_radius}_r{minor_radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    # ── Boolean operations ────────────────────────────────────────────────────

    def boolean_union(self, a_id: str, b_id: str) -> Dict[str, Any]:
        result = BRepAlgoAPI_Fuse(self._get(a_id), self._get(b_id)).Shape()
        bid = self._store(result, "union")
        return {"id": bid, "ok": True}

    def boolean_subtract(self, a_id: str, b_id: str) -> Dict[str, Any]:
        result = BRepAlgoAPI_Cut(self._get(a_id), self._get(b_id)).Shape()
        bid = self._store(result, "subtract")
        return {"id": bid, "ok": True}

    def boolean_intersect(self, a_id: str, b_id: str) -> Dict[str, Any]:
        result = BRepAlgoAPI_Common(self._get(a_id), self._get(b_id)).Shape()
        bid = self._store(result, "intersect")
        return {"id": bid, "ok": True}

    # ── Transforms ────────────────────────────────────────────────────────────

    def translate(self, body_id: str, x: float, y: float, z: float) -> Dict[str, Any]:
        trsf = gp_Trsf()
        trsf.SetTranslation(gp_Vec(x, y, z))
        moved = BRepBuilderAPI_Transform(self._get(body_id), trsf, True).Shape()
        self._bodies[body_id] = moved
        return {"id": body_id, "ok": True}

    def rotate(self, body_id: str,
               x_deg: float, y_deg: float, z_deg: float) -> Dict[str, Any]:
        import math
        shape = self._get(body_id)
        origin = gp_Pnt(0, 0, 0)
        # Apply X then Y then Z rotations in succession.
        for axis_dir, angle_deg in (
            (gp_Dir(1, 0, 0), x_deg),
            (gp_Dir(0, 1, 0), y_deg),
            (gp_Dir(0, 0, 1), z_deg),
        ):
            if abs(angle_deg) < 1e-12:
                continue
            trsf = gp_Trsf()
            trsf.SetRotation(gp_Ax1(origin, axis_dir), math.radians(angle_deg))
            shape = BRepBuilderAPI_Transform(shape, trsf, True).Shape()
        self._bodies[body_id] = shape
        return {"id": body_id, "ok": True}

    def scale_body(self, body_id: str,
                   sx: float, sy: float, sz: float) -> Dict[str, Any]:
        # OCC's Trsf.SetScale is uniform.  For non-uniform we use SetValues on
        # a general 3x4 affine matrix.
        trsf = gp_Trsf()
        if abs(sx - sy) < 1e-12 and abs(sy - sz) < 1e-12:
            trsf.SetScale(gp_Pnt(0, 0, 0), float(sx))
        else:
            trsf.SetValues(
                sx, 0.0, 0.0, 0.0,
                0.0, sy, 0.0, 0.0,
                0.0, 0.0, sz, 0.0,
            )
        scaled = BRepBuilderAPI_Transform(self._get(body_id), trsf, True).Shape()
        self._bodies[body_id] = scaled
        return {"id": body_id, "ok": True}

    def mirror(self, body_id: str, normal: List[float]) -> Dict[str, Any]:
        trsf = gp_Trsf()
        trsf.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0),
                              gp_Dir(normal[0], normal[1], normal[2])))
        m = BRepBuilderAPI_Transform(self._get(body_id), trsf, True).Shape()
        self._bodies[body_id] = m
        return {"id": body_id, "ok": True}

    # ── Query ─────────────────────────────────────────────────────────────────

    def get_body(self, body_id: str) -> Dict[str, Any]:
        shape = self._get(body_id)
        volume, area, centroid, inertia = _props(shape)
        verts, tris = _mesh_shape(shape)
        return {
            "id":             body_id,
            "label":          self._labels.get(body_id, ""),
            "volume":         volume,
            "surface_area":   area,
            "centroid":       list(centroid),
            "inertia_tensor": inertia,
            "bounding_box":   _bbox(shape),
            "vertex_count":   int(len(verts)),
            "triangle_count": int(len(tris)),
        }

    def get_mesh(self, body_id: str) -> Dict[str, Any]:
        verts, tris = _mesh_shape(self._get(body_id))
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

    # ── Edge operations ───────────────────────────────────────────────────────

    def fillet(self, body_id: str, radius: float,
               edge_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        shape = self._get(body_id)
        mk = BRepFilletAPI_MakeFillet(shape)
        edges = []
        exp = TopExp_Explorer(shape, TopAbs_EDGE)
        while exp.More():
            edges.append(exp.Current())
            exp.Next()
        targets = (edge_indices if edge_indices is not None
                   else list(range(len(edges))))
        for ei in targets:
            if 0 <= ei < len(edges):
                mk.Add(radius, edges[ei])
        result = mk.Shape()
        bid = self._store(result, "fillet")
        return {"id": bid, "ok": True}

    def chamfer(self, body_id: str, distance: float,
                edge_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        shape = self._get(body_id)
        mk = BRepFilletAPI_MakeChamfer(shape)
        # Chamfer needs an edge → face mapping; use the helper from BRepAlgo.
        from OCC.Core.TopExp import topexp_MapShapesAndAncestors
        from OCC.Core.TopTools import (
            TopTools_IndexedDataMapOfShapeListOfShape,
        )
        m = TopTools_IndexedDataMapOfShapeListOfShape()
        topexp_MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, m)

        edges = []
        exp = TopExp_Explorer(shape, TopAbs_EDGE)
        while exp.More():
            edges.append(exp.Current())
            exp.Next()
        targets = (edge_indices if edge_indices is not None
                   else list(range(len(edges))))
        for ei in targets:
            if 0 <= ei < len(edges):
                e = edges[ei]
                face_list = m.FindFromKey(e)
                if face_list.Size() > 0:
                    face = face_list.First()
                    mk.Add(distance, e, face)
        result = mk.Shape()
        bid = self._store(result, "chamfer")
        return {"id": bid, "ok": True}

    # ── Sweeps / Extrude / Revolve ───────────────────────────────────────────

    def extrude(self, profile_pts: List[Tuple[float, float]],
                height: float, label: str = "") -> Dict[str, Any]:
        poly = BRepBuilderAPI_MakePolygon()
        for (x, y) in profile_pts:
            poly.Add(gp_Pnt(x, y, 0.0))
        poly.Close()
        wire = poly.Wire()
        face = BRepBuilderAPI_MakeFace(wire, True).Face()
        prism = BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, height)).Shape()
        bid = self._store(prism, label or "extrude")
        return {"id": bid, "ok": True}

    def revolve(self, profile_pts: List[Tuple[float, float]],
                angle_deg: float = 360.0, label: str = "") -> Dict[str, Any]:
        import math
        poly = BRepBuilderAPI_MakePolygon()
        for (x, y) in profile_pts:
            poly.Add(gp_Pnt(x, 0.0, y))    # revolve about Z; profile in XZ
        poly.Close()
        wire = poly.Wire()
        face = BRepBuilderAPI_MakeFace(wire, True).Face()
        axis = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
        rev = BRepPrimAPI_MakeRevol(face, axis, math.radians(angle_deg)).Shape()
        bid = self._store(rev, label or "revolve")
        return {"id": bid, "ok": True}

    # ── I/O ───────────────────────────────────────────────────────────────────

    def export_stl(self, body_id: str, path: str,
                   binary: bool = True) -> str:
        BRepMesh_IncrementalMesh(self._get(body_id), 0.1, False, 0.5, True)
        wr = StlAPI_Writer()
        wr.SetASCIIMode(not binary)
        wr.Write(self._get(body_id), path)
        return path

    def export_step(self, body_id: str, path: str) -> str:
        wr = STEPControl_Writer()
        wr.Transfer(self._get(body_id), STEPControl_AsIs)
        status = wr.Write(path)
        if status != IFSelect_RetDone:
            raise RuntimeError(f"STEP export failed (status={status})")
        return path

    def import_step(self, path: str, label: str = "") -> Dict[str, Any]:
        rd = STEPControl_Reader()
        status = rd.ReadFile(path)
        if status != IFSelect_RetDone:
            raise RuntimeError(f"STEP import failed (status={status})")
        rd.TransferRoots()
        shape = rd.OneShape()
        bid = self._store(shape, label or "step_import")
        return {"id": bid, "ok": True}
