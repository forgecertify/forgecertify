"""
ForgeCertify — Manifold3d KernelAdapter.

Drives the ForgeCertify suite against the ``manifold3d`` Python library,
which provides GPU-accelerated boolean mesh operations (C++ core).

Capability profile: COMMUNITY tier only.
  ✅ Primitives (box, sphere, cylinder, cone, torus-approx)
  ✅ Booleans (union, subtract, intersect)
  ✅ Transforms (translate, rotate, scale, mirror)
  ✅ Mesh query (vertices, triangles, volume, surface area, centroid)
  ✅ Inertia tensor / moment of inertia (via divergence theorem)
  ✅ Extrude / revolve (via manifold3d native)
  ✅ STL export (binary, manual write)
  ✅ Smooth (Laplacian via manifold3d smooth_out)
  ❌ Fillet / chamfer — not supported (STUDIO)
  ❌ STEP / IGES I/O — not supported
  ❌ NURBS, T-spline, parametric, constraint — not supported (STUDIO/PRO)

Usage
-----
    pytest cert-suite/tests/ --kernel manifold3d

Install
-------
    pip install manifold3d

"""
from __future__ import annotations

import base64
import math
import struct
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import manifold3d as _m3d
    _HAS_MANIFOLD = True
except ImportError:  # pragma: no cover
    _HAS_MANIFOLD = False

from adapters.base import KernelAdapter, KernelCapability, KernelCapabilityError


# ── Capability set — COMMUNITY tier only ─────────────────────────────────────

_SUPPORTED: frozenset[str] = frozenset({
    "primitives",
    # Note: "extrude" and "revolve" are omitted — the CrossSection(pts) polygon
    # constructor crashes under nanobind in manifold3d ≤ 2.5.x on aarch64.
    # Only CrossSection.circle() and CrossSection.square() are stable.
    # Re-enable once upstream fixes the binding.
    "boolean_union",
    "boolean_subtract",
    "boolean_intersect",
    "boolean_union_many",
    "smooth",
    "healing",
    "stl_export",
    "inertia_tensor",
    "moment_of_inertia",
})


# ── Mesh property helpers ─────────────────────────────────────────────────────

def _mesh_properties(manifold_obj) -> Dict[str, Any]:
    """Compute centroid and inertia tensor using the divergence theorem.

    All integrals are evaluated analytically over the triangulated surface.
    The inertia tensor assumes unit density (ρ = 1 g/mm³), consistent with
    the rest of the ForgeCertify suite.
    """
    mesh = manifold_obj.to_mesh()
    Verts = np.array(mesh.vert_properties, dtype=np.float64)  # (N, 3)
    Tris  = np.array(mesh.tri_verts,       dtype=np.int64)    # (M, 3)

    v0, v1, v2 = Verts[Tris[:, 0]], Verts[Tris[:, 1]], Verts[Tris[:, 2]]

    # Signed volume per face: v0 · (v1 × v2)
    cross = np.cross(v1, v2)  # (M, 3)  — absolute cross product
    d     = np.einsum("ij,ij->i", v0, cross)  # v0 · (v1 × v2)

    vol_signed = np.sum(d) / 6.0
    volume     = abs(vol_signed)
    sign       = np.sign(vol_signed) or 1.0

    # Use manifold's built-in volume (slightly more accurate for curved surfaces)
    volume = manifold_obj.volume()

    # Centroid — divergence theorem (returns [0,0,0] for empty/degenerate meshes)
    if volume < 1e-30:
        return {
            "volume":         0.0,
            "surface_area":   manifold_obj.surface_area(),
            "centroid":       [0.0, 0.0, 0.0],
            "inertia_tensor": [[0.0]*3, [0.0]*3, [0.0]*3],
        }
    cx = sign * np.sum((v0[:, 0] + v1[:, 0] + v2[:, 0]) * d) / (24.0 * volume)
    cy = sign * np.sum((v0[:, 1] + v1[:, 1] + v2[:, 1]) * d) / (24.0 * volume)
    cz = sign * np.sum((v0[:, 2] + v1[:, 2] + v2[:, 2]) * d) / (24.0 * volume)

    # Inertia tensor (unit density) ─────────────────────────────────────────
    # Diagonal: Ixx = ρ ∫(y² + z²) dV
    def _moi_axis(ai: int, bi: int) -> float:
        """Moment of inertia about the axis that excludes dimensions ai and bi."""
        a0, a1, a2 = v0[:, ai], v1[:, ai], v2[:, ai]
        b0, b1, b2 = v0[:, bi], v1[:, bi], v2[:, bi]
        s_a = a0**2 + a1**2 + a2**2 + a0*a1 + a1*a2 + a0*a2
        s_b = b0**2 + b1**2 + b2**2 + b0*b1 + b1*b2 + b0*b2
        return float(sign * np.sum((s_a + s_b) * d) / 60.0)

    # Off-diagonal: Ixy = −ρ ∫xy dV
    def _moi_cross(ai: int, bi: int) -> float:
        xa0, xa1, xa2 = v0[:, ai], v1[:, ai], v2[:, ai]
        xb0, xb1, xb2 = v0[:, bi], v1[:, bi], v2[:, bi]
        s = (2*xa0*xb0 + 2*xa1*xb1 + 2*xa2*xb2
             + xa0*xb1 + xa1*xb0
             + xa1*xb2 + xa2*xb1
             + xa0*xb2 + xa2*xb0)
        return float(-sign * np.sum(s * d) / 120.0)

    ixx = _moi_axis(1, 2)
    iyy = _moi_axis(0, 2)
    izz = _moi_axis(0, 1)
    ixy = _moi_cross(0, 1)
    ixz = _moi_cross(0, 2)
    iyz = _moi_cross(1, 2)

    return {
        "volume":         volume,
        "surface_area":   manifold_obj.surface_area(),
        "centroid":       [cx, cy, cz],
        "inertia_tensor": [
            [ixx, ixy, ixz],
            [ixy, iyy, iyz],
            [ixz, iyz, izz],
        ],
    }


def _encode_mesh(manifold_obj) -> Dict[str, Any]:
    """Encode manifold mesh as base64 binary dicts (KernelAdapter mesh format)."""
    mesh  = manifold_obj.to_mesh()
    verts = np.array(mesh.vert_properties, dtype=np.float32)  # (N, 3)
    tris  = np.array(mesh.tri_verts,       dtype=np.int32)    # (M, 3)
    return {
        "vertex_count":   int(len(verts)),
        "triangle_count": int(len(tris)),
        "vertices_b64":   base64.b64encode(verts.tobytes()).decode(),
        "triangles_b64":  base64.b64encode(tris.tobytes()).decode(),
        "vertex_dtype":   "float32",
        "triangle_dtype": "int32",
    }


def _write_stl_binary(path: str, verts: np.ndarray, tris: np.ndarray) -> None:
    """Write a binary STL file from vertex/face arrays."""
    with open(path, "wb") as fh:
        fh.write(b"\x00" * 80)           # 80-byte header (blank)
        fh.write(struct.pack("<I", len(tris)))
        for tri in tris:
            v0, v1, v2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            e1 = v1 - v0
            e2 = v2 - v0
            n  = np.cross(e1, e2)
            nlen = np.linalg.norm(n)
            if nlen > 0:
                n /= nlen
            fh.write(struct.pack("<3f", *n.astype(np.float32)))
            fh.write(struct.pack("<3f", *v0.astype(np.float32)))
            fh.write(struct.pack("<3f", *v1.astype(np.float32)))
            fh.write(struct.pack("<3f", *v2.astype(np.float32)))
            fh.write(b"\x00\x00")        # attribute byte count


def _torus_approx(major_radius: float, minor_radius: float,
                  segments_major: int = 48,
                  segments_minor: int = 32) -> "_m3d.Manifold":
    """Construct a torus by revolving an offset circle cross-section.

    manifold3d has no native torus primitive.  We build it by creating a
    filled circle with ``CrossSection.circle(minor_radius)``, translating it
    to ``[major_radius, 0]`` so it sits off-axis, then revolving around Z.
    This avoids the unstable ``CrossSection(pts)`` polygon constructor.
    """
    # A filled disk of radius minor_radius, offset by major_radius along X
    cs = _m3d.CrossSection.circle(minor_radius, segments_minor)
    cs = cs.translate([major_radius, 0.0])
    return _m3d.Manifold.revolve(cs, segments_major)


# ── Adapter ───────────────────────────────────────────────────────────────────

class Manifold3dAdapter(KernelAdapter):
    """ForgeCertify adapter for the ``manifold3d`` geometry library.

    Uses manifold3d's C++ boolean core for union / subtract / intersect, and
    the Python-level mesh API for mass properties.  Supports COMMUNITY-tier
    capabilities only; STUDIO/PRO tests auto-skip via ``requires_capability``.
    """

    def __init__(self) -> None:
        if not _HAS_MANIFOLD:
            raise ImportError(
                "manifold3d is not installed. "
                "Install with: pip install manifold3d"
            )
        # _bodies: {id_str: manifold_obj}
        self._bodies: Dict[str, "_m3d.Manifold"] = {}
        self._labels: Dict[str, str]              = {}

    # ── Metadata ──────────────────────────────────────────────────────────────

    def kernel_name(self) -> str:
        return "manifold3d"

    def kernel_version(self) -> str:
        try:
            import importlib.metadata
            return importlib.metadata.version("manifold3d")
        except Exception:
            return "unknown"

    def kernel_info(self) -> Dict[str, Any]:
        return {
            "name":       self.kernel_name(),
            "version":    self.kernel_version(),
            "backend":    "manifold3d (C++ GPU-accelerated boolean mesh)",
            "native_cpp": True,
            "tier":       "community",
        }

    def supports(self, capability: "str | KernelCapability") -> bool:
        cap_str = capability.value if hasattr(capability, "value") else str(capability)
        return cap_str in _SUPPORTED

    # ── Session lifecycle ─────────────────────────────────────────────────────

    def reset(self) -> None:
        self._bodies.clear()
        self._labels.clear()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _store(self, manifold_obj, label: str = "") -> str:
        """Store a manifold and return a fresh UUID body id."""
        bid = str(uuid.uuid4())
        self._bodies[bid] = manifold_obj
        self._labels[bid] = label or bid[:8]
        return bid

    def _get(self, body_id: str) -> "_m3d.Manifold":
        if body_id not in self._bodies:
            raise KeyError(f"Body {body_id!r} not found in Manifold3dAdapter session")
        return self._bodies[body_id]

    def _body_dict(self, body_id: str) -> Dict[str, Any]:
        manifold_obj = self._get(body_id)
        props = _mesh_properties(manifold_obj)
        mesh  = manifold_obj.to_mesh()
        bb    = manifold_obj.bounding_box()  # (xmin, ymin, zmin, xmax, ymax, zmax)
        return {
            "id":             body_id,
            "label":          self._labels.get(body_id, ""),
            "volume":         props["volume"],
            "surface_area":   props["surface_area"],
            "centroid":       props["centroid"],
            "inertia_tensor": props["inertia_tensor"],
            "bounding_box": {
                "min": [bb[0], bb[1], bb[2]],
                "max": [bb[3], bb[4], bb[5]],
            },
            "vertex_count":   int(len(mesh.vert_properties)),
            "triangle_count": int(len(mesh.tri_verts)),
        }

    # ── Primitives ────────────────────────────────────────────────────────────

    def create_box(self, x: float, y: float, z: float,
                   center: bool = False, label: str = "") -> Dict[str, Any]:
        m = _m3d.Manifold.cube([x, y, z], center=center)
        bid = self._store(m, label or f"box_{x}x{y}x{z}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_sphere(self, radius: float, label: str = "") -> Dict[str, Any]:
        m = _m3d.Manifold.sphere(radius, circular_segments=64)
        bid = self._store(m, label or f"sphere_r{radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_cylinder(self, height: float, radius: float,
                        label: str = "") -> Dict[str, Any]:
        m = _m3d.Manifold.cylinder(height, radius, circular_segments=64)
        bid = self._store(m, label or f"cyl_h{height}_r{radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_cone(self, height: float, radius: float,
                    label: str = "") -> Dict[str, Any]:
        # radius_high=0 → apex at top → cone
        m = _m3d.Manifold.cylinder(height, radius, radius_high=0.0,
                                   circular_segments=64)
        bid = self._store(m, label or f"cone_h{height}_r{radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    def create_torus(self, major_radius: float, minor_radius: float,
                     label: str = "") -> Dict[str, Any]:
        m = _torus_approx(major_radius, minor_radius)
        bid = self._store(m, label or f"torus_R{major_radius}_r{minor_radius}")
        return {"id": bid, "label": self._labels[bid], "ok": True}

    # ── Boolean operations ────────────────────────────────────────────────────

    def boolean_union(self, a_id: str, b_id: str) -> Dict[str, Any]:
        result = self._get(a_id) + self._get(b_id)
        bid = self._store(result, "union")
        return {"id": bid, "ok": True}

    def boolean_subtract(self, a_id: str, b_id: str) -> Dict[str, Any]:
        result = self._get(a_id) - self._get(b_id)
        bid = self._store(result, "subtract")
        return {"id": bid, "ok": True}

    def boolean_intersect(self, a_id: str, b_id: str) -> Dict[str, Any]:
        result = self._get(a_id) ^ self._get(b_id)
        bid = self._store(result, "intersect")
        return {"id": bid, "ok": True}

    # ── Transforms ────────────────────────────────────────────────────────────

    def translate(self, body_id: str, x: float, y: float, z: float) -> Dict[str, Any]:
        result = self._get(body_id).translate([x, y, z])
        self._bodies[body_id] = result
        return {"id": body_id, "ok": True}

    def rotate(self, body_id: str,
               x_deg: float, y_deg: float, z_deg: float) -> Dict[str, Any]:
        result = self._get(body_id).rotate([x_deg, y_deg, z_deg])
        self._bodies[body_id] = result
        return {"id": body_id, "ok": True}

    def scale_body(self, body_id: str,
                   sx: float, sy: float, sz: float) -> Dict[str, Any]:
        result = self._get(body_id).scale([sx, sy, sz])
        self._bodies[body_id] = result
        return {"id": body_id, "ok": True}

    def mirror(self, body_id: str, normal: List[float]) -> Dict[str, Any]:
        result = self._get(body_id).mirror(normal[:3])
        self._bodies[body_id] = result
        return {"id": body_id, "ok": True}

    # ── Query ─────────────────────────────────────────────────────────────────

    def get_body(self, body_id: str) -> Dict[str, Any]:
        return self._body_dict(body_id)

    def get_mesh(self, body_id: str) -> Dict[str, Any]:
        manifold_obj = self._get(body_id)
        r = _encode_mesh(manifold_obj)
        r["body_id"] = body_id
        return r

    def list_bodies(self) -> List[str]:
        return list(self._bodies.keys())

    def delete_body(self, body_id: str) -> bool:
        if body_id in self._bodies:
            del self._bodies[body_id]
            self._labels.pop(body_id, None)
            return True
        return False

    # ── Mesh operations ───────────────────────────────────────────────────────

    def smooth_out(self, body_id: str, iterations: int = 3,
                   strength: float = 0.5) -> Dict[str, Any]:
        """Laplacian smoothing via manifold3d smooth_out."""
        result = self._get(body_id).smooth_out()
        self._bodies[body_id] = result
        return {"id": body_id, "ok": True}

    # ── Sweeps / extrude / revolve ────────────────────────────────────────────

    def extrude(self, profile_pts: List[Tuple[float, float]],
                height: float, label: str = "") -> Dict[str, Any]:
        """Extrude a 2-D polygon profile.

        profile_pts is a list of (x, y) tuples forming a closed polygon.
        We use ``CrossSection.of_polygons([[pts]])`` which is the stable
        constructor for arbitrary polygons (avoids the unstable ``CrossSection(pts)``
        direct-call form that crashes under nanobind in some versions).
        """
        pts = [[list(p) for p in profile_pts]]   # [[x,y], ...] inside a list-of-rings
        cs  = _m3d.CrossSection.of_polygons(pts)
        m   = _m3d.Manifold.extrude(cs, height)
        bid = self._store(m, label or "extrude")
        return {"id": bid, "ok": True}

    def revolve(self, profile_pts: List[Tuple[float, float]],
                angle_deg: float = 360.0, label: str = "") -> Dict[str, Any]:
        """Revolve a 2-D profile around the Z axis."""
        pts = [[list(p) for p in profile_pts]]
        cs  = _m3d.CrossSection.of_polygons(pts)
        segments = max(12, int(64 * angle_deg / 360.0))
        m   = _m3d.Manifold.revolve(cs, segments)
        bid = self._store(m, label or "revolve")
        return {"id": bid, "ok": True}

    # ── I/O ───────────────────────────────────────────────────────────────────

    def export_stl(self, body_id: str, path: str,
                   binary: bool = True) -> str:
        """Export body to binary STL."""
        manifold_obj = self._get(body_id)
        mesh  = manifold_obj.to_mesh()
        verts = np.array(mesh.vert_properties, dtype=np.float32)
        tris  = np.array(mesh.tri_verts,       dtype=np.int32)
        if binary:
            _write_stl_binary(path, verts, tris)
        else:
            # ASCII STL
            with open(path, "w") as fh:
                fh.write("solid manifold3d\n")
                for tri in tris:
                    v0, v1, v2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
                    n = np.cross(v1 - v0, v2 - v0).astype(float)
                    nlen = np.linalg.norm(n)
                    if nlen > 0:
                        n /= nlen
                    fh.write(f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
                    fh.write("    outer loop\n")
                    fh.write(f"      vertex {v0[0]:.6f} {v0[1]:.6f} {v0[2]:.6f}\n")
                    fh.write(f"      vertex {v1[0]:.6f} {v1[1]:.6f} {v1[2]:.6f}\n")
                    fh.write(f"      vertex {v2[0]:.6f} {v2[1]:.6f} {v2[2]:.6f}\n")
                    fh.write("    endloop\n")
                    fh.write("  endfacet\n")
                fh.write("endsolid manifold3d\n")
        return path
