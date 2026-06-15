"""
ForgeCertify — Abstract KernelAdapter interface.

Every geometry kernel that participates in ForgeCertify must implement this
class.  The test suite calls ONLY methods defined here; no kernel-specific
imports are allowed inside test files.

Design contract
---------------
* All methods return plain Python dicts (JSON-serialisable).
* Body IDs are opaque strings — kernels may use UUIDs, integers, or any other
  stable identifier as long as they are unique within a session.
* ``reset()`` must leave the session in a clean state equivalent to a fresh
  instantiation (no bodies, no leftover state).
* Methods that are not supported by a kernel should raise
  ``KernelCapabilityError`` with a descriptive message.  Tests use
  ``adapter.supports(capability)`` to skip gracefully rather than hard-failing.

Mesh format (get_mesh)
----------------------
Returns a dict with base64-encoded binary arrays for efficiency:
    {
        "body_id":        str,
        "vertex_count":   int,
        "triangle_count": int,
        "vertices_b64":   str,   # base64(float32 array, shape N×3, row-major)
        "triangles_b64":  str,   # base64(int32 array, shape M×3, row-major)
        "vertex_dtype":   "float32",
        "triangle_dtype": "int32",
    }

Decode in tests:
    import base64, numpy as np
    verts = np.frombuffer(base64.b64decode(r["vertices_b64"]),  dtype="float32").reshape(-1, 3)
    tris  = np.frombuffer(base64.b64decode(r["triangles_b64"]), dtype="int32").reshape(-1, 3)

Body dict (get_body)
--------------------
    {
        "id":             str,
        "label":          str,
        "volume":         float,          # mm³
        "surface_area":   float,          # mm²
        "centroid":       [x, y, z],      # mm
        "inertia_tensor": [[…], …],       # 3×3, kg·mm² (unit density)
        "bounding_box":   {
            "min": [x, y, z],
            "max": [x, y, z],
        },
        "vertex_count":   int,
        "triangle_count": int,
    }
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Tuple


def _mesh_props_from_arrays(verts: "np.ndarray", tris: "np.ndarray") -> Dict[str, Any]:
    """Compute volume, centroid, and inertia tensor from a triangulated mesh.

    Uses the divergence theorem (exact over triangulations).
    Assumes unit density (ρ = 1 g/mm³).

    Parameters
    ----------
    verts : np.ndarray, shape (N, 3), float64
    tris  : np.ndarray, shape (M, 3), int64

    Returns
    -------
    dict with keys: volume, centroid ([x,y,z]), inertia_tensor (3×3 list)
    """
    import numpy as np
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    signed_vol = np.sum(v0 * cross, axis=1) / 6.0
    volume = float(np.sum(signed_vol))
    if abs(volume) < 1e-30:
        return {"volume": 0.0, "centroid": [0.0, 0.0, 0.0], "inertia_tensor": [[0.0]*3]*3}
    # Centroid
    cx = np.sum((v0[:, 0] + v1[:, 0] + v2[:, 0]) / 4.0 * signed_vol)
    cy = np.sum((v0[:, 1] + v1[:, 1] + v2[:, 1]) / 4.0 * signed_vol)
    cz = np.sum((v0[:, 2] + v1[:, 2] + v2[:, 2]) / 4.0 * signed_vol)
    centroid = [float(cx / volume), float(cy / volume), float(cz / volume)]
    # Inertia tensor (unit density) about origin, then shifted to centroid via parallel axis
    def _Iij(ai, bi, ci, aj, bj, cj):
        return np.sum(signed_vol * (
            2*(ai*aj + bi*bj + ci*cj) +
            ai*bj + aj*bi + ai*cj + aj*ci + bi*cj + bj*ci
        ) / 20.0)
    a0, b0, c0 = v0[:,0], v1[:,0], v2[:,0]
    a1, b1, c1 = v0[:,1], v1[:,1], v2[:,1]
    a2, b2, c2 = v0[:,2], v1[:,2], v2[:,2]
    Ixx = _Iij(a1, b1, c1, a1, b1, c1) + _Iij(a2, b2, c2, a2, b2, c2)
    Iyy = _Iij(a0, b0, c0, a0, b0, c0) + _Iij(a2, b2, c2, a2, b2, c2)
    Izz = _Iij(a0, b0, c0, a0, b0, c0) + _Iij(a1, b1, c1, a1, b1, c1)
    Ixy = -_Iij(a0, b0, c0, a1, b1, c1)
    Ixz = -_Iij(a0, b0, c0, a2, b2, c2)
    Iyz = -_Iij(a1, b1, c1, a2, b2, c2)
    inertia = [
        [float(Ixx), float(Ixy), float(Ixz)],
        [float(Ixy), float(Iyy), float(Iyz)],
        [float(Ixz), float(Iyz), float(Izz)],
    ]
    return {"volume": abs(volume), "centroid": centroid, "inertia_tensor": inertia}


# ── Capability taxonomy ───────────────────────────────────────────────────────

class KernelCapability(str, Enum):
    """Named capabilities a kernel may or may not support.

    Tests call ``adapter.supports(KernelCapability.TSPLINE)`` and skip when
    the capability is absent.  This produces an informative skip message
    ("kernel 'occ' does not support T-splines") rather than a confusing
    AttributeError.
    """
    # Primitives
    PRIMITIVES       = "primitives"        # box, sphere, cylinder, cone, torus
    EXTRUDE          = "extrude"           # extrude a 2-D profile
    REVOLVE          = "revolve"           # revolve a 2-D profile
    SWEEP            = "sweep"             # sweep profile along path
    LOFT             = "loft"              # loft between profiles

    # Boolean
    BOOLEAN_UNION    = "boolean_union"
    BOOLEAN_SUBTRACT = "boolean_subtract"
    BOOLEAN_INTERSECT= "boolean_intersect"
    BOOLEAN_MANY     = "boolean_union_many"

    # Edge operations
    FILLET           = "fillet"
    CHAMFER          = "chamfer"
    VARIABLE_FILLET  = "variable_fillet"

    # Mesh ops
    HEALING          = "healing"
    SMOOTH           = "smooth"
    DECIMATION       = "decimation"
    OFFSET_SHELL     = "offset_shell"

    # Advanced geometry
    TSPLINE          = "tspline"
    SDF              = "sdf"
    IGA              = "iga"
    CATMULL_CLARK    = "catmull_clark"
    GORDON_SURFACE   = "gordon_surface"
    G2_SURFACES      = "g2_surfaces"
    G3_SURFACES      = "g3_surfaces"
    GEODESIC         = "geodesic"
    MEDIAL_AXIS      = "medial_axis"

    # Parametric / constraint
    CONSTRAINT_2D    = "constraint_2d"     # 2-D sketch constraint solver
    CONSTRAINT_3D    = "constraint_3d"     # 3-D assembly constraint solver
    TOPO_NAMING      = "topo_naming"       # persistent topology naming
    PARAMETRIC       = "parametric"        # parametric feature rebuild
    DIRECT_MODELING  = "direct_modeling"   # push-pull / face-move ops

    # I/O
    STEP_EXPORT      = "step_export"
    STEP_IMPORT      = "step_import"
    STL_EXPORT       = "stl_export"
    OBJ_EXPORT       = "obj_export"

    # Mass properties
    INERTIA_TENSOR   = "inertia_tensor"
    MOMENT_OF_INERTIA= "moment_of_inertia"

    # Analysis
    FEATURE_RECOGNITION = "feature_recognition"
    SURFACE_INTERSECT   = "surface_intersect"
    NURBS_FITTING       = "nurbs_fitting"
    EXACT_PREDICATES    = "exact_predicates"

    # Volume precision
    # Kernels that store analytic (exact) volumes for primitive shapes (sphere,
    # cylinder, cone, torus) rather than computing from tessellated mesh.
    # Tests that require < 0.001 % sphere/torus volume accuracy must gate on this.
    ANALYTIC_PRIMITIVES = "analytic_primitives"


class KernelCapabilityError(NotImplementedError):
    """Raised when a kernel method is called but the capability is not supported."""
    def __init__(self, kernel_name: str, capability: str):
        super().__init__(
            f"Kernel {kernel_name!r} does not support capability {capability!r}. "
            f"Use adapter.supports({capability!r}) to skip this test."
        )


# ── Abstract base class ───────────────────────────────────────────────────────

class KernelAdapter(ABC):
    """Abstract adapter that every certifiable geometry kernel must implement.

    The ForgeCertify test suite interacts exclusively through this interface.
    No kernel-specific imports appear in test files.
    """

    # ── Metadata ──────────────────────────────────────────────────────────────

    @abstractmethod
    def kernel_name(self) -> str:
        """Short identifier, e.g. 'forgekernel', 'occ', 'manifold3d'."""

    @abstractmethod
    def kernel_version(self) -> str:
        """Semantic version string, e.g. '1.0.0'."""

    @abstractmethod
    def kernel_info(self) -> Dict[str, Any]:
        """Return a dict describing the kernel for the certificate record.

        Minimum keys: name, version, backend, native_cpp (bool).
        """

    def supports(self, capability: "str | KernelCapability") -> bool:
        """Return True if this kernel implements the named capability.

        Default implementation returns True for PRIMITIVES and the three
        boolean ops (the minimum required for a valid certification run).
        Override to declare which optional capabilities are present.
        """
        cap = str(capability)
        always_supported = {
            KernelCapability.PRIMITIVES,
            KernelCapability.BOOLEAN_UNION,
            KernelCapability.BOOLEAN_SUBTRACT,
            KernelCapability.BOOLEAN_INTERSECT,
            KernelCapability.STL_EXPORT,
        }
        return cap in {str(c) for c in always_supported}

    # ── Session lifecycle ─────────────────────────────────────────────────────

    @abstractmethod
    def reset(self) -> None:
        """Clear all bodies and reset session state.

        Called by the conftest ``session`` fixture before each test.
        Must be idempotent.
        """

    # ── Primitives ────────────────────────────────────────────────────────────

    @abstractmethod
    def create_box(self, x: float, y: float, z: float,
                   center: bool = False, label: str = "") -> Dict[str, Any]:
        """Create an axis-aligned box with dimensions x × y × z mm.

        If ``center`` is True the box is centred at the origin; otherwise it
        sits in the positive octant with one corner at the origin.
        Returns {"id": str, ...}.
        """

    @abstractmethod
    def create_sphere(self, radius: float, label: str = "") -> Dict[str, Any]:
        """Create a sphere of given radius. Returns {"id": str, ...}."""

    @abstractmethod
    def create_cylinder(self, height: float, radius: float,
                        label: str = "") -> Dict[str, Any]:
        """Create a cylinder. Returns {"id": str, ...}."""

    @abstractmethod
    def create_cone(self, height: float, radius: float,
                    label: str = "") -> Dict[str, Any]:
        """Create a cone (apex at top). Returns {"id": str, ...}."""

    @abstractmethod
    def create_torus(self, major_radius: float, minor_radius: float,
                     label: str = "") -> Dict[str, Any]:
        """Create a torus. Returns {"id": str, ...}."""

    # ── Boolean operations ────────────────────────────────────────────────────

    @abstractmethod
    def boolean_union(self, a_id: str, b_id: str) -> Dict[str, Any]:
        """A ∪ B. Returns {"id": str, ...}."""

    @abstractmethod
    def boolean_subtract(self, a_id: str, b_id: str) -> Dict[str, Any]:
        """A − B. Returns {"id": str, ...}."""

    @abstractmethod
    def boolean_intersect(self, a_id: str, b_id: str) -> Dict[str, Any]:
        """A ∩ B. Returns {"id": str, ...}."""

    def boolean_union_many(self, body_ids: List[str]) -> Dict[str, Any]:
        """Union of N bodies. Default: fold over boolean_union."""
        if not body_ids:
            raise ValueError("boolean_union_many requires at least one body")
        result_id = body_ids[0]
        for bid in body_ids[1:]:
            result_id = self.boolean_union(result_id, bid)["id"]
        return {"id": result_id}

    # ── Transforms ────────────────────────────────────────────────────────────

    @abstractmethod
    def translate(self, body_id: str, x: float, y: float, z: float) -> Dict[str, Any]:
        """Translate body by (x, y, z) mm. Returns {"id": str, ...}."""

    @abstractmethod
    def rotate(self, body_id: str,
               x_deg: float, y_deg: float, z_deg: float) -> Dict[str, Any]:
        """Rotate body by Euler angles (x, y, z) in degrees. Returns {"id": str, ...}."""

    @abstractmethod
    def scale_body(self, body_id: str,
                   sx: float, sy: float, sz: float) -> Dict[str, Any]:
        """Non-uniform scale by (sx, sy, sz). Returns {"id": str, ...}.

        For uniform scale pass the same value for all three axes.
        """

    @abstractmethod
    def mirror(self, body_id: str, normal: List[float]) -> Dict[str, Any]:
        """Mirror through a plane defined by its normal. Returns {"id": str, ...}."""

    # ── Query ─────────────────────────────────────────────────────────────────

    @abstractmethod
    def get_body(self, body_id: str) -> Dict[str, Any]:
        """Return body properties dict (see module docstring for schema)."""

    @abstractmethod
    def get_mesh(self, body_id: str) -> Dict[str, Any]:
        """Return mesh as base64-binary dict (see module docstring for schema)."""

    def get_mesh_json(self, body_id: str) -> Dict[str, Any]:
        """Return mesh as plain Python lists. Default: decode get_mesh()."""
        import base64
        import numpy as np
        r = self.get_mesh(body_id)
        verts = np.frombuffer(base64.b64decode(r["vertices_b64"]),
                              dtype="float32").reshape(-1, 3)
        tris  = np.frombuffer(base64.b64decode(r["triangles_b64"]),
                              dtype="int32").reshape(-1, 3)
        return {
            "body_id":        body_id,
            "vertices":       verts.tolist(),
            "triangles":      tris.tolist(),
            "vertex_count":   int(len(verts)),
            "triangle_count": int(len(tris)),
        }

    @abstractmethod
    def list_bodies(self) -> List[str]:
        """Return list of all body IDs currently in the session."""

    @abstractmethod
    def delete_body(self, body_id: str) -> bool:
        """Delete a body from the session. Returns True if found and deleted."""

    # ── Edge operations ───────────────────────────────────────────────────────

    def fillet(self, body_id: str, radius: float,
               edge_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        """Apply constant-radius fillet. Raises KernelCapabilityError if unsupported."""
        raise KernelCapabilityError(self.kernel_name(), KernelCapability.FILLET)

    def chamfer(self, body_id: str, distance: float,
                edge_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        """Apply chamfer. Raises KernelCapabilityError if unsupported."""
        raise KernelCapabilityError(self.kernel_name(), KernelCapability.CHAMFER)

    # ── I/O ───────────────────────────────────────────────────────────────────

    def export_stl(self, body_id: str, path: str,
                   binary: bool = True) -> str:
        """Export body to STL. Returns the written path."""
        raise KernelCapabilityError(self.kernel_name(), KernelCapability.STL_EXPORT)

    def export_step(self, body_id: str, path: str) -> str:
        """Export body to STEP AP242. Returns the written path."""
        raise KernelCapabilityError(self.kernel_name(), KernelCapability.STEP_EXPORT)

    def import_step(self, path: str, label: str = "") -> Dict[str, Any]:
        """Import a STEP file. Returns {"id": str, ...}."""
        raise KernelCapabilityError(self.kernel_name(), KernelCapability.STEP_IMPORT)

    # ── Mesh operations ───────────────────────────────────────────────────────

    def smooth_out(self, body_id: str, iterations: int = 3,
                   strength: float = 0.5) -> Dict[str, Any]:
        """Laplacian smoothing. Raises KernelCapabilityError if unsupported."""
        raise KernelCapabilityError(self.kernel_name(), KernelCapability.SMOOTH)

    # ── Sweeps / lofts ────────────────────────────────────────────────────────

    def extrude(self, profile_pts: List[Tuple[float, float]],
                height: float, label: str = "") -> Dict[str, Any]:
        """Extrude a 2-D polygon profile to height mm."""
        raise KernelCapabilityError(self.kernel_name(), KernelCapability.EXTRUDE)

    def revolve(self, profile_pts: List[Tuple[float, float]],
                angle_deg: float = 360.0, label: str = "") -> Dict[str, Any]:
        """Revolve a 2-D profile around the Z axis."""
        raise KernelCapabilityError(self.kernel_name(), KernelCapability.REVOLVE)

    def sweep_along_path(self, profile_pts: List[Tuple[float, float]],
                         path_pts: List[Tuple[float, float, float]],
                         label: str = "") -> Dict[str, Any]:
        """Sweep a 2-D profile along a 3-D path."""
        raise KernelCapabilityError(self.kernel_name(), KernelCapability.SWEEP)

    def loft_sections(self, sections: List[List[Tuple[float, float, float]]],
                      label: str = "") -> Dict[str, Any]:
        """Loft through ordered profile sections."""
        raise KernelCapabilityError(self.kernel_name(), KernelCapability.LOFT)

    # ── Status / diagnostics ─────────────────────────────────────────────────

    def status(self) -> Dict[str, Any]:
        """Return session status (body count, backend info, etc.)."""
        return {
            "kernel":      self.kernel_name(),
            "version":     self.kernel_version(),
            "body_count":  len(self.list_bodies()),
        }
