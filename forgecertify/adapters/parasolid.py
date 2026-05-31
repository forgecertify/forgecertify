"""
ForgeCertify — Parasolid KernelAdapter (specification stub).

Parasolid is Siemens Digital Industries' commercial B-rep kernel.  It
underlies SolidWorks, NX, Solid Edge, Teamcenter, and many other CAD tools.

# STUB — Parasolid licence required. See module docstring.

To activate this adapter:
    1. Obtain a Parasolid developer licence from Siemens:
       https://www.plm.automation.siemens.com/global/en/products/plm-components/parasolid.html
    2. Install the Parasolid Bodyshop Python bindings (provided with the licence).
    3. Set environment variable ``PARASOLID_SCHEMA_DIR`` to the schema dir.
    4. Set ``PARASOLID_LICENSE_FILE`` to your floating-licence server address.

This file serves as the KernelAdapter specification for Parasolid. All
capability declarations are accurate for Parasolid 35.x. Once the above setup
is complete, replace the ``NotImplementedError`` bodies with real Parasolid PK
(Parasolid Kernel C API) or Bodyshop Python calls.

Parasolid API references
~~~~~~~~~~~~~~~~~~~~~~~~
    * PK Interface Programming Reference (PKI_RG) — shipped with licence
    * Bodyshop Python API Reference — shipped with licence
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from adapters.base import KernelAdapter, KernelCapability, KernelCapabilityError


# Parasolid is the gold-standard kernel — supports the full capability matrix.
_SUPPORTED: frozenset[str] = frozenset({
    "primitives", "extrude", "revolve", "sweep", "loft",
    "boolean_union", "boolean_subtract", "boolean_intersect", "boolean_union_many",
    "fillet", "chamfer", "variable_fillet",
    "smooth", "decimation", "offset_shell", "healing",
    "tspline", "sdf", "iga", "catmull_clark", "gordon_surface",
    "g2_surfaces", "g3_surfaces", "geodesic", "medial_axis",
    "constraint_2d", "constraint_3d", "topo_naming", "parametric", "direct_modeling",
    "step_export", "step_import", "stl_export", "obj_export",
    "inertia_tensor", "moment_of_inertia", "analytic_primitives",
    "feature_recognition", "surface_intersect", "nurbs_fitting", "exact_predicates",
})


# Detect whether the Parasolid bindings are importable at all.
try:
    import parasolid as _ps    # noqa: F401  — placeholder import name
    _HAS_PARASOLID = True
except ImportError:  # pragma: no cover
    _HAS_PARASOLID = False


def _missing() -> NotImplementedError:
    return NotImplementedError(
        "Parasolid adapter: licence required. "
        "See cert-suite/adapters/parasolid.py module docstring "
        "for installation and licence-server setup."
    )


class ParasolidAdapter(KernelAdapter):
    """Specification stub — declares the full Parasolid capability surface but
    raises NotImplementedError until the Parasolid licence has been installed
    and the method bodies have been replaced with real PK / Bodyshop calls.
    """

    def __init__(self) -> None:
        if not _HAS_PARASOLID:
            raise ImportError(
                "Parasolid Python bindings are not installed. "
                "Parasolid is a commercial kernel — obtain a developer "
                "licence from Siemens and install the Bodyshop Python "
                "bindings. See cert-suite/adapters/parasolid.py docstring."
            )
        # Once the bindings are available, initialise the PK session here.
        # e.g.:
        #     _ps.PK_SESSION_open()
        #     _ps.PK_PARTITION_create_empty(self._partition)
        self._bodies: Dict[str, Any] = {}
        self._labels: Dict[str, str] = {}

    # ── Metadata ──────────────────────────────────────────────────────────────

    def kernel_name(self) -> str:
        return "parasolid"

    def kernel_version(self) -> str:
        # Parasolid equivalent:
        #     major, minor, build = _ps.PK_SESSION_ask_kernel_version()
        return "35.x (stub)"

    def kernel_info(self) -> Dict[str, Any]:
        return {
            "name":       self.kernel_name(),
            "version":    self.kernel_version(),
            "backend":    "Siemens Parasolid (commercial B-rep kernel)",
            "native_cpp": True,
            "tier":       "pro",
        }

    def supports(self, capability: "str | KernelCapability") -> bool:
        cap = capability.value if hasattr(capability, "value") else str(capability)
        return cap in _SUPPORTED

    # ── Session ──────────────────────────────────────────────────────────────

    def reset(self) -> None:
        # Parasolid equivalent:
        #     _ps.PK_PARTITION_delete(self._partition)
        #     _ps.PK_PARTITION_create_empty(self._partition)
        self._bodies.clear()
        self._labels.clear()

    # ── Primitives ───────────────────────────────────────────────────────────

    def create_box(self, x: float, y: float, z: float,
                   center: bool = False, label: str = "") -> Dict[str, Any]:
        """Create a box body.

        Parasolid equivalent (PK C API):
            PK_BODY_t box;
            PK_box_sf_t box_sf = {.x=x, .y=y, .z=z};
            PK_BODY_create_solid_box(&box_sf, &box);

        Bodyshop Python equivalent:
            body = ps.create_block(x, y, z)
        """
        raise _missing()

    def create_sphere(self, radius: float, label: str = "") -> Dict[str, Any]:
        """Parasolid equivalent: ``PK_BODY_create_solid_sphere(radius, &body)``."""
        raise _missing()

    def create_cylinder(self, height: float, radius: float,
                        label: str = "") -> Dict[str, Any]:
        """Parasolid equivalent: ``PK_BODY_create_solid_cyl(radius, height, &body)``."""
        raise _missing()

    def create_cone(self, height: float, radius: float,
                    label: str = "") -> Dict[str, Any]:
        """Parasolid equivalent: ``PK_BODY_create_solid_cone(...)``."""
        raise _missing()

    def create_torus(self, major_radius: float, minor_radius: float,
                     label: str = "") -> Dict[str, Any]:
        """Parasolid equivalent: ``PK_BODY_create_solid_torus(R, r, &body)``."""
        raise _missing()

    # ── Booleans ─────────────────────────────────────────────────────────────

    def boolean_union(self, a_id: str, b_id: str) -> Dict[str, Any]:
        """Parasolid: ``PK_BODY_boolean_2(a, 1, &b, options, &results)``
        with ``options.function = PK_boolean_unite_c``."""
        raise _missing()

    def boolean_subtract(self, a_id: str, b_id: str) -> Dict[str, Any]:
        """Parasolid: PK_boolean_subtract_c."""
        raise _missing()

    def boolean_intersect(self, a_id: str, b_id: str) -> Dict[str, Any]:
        """Parasolid: PK_boolean_intersect_c."""
        raise _missing()

    # ── Transforms ───────────────────────────────────────────────────────────

    def translate(self, body_id: str, x: float, y: float, z: float) -> Dict[str, Any]:
        """Parasolid: ``PK_BODY_transform(body, PK_TRANSF_translation(x,y,z))``."""
        raise _missing()

    def rotate(self, body_id: str,
               x_deg: float, y_deg: float, z_deg: float) -> Dict[str, Any]:
        """Parasolid: ``PK_BODY_transform(body, rotation_transform)``."""
        raise _missing()

    def scale_body(self, body_id: str,
                   sx: float, sy: float, sz: float) -> Dict[str, Any]:
        """Parasolid: ``PK_BODY_transform(body, PK_TRANSF_scale(sx,sy,sz))``."""
        raise _missing()

    def mirror(self, body_id: str, normal: List[float]) -> Dict[str, Any]:
        """Parasolid: ``PK_BODY_transform(body, PK_TRANSF_mirror(plane))``."""
        raise _missing()

    # ── Query ────────────────────────────────────────────────────────────────

    def get_body(self, body_id: str) -> Dict[str, Any]:
        """Parasolid: ``PK_TOPOL_eval_mass_props_3(body, ...)`` for volume,
        centroid, inertia.  ``PK_BODY_ask_box`` for bbox."""
        raise _missing()

    def get_mesh(self, body_id: str) -> Dict[str, Any]:
        """Parasolid: ``PK_TOPOL_facet_b(body, options)`` to produce a mesh."""
        raise _missing()

    def list_bodies(self) -> List[str]:
        return list(self._bodies.keys())

    def delete_body(self, body_id: str) -> bool:
        """Parasolid: ``PK_ENTITY_delete(body)``."""
        if body_id in self._bodies:
            del self._bodies[body_id]
            self._labels.pop(body_id, None)
            return True
        return False

    # ── Edge ops ─────────────────────────────────────────────────────────────

    def fillet(self, body_id: str, radius: float,
               edge_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        """Parasolid: ``PK_EDGE_set_blend_constant(edges, radius)`` →
        ``PK_BODY_fix_blends``."""
        raise _missing()

    def chamfer(self, body_id: str, distance: float,
                edge_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        """Parasolid: ``PK_EDGE_set_blend_chamfer(edges, dist)`` →
        ``PK_BODY_fix_blends``."""
        raise _missing()

    # ── Sweeps / Extrude / Revolve / Loft ────────────────────────────────────

    def extrude(self, profile_pts: List[Tuple[float, float]],
                height: float, label: str = "") -> Dict[str, Any]:
        """Parasolid: build a wire from profile_pts → PK_FACE_create_planar →
        ``PK_FACE_sweep`` along z*height."""
        raise _missing()

    def revolve(self, profile_pts: List[Tuple[float, float]],
                angle_deg: float = 360.0, label: str = "") -> Dict[str, Any]:
        """Parasolid: ``PK_FACE_spin`` about Z axis."""
        raise _missing()

    def sweep_along_path(self, profile_pts: List[Tuple[float, float]],
                         path_pts: List[Tuple[float, float, float]],
                         label: str = "") -> Dict[str, Any]:
        """Parasolid: ``PK_FACE_sweep_b`` along an arbitrary curve."""
        raise _missing()

    def loft_sections(self, sections: List[List[Tuple[float, float, float]]],
                      label: str = "") -> Dict[str, Any]:
        """Parasolid: ``PK_SURF_create_lofted_surf`` → trim → make solid."""
        raise _missing()

    # ── I/O ──────────────────────────────────────────────────────────────────

    def export_stl(self, body_id: str, path: str,
                   binary: bool = True) -> str:
        """Parasolid: facet via ``PK_TOPOL_facet_b`` then write STL manually."""
        raise _missing()

    def export_step(self, body_id: str, path: str) -> str:
        """Parasolid uses the separate Parasolid XT format natively. For STEP
        use the Siemens 'Transfer Translator' kit (``PSXT`` → STEP)."""
        raise _missing()

    def import_step(self, path: str, label: str = "") -> Dict[str, Any]:
        raise _missing()
