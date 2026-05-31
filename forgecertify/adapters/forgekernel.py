"""
ForgeCertify — ForgeKernel adapter.

Wraps ``KernelSession`` (forgecad.kernel.forge_kernel_boolean) in the
KernelAdapter interface so the ForgeCertify test suite can run against
ForgeKernel without any kernel-specific imports in the test files.

This is the reference implementation of KernelAdapter.  When writing an
adapter for a new kernel, use this file as a template: implement every
abstract method, then update ``supports()`` to reflect which optional
capabilities your kernel provides.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from adapters.base import (
    KernelAdapter,
    KernelCapability,
    KernelCapabilityError,
)


class ForgeKernelAdapter(KernelAdapter):
    """KernelAdapter backed by ForgeKernel's KernelSession.

    ForgeKernel supports the full capability set.  Methods that are not yet
    implemented in C++ (SSI, trimmed NURBS, C++ constraint solver) delegate
    to the Python implementations — those produce correct results, just at
    Python speed.  When they are promoted to C++, this adapter requires no
    changes; the underlying session methods transparently use the faster path.
    """

    def __init__(self):
        from forgecad.kernel.forge_kernel_boolean import get_session
        self._session = get_session()
        self._session.registry.clear()

    # ── Metadata ──────────────────────────────────────────────────────────────

    def kernel_name(self) -> str:
        return "forgekernel"

    def kernel_version(self) -> str:
        try:
            import forgecad
            return getattr(forgecad, "__version__", "unknown")
        except ImportError:
            return "unknown"

    def kernel_info(self) -> Dict[str, Any]:
        try:
            from forgecad.kernel.forge_kernel_core import _NATIVE_AVAILABLE
            native = _NATIVE_AVAILABLE
        except ImportError:
            native = False
        return {
            "name":        "ForgeKernel",
            "version":     self.kernel_version(),
            "backend":     "forge_native" if native else "forge_python",
            "native_cpp":  native,
            "tier":        "forge",
        }

    def supports(self, capability: "str | KernelCapability") -> bool:
        """Return True if the *active* ForgeKernel tier supports *capability*.

        Delegates to ``tier_supports(active_tier, capability)`` so the answer
        reflects the actual product tier in use (COMMUNITY / STUDIO / PRO).
        This drives ``requires_capability`` skip decisions in ForgeCertify
        conftest — tests for fillet, chamfer, topo_naming, etc. auto-skip
        when running against a COMMUNITY build.

        Falls back to True if kernel_adapter cannot be imported (ensures
        no test is incorrectly skipped in an isolated environment).
        """
        cap_str = capability.value if hasattr(capability, "value") else str(capability)
        try:
            from forgecad.kernel.kernel_adapter import KernelManager, tier_supports
            mgr = KernelManager.shared()
            return tier_supports(mgr.get_current_tier(), cap_str)
        except ImportError:
            return True  # fail open — no tier system, allow everything

    # ── Session lifecycle ─────────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear all bodies — cheaper than reinstantiating the session."""
        self._session.registry.clear()

    # ── Primitives ────────────────────────────────────────────────────────────

    def create_box(self, x: float, y: float, z: float,
                   center: bool = False, label: str = "") -> Dict[str, Any]:
        return self._session.create_box(x, y, z, center=center, label=label)

    def create_sphere(self, radius: float, label: str = "") -> Dict[str, Any]:
        return self._session.create_sphere(radius, label=label)

    def create_cylinder(self, height: float, radius: float,
                        label: str = "") -> Dict[str, Any]:
        return self._session.create_cylinder(height, radius, label=label)

    def create_cone(self, height: float, radius: float,
                    label: str = "") -> Dict[str, Any]:
        return self._session.create_cone(height, radius, label=label)

    def create_torus(self, major_radius: float, minor_radius: float,
                     label: str = "") -> Dict[str, Any]:
        return self._session.create_torus(major_radius, minor_radius, label=label)

    # ── Boolean operations ────────────────────────────────────────────────────

    def boolean_union(self, a_id: str, b_id: str) -> Dict[str, Any]:
        return self._session.boolean_union(a_id, b_id)

    def boolean_subtract(self, a_id: str, b_id: str) -> Dict[str, Any]:
        return self._session.boolean_subtract(a_id, b_id)

    def boolean_intersect(self, a_id: str, b_id: str) -> Dict[str, Any]:
        return self._session.boolean_intersect(a_id, b_id)

    def boolean_union_many(self, body_ids: List[str]) -> Dict[str, Any]:
        return self._session.boolean_union_many(body_ids)

    # ── Transforms ────────────────────────────────────────────────────────────

    def translate(self, body_id: str, x: float, y: float, z: float) -> Dict[str, Any]:
        return self._session.translate(body_id, x, y, z)

    def rotate(self, body_id: str,
               x_deg: float, y_deg: float, z_deg: float) -> Dict[str, Any]:
        return self._session.rotate(body_id, x_deg, y_deg, z_deg)

    def scale_body(self, body_id: str,
                   sx: float, sy: float, sz: float) -> Dict[str, Any]:
        return self._session.scale_body(body_id, sx, sy, sz)

    def mirror(self, body_id: str, normal: List[float]) -> Dict[str, Any]:
        return self._session.mirror(body_id, normal)

    # ── Query ─────────────────────────────────────────────────────────────────

    def get_body(self, body_id: str) -> Dict[str, Any]:
        return self._session.get_body(body_id)

    def get_mesh(self, body_id: str) -> Dict[str, Any]:
        return self._session.get_mesh(body_id)

    def get_mesh_json(self, body_id: str) -> Dict[str, Any]:
        return self._session.get_mesh_json(body_id)

    def list_bodies(self) -> List[str]:
        return self._session.list_bodies()

    def delete_body(self, body_id: str) -> bool:
        return self._session.delete_body(body_id)

    # ── Edge operations ───────────────────────────────────────────────────────

    def fillet(self, body_id: str, radius: float,
               edge_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        return self._session.fillet(body_id, radius, edge_indices=edge_indices)

    def chamfer(self, body_id: str, distance: float,
                edge_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        return self._session.chamfer(body_id, distance, edge_indices=edge_indices)

    # ── I/O ───────────────────────────────────────────────────────────────────

    def export_stl(self, body_id: str, path: str,
                   binary: bool = True) -> str:
        return self._session.export_stl(body_id, path, binary=binary)

    def export_step(self, body_id: str, path: str) -> str:
        return self._session.export_step(body_id, path)

    def import_step(self, path: str, label: str = "") -> Dict[str, Any]:
        return self._session.import_step(path, label=label)

    # ── Mesh ops ──────────────────────────────────────────────────────────────

    def smooth_out(self, body_id: str, iterations: int = 3,
                   strength: float = 0.5) -> Dict[str, Any]:
        return self._session.smooth_out(body_id, iterations=iterations,
                                        strength=strength)

    # ── Sweeps / lofts ────────────────────────────────────────────────────────

    def extrude(self, profile_pts: List[Tuple[float, float]],
                height: float, label: str = "") -> Dict[str, Any]:
        return self._session.extrude(profile_pts, height, label=label)

    def revolve(self, profile_pts: List[Tuple[float, float]],
                angle_deg: float = 360.0, label: str = "") -> Dict[str, Any]:
        return self._session.revolve(profile_pts, angle_deg=angle_deg, label=label)

    def sweep_along_path(self, profile_pts: List[Tuple[float, float]],
                         path_pts: List[Tuple[float, float, float]],
                         label: str = "") -> Dict[str, Any]:
        return self._session.sweep_along_path(profile_pts, path_pts, label=label)

    def loft_sections(self, sections: List[List[Tuple[float, float, float]]],
                      label: str = "") -> Dict[str, Any]:
        return self._session.loft_sections(sections, label=label)

    # ── Status ────────────────────────────────────────────────────────────────

    def status(self) -> Dict[str, Any]:
        return self._session.status()
