"""
ForgeCertify kernel adapters.

Any geometry kernel can be tested by ForgeCertify by implementing
KernelAdapter (base.py) and registering an entry in ADAPTER_REGISTRY.

Usage
-----
    # From conftest.py or CLI:
    from cert_suite.adapters import get_adapter
    adapter = get_adapter("forgekernel")   # or "occ", "manifold3d", …

    # In a test:
    def test_box_volume(session):
        bid = session.create_box(10, 10, 10)["id"]
        assert session.get_body(bid)["volume"] == pytest.approx(1000.0, rel=1e-4)

Adding a new kernel
-------------------
1. Create ``adapters/<kernel_name>.py`` with a class that inherits KernelAdapter.
2. Add an entry to ADAPTER_REGISTRY at the bottom of this file.
3. Run: ``pytest --kernel <kernel_name>``
"""
from __future__ import annotations

from adapters.base import KernelAdapter, KernelCapability

# ── Adapter registry ──────────────────────────────────────────────────────────
# Maps the --kernel CLI name to a callable that returns a KernelAdapter instance.
# Import lazily so missing optional deps don't break other adapters.

def _load_forgekernel():
    from adapters.forgekernel import ForgeKernelAdapter
    return ForgeKernelAdapter()


def _load_manifold3d():
    from adapters.manifold3d import Manifold3dAdapter
    return Manifold3dAdapter()


def _load_ocp():
    try:
        from adapters.ocp import OCPAdapter
        return OCPAdapter()
    except ImportError as e:
        raise ImportError(
            f"OCP adapter requires pythonocc-core: "
            f"conda install -c conda-forge pythonocc-core\n(original: {e})"
        ) from e


def _load_cadquery():
    try:
        from adapters.cadquery import CadQueryAdapter
        return CadQueryAdapter()
    except ImportError as e:
        raise ImportError(
            f"CadQuery adapter requires cadquery: "
            f"pip install cadquery\n(original: {e})"
        ) from e


def _load_cgal():
    try:
        from adapters.cgal import CGALAdapter
        return CGALAdapter()
    except ImportError as e:
        raise ImportError(
            f"CGAL adapter requires CGAL-python or scikit-geometry "
            f"(or trimesh + manifold3d as a fallback): "
            f"conda install -c conda-forge cgal scikit-geometry  OR  "
            f"pip install trimesh manifold3d\n(original: {e})"
        ) from e


def _load_freecad():
    try:
        from adapters.freecad import FreeCADAdapter
        return FreeCADAdapter()
    except ImportError as e:
        raise ImportError(
            f"FreeCAD adapter requires the FreeCAD Python bindings: "
            f"conda install -c conda-forge freecad\n(original: {e})"
        ) from e


def _load_blender():
    try:
        from adapters.blender import BlenderAdapter
        return BlenderAdapter()
    except ImportError as e:
        raise ImportError(
            f"Blender adapter requires bpy: "
            f"pip install bpy "
            f"(or run inside Blender's bundled Python)\n(original: {e})"
        ) from e


def _load_parasolid():
    try:
        from adapters.parasolid import ParasolidAdapter
        return ParasolidAdapter()
    except ImportError as e:
        raise ImportError(
            f"Parasolid adapter requires a commercial Siemens Parasolid "
            f"licence and the Bodyshop Python bindings. "
            f"See cert-suite/adapters/parasolid.py docstring.\n"
            f"(original: {e})"
        ) from e


ADAPTER_REGISTRY: dict[str, callable] = {
    "forgekernel": _load_forgekernel,
    "manifold3d":  _load_manifold3d,
    "ocp":         _load_ocp,
    "cadquery":    _load_cadquery,
    "cgal":        _load_cgal,
    "freecad":     _load_freecad,
    "blender":     _load_blender,
    "parasolid":   _load_parasolid,
}


def get_adapter(name: str) -> KernelAdapter:
    """Return a fresh KernelAdapter instance for *name*.

    Raises KeyError with a helpful message if the name is not registered.
    """
    if name not in ADAPTER_REGISTRY:
        available = ", ".join(sorted(ADAPTER_REGISTRY))
        raise KeyError(
            f"Unknown kernel {name!r}. "
            f"Available: {available}. "
            f"To add a new kernel, create adapters/<name>.py and register it in adapters/__init__.py."
        )
    return ADAPTER_REGISTRY[name]()


__all__ = ["KernelAdapter", "KernelCapability", "ADAPTER_REGISTRY", "get_adapter"]
