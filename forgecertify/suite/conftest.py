"""
ForgeCertify Kernel Test Suite — pytest configuration.

Shared fixtures, tolerance constants, markers, and a timing plugin used
by all kernel test categories (boolean, NURBS, topology, physical properties,
round-trip I/O, parametric, adversarial, performance, concurrency, Thingi10K,
CAx-IF interoperability, topology invariants, cross-system comparison,
surface quality, and signing-chain integrity).

Kernel-agnostic design
-----------------------
Tests interact with the geometry kernel exclusively through ``KernelAdapter``
(forgecertify/adapters/base.py).  No kernel-specific imports belong in test files.

Select which kernel to test with the ``--kernel`` CLI option:

    pytest --kernel forgekernel   # default
    pytest --kernel manifold3d
    pytest --kernel ocp
    pytest --kernel cadquery
    pytest --kernel cgal
    pytest --kernel freecad
    pytest --kernel blender
    pytest --kernel parasolid

To add a new kernel, implement KernelAdapter and register it in
``forgecertify/adapters/__init__.py``.

Design principle — accuracy over speed
---------------------------------------
This suite prioritises mathematical correctness over execution time.  Tests
marked ``@pytest.mark.slow`` are NOT optional — they ALWAYS run in the
certified suite.  The ``slow`` marker exists purely to identify tests with
significant compute or I/O so reviewers can understand the timing profile;
it does not skip or exclude any test.

Tolerance constants
-------------------
All tolerances are defined here — in one place, under manifest coverage —
so that any loosening is immediately detectable by the signing chain.
"""
from __future__ import annotations

import shutil
import sys
import os
import tempfile
import time

import pytest

# ── Make forgecertify importable regardless of working directory ──────────────
_CERT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
if _CERT_ROOT not in sys.path:
    sys.path.insert(0, _CERT_ROOT)


# ── Tolerance constants (under manifest coverage — DO NOT loosen) ─────────────
#
# All values represent the maximum acceptable deviation between the kernel
# under test and the closed-form analytic reference.  They are intentionally
# tight: the suite is a correctness certification, not a smoke test.
#
# Volume / surface area
ABS_TOL_VOLUME   = 1e-6   # mm³  — exact for analytic primitives; mesh path uses 1e-3
ABS_TOL_AREA     = 1e-4   # mm²  — exact for analytic primitives; mesh path uses 1e-2
# Centroid
ABS_TOL_CENTROID = 1e-6   # mm   — analytic path; mesh path uses 1e-4
# Relative tolerances for large bodies (used when absolute would be too strict)
REL_TOL_VOLUME   = 1e-5   # 0.001% — tighter than previous 0.01%
REL_TOL_AREA     = 1e-4   # 0.01%  — tighter than previous 0.1%
# Boolean results (mesh-based, inherently less exact than analytic path)
REL_TOL_BOOLEAN  = 1e-3   # 0.1%  — acceptable for mesh-based boolean results
# NURBS / parametric
ABS_TOL_NURBS    = 1e-8   # mm   — knot insertion and point evaluation
ABS_TOL_PARAM    = 1e-6   # dimensionless — parameter / knot-space comparisons
# CAx-IF / STEP round-trip
REL_TOL_CAXIF    = 1e-3   # 0.1%  — volume after STEP export + re-import


# ── Per-test timing plugin ────────────────────────────────────────────────────

class _TimingPlugin:
    """Records wall-clock duration for every test in user_properties."""

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        start = time.perf_counter()
        yield
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        item.user_properties.append(("duration_ms", elapsed_ms))


# ── CLI option ────────────────────────────────────────────────────────────────

def pytest_addoption(parser):
    """Add --kernel option so the suite can target any registered kernel."""
    parser.addoption(
        "--kernel",
        action="store",
        default="forgekernel",
        help=(
            "Geometry kernel to certify. "
            "Available: forgekernel (default), manifold3d, ocp, cadquery, cgal, freecad, blender, parasolid. "
            "Register new kernels in forgecertify/adapters/__init__.py."
        ),
    )


# ── Pytest configuration ──────────────────────────────────────────────────────

def pytest_configure(config):
    """Register markers and install the timing plugin."""
    config.pluginmanager.register(_TimingPlugin(), "_timing_plugin")

    config.addinivalue_line(
        "markers",
        "slow: computationally intensive test — ALWAYS runs in the certified suite "
        "(the marker exists for timing audits, not for exclusion)",
    )
    config.addinivalue_line(
        "markers",
        "adversarial: degenerate / stress / invalid-input test",
    )
    config.addinivalue_line(
        "markers",
        "analytical: result verifiable against a closed-form mathematical reference",
    )
    config.addinivalue_line(
        "markers",
        "forgekernel_only: test covers a ForgeKernel-specific internal — "
        "auto-skipped when --kernel is not forgekernel",
    )
    config.addinivalue_line(
        "markers",
        "requires_capability(cap): test requires the named kernel capability — "
        "auto-skipped when the active kernel/tier does not support it",
    )


def pytest_collection_modifyitems(config, items):
    """Auto-skip forgekernel_only tests when running a different kernel."""
    kernel = config.getoption("--kernel", default="forgekernel")
    if kernel != "forgekernel":
        skip = pytest.mark.skip(
            reason=f"forgekernel_only — not applicable to kernel '{kernel}'"
        )
        for item in items:
            if item.get_closest_marker("forgekernel_only"):
                item.add_marker(skip)


# ── Adapter fixture (session-scoped for performance) ─────────────────────────

@pytest.fixture(scope="session")
def kernel_adapter(request):
    """Return the KernelAdapter for the kernel selected via --kernel.

    Session-scoped: one adapter instance is shared across the entire test run.
    The ``session`` fixture calls ``adapter.reset()`` before each test to clear
    state, which is cheaper than reinstantiating the adapter.
    """
    from adapters import get_adapter
    kernel_name = request.config.getoption("--kernel", default="forgekernel")
    adapter = get_adapter(kernel_name)
    return adapter


# ── Core fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def session(kernel_adapter, request):
    """
    Provide a clean kernel session for each test.

    Calls ``kernel_adapter.reset()`` before returning, so no leftover bodies
    from a previous test can pollute state.

    The fixture is named ``session`` (not ``adapter``) to preserve the
    existing test call sites: ``session.create_box(10, 10, 10)``, etc.
    The KernelAdapter exposes the identical dict-returning API.

    Tests decorated with ``@pytest.mark.requires_capability("cap")`` are
    automatically skipped when the active kernel/tier does not support the
    named capability.
    """
    for marker in request.node.iter_markers("requires_capability"):
        cap = marker.args[0] if marker.args else None
        if cap and not kernel_adapter.supports(cap):
            pytest.skip(
                f"kernel '{kernel_adapter.kernel_name()}' does not support "
                f"capability '{cap}' — upgrade to a higher product tier or "
                f"use a kernel that implements this capability."
            )
    kernel_adapter.reset()
    return kernel_adapter


@pytest.fixture
def tmp_dir():
    """
    Provide a temporary directory that is cleaned up after the test.

    Uses ``tempfile.mkdtemp()`` so the directory is readable by external
    processes (e.g. STEP exporters).
    """
    path = tempfile.mkdtemp(prefix="forgecertify_test_")
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def unit_box(session):
    """Create a 10 × 10 × 10 box. Returns the body id (str)."""
    return session.create_box(10.0, 10.0, 10.0)["id"]


@pytest.fixture
def unit_sphere(session):
    """Create a sphere with radius 10. Returns the body id (str)."""
    return session.create_sphere(10.0)["id"]


@pytest.fixture
def unit_cylinder(session):
    """Create a cylinder with height=20, radius=5. Returns the body id (str)."""
    return session.create_cylinder(20.0, 5.0)["id"]
