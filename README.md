# ForgeCertify

**The open standard for CAD geometry kernel certification.**

Run 2,223 geometry tests against any B-rep kernel and receive a cryptographically signed result you can publish, audit, and reproduce.

```bash
pip install forgecertify
forgecertify run --kernel forgekernel
```

→ **[forgecertify.org](https://forgecertify.org)**

---

## What it tests

| Suite | Tests | Coverage |
|---|---|---|
| Boolean operations | 412 | Union, intersection, subtraction across degenerate and near-tangent geometry |
| B-rep topology | 387 | Vertex/edge/face/shell integrity, winding order, orientation |
| NURBS surfaces | 298 | Degree, knot vectors, G0/G1/G2 continuity, trimmed NURBS |
| Healing & repair | 241 | Gap filling, duplicate face removal, self-intersection repair |
| Topological naming | 196 | Persistent face/edge identity across edits — all 19 known failure modes |
| Import/export fidelity | 318 | STEP AP203/214/242, IGES 5.3, DXF, native .SFC round-trips |
| Direct modelling | 174 | Push/pull, move edge, offset, taper, history-free ops |
| Tolerance model | 197 | Chord height, angular tolerance, floating-point edge cases |

**Total: 2,223 tests · 91 test files · 0 failures on ForgeKernel**

---

## Quick start

```bash
# Install
pip install forgecertify

# List available kernel adapters
forgecertify kernels

# Run the full suite against ForgeKernel (reference implementation)
forgecertify run --kernel forgekernel --output ./results

# Run against manifold3d (requires: pip install manifold3d)
forgecertify run --kernel manifold3d

# Run against OpenCASCADE (requires: conda install -c conda-forge pythonocc-core)
forgecertify run --kernel ocp

# Run only fast tests
forgecertify run --kernel forgekernel -m "not slow"

# Verify a result file signature
forgecertify verify results/forgecertify-result-forgekernel.json

# Generate a signing keypair for your own results
forgecertify keygen --out-prefix my_kernel
```

---

## Kernel adapters

ForgeCertify ships with adapters for 8 kernels:

| Kernel | Tier | Install |
|---|---|---|
| **ForgeKernel** | PRO (reference) | bundled |
| **manifold3d** | COMMUNITY | `pip install manifold3d` |
| **OCP / OCCT** | PRO | `conda install -c conda-forge pythonocc-core` |
| **CadQuery** | PRO | `pip install cadquery` |
| **CGAL** | COMMUNITY | `conda install -c conda-forge cgal` |
| **FreeCAD** | PRO | `conda install -c conda-forge freecad` |
| **Blender** | COMMUNITY | `pip install bpy` |
| **Parasolid** | PRO (stub) | Siemens licence required |

To certify your own kernel, implement `KernelAdapter` (see `forgecertify/adapters/base.py`) and pass `--kernel your_module`.

---

## How certification works

1. **Run** — `forgecertify run` invokes all 2,223 tests via your adapter
2. **Sign** — results are signed with your Ed25519 private key
3. **Submit** — upload the signed JSON at [forgecertify.org/certify](https://forgecertify.org/certify)
4. **Publish** — results are verified and added to the public ledger

Nothing is uploaded automatically. You own your results.

---

## License

MIT © 2026 [Skyfire Works](https://skyfireworks.io) · [forgecertify.org](https://forgecertify.org)
