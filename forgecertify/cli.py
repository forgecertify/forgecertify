#!/usr/bin/env python3
"""
forgecertify — CLI entry point.

Commands:
    run      Run the certification suite against a kernel adapter
    verify   Verify the Ed25519 signature on a result file
    sign     Sign a result file with your private key
    results  Pretty-print a result file summary
    keygen   Generate an Ed25519 signing keypair
    kernels  List available kernel adapters
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from forgecertify import __version__


# ── helpers ───────────────────────────────────────────────────────────────────

def _suite_dir() -> Path:
    """Return the bundled test suite directory."""
    return Path(__file__).parent / "suite"


def _adapters_dir() -> Path:
    return Path(__file__).parent / "adapters"


def _available_kernels() -> list[str]:
    adapters = _adapters_dir()
    if not adapters.exists():
        return []
    return sorted(
        p.stem for p in adapters.glob("*.py")
        if not p.name.startswith("_") and p.stem not in ("base",)
    )


# ── subcommands ───────────────────────────────────────────────────────────────

def cmd_run(args: argparse.Namespace) -> int:
    """Run the cert suite against the chosen kernel adapter."""
    import subprocess
    import os

    suite = _suite_dir()
    if not suite.exists():
        print(f"error: test suite not found at {suite}", file=sys.stderr)
        print("       try reinstalling: pip install --force-reinstall forgecertify", file=sys.stderr)
        return 1

    pytest_args = [
        sys.executable, "-m", "pytest",
        str(suite),
        "--kernel", args.kernel,
        "--timeout", str(args.timeout),
        "-q" if not args.verbose else "-v",
    ]

    if args.marks:
        pytest_args += ["-m", args.marks]
    if args.output:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        pytest_args += [
            "--json-report",
            f"--json-report-file={args.output}/forgecertify-result-{args.kernel}.json",
        ]
    if args.fail_fast:
        pytest_args += ["-x"]

    # Inject conftest path so --kernel option is recognised
    env = os.environ.copy()
    env["FORGECERTIFY_ADAPTERS"] = str(_adapters_dir())

    print(f"ForgeCertify {__version__} — running suite against kernel: {args.kernel}")
    print(f"Suite:   {suite}  ({len(list(suite.glob('test_*.py')))} test files)")
    print(f"Adapter: {_adapters_dir() / (args.kernel + '.py')}")
    print()

    result = subprocess.run(pytest_args, env=env)
    return result.returncode


def cmd_verify(args: argparse.Namespace) -> int:
    """Verify the Ed25519 signature on a result JSON file."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from cryptography.hazmat.primitives.serialization import load_pem_public_key
        from cryptography.exceptions import InvalidSignature
        import base64
    except ImportError:
        print("error: pip install cryptography  (required for signature verification)", file=sys.stderr)
        return 1

    result_path = Path(args.result)
    if not result_path.exists():
        print(f"error: file not found: {result_path}", file=sys.stderr)
        return 1

    data = json.loads(result_path.read_text())

    # Load public key
    if args.pubkey:
        pub_bytes = Path(args.pubkey).read_bytes()
        pubkey = load_pem_public_key(pub_bytes)
    else:
        # Use bundled SKYFIRE public key (ForgeKernel reference runs)
        bundled = Path(__file__).parent / "keys" / "forgecertify_pub.pem"
        if not bundled.exists():
            print("error: no bundled public key found and no --pubkey provided. Pass --pubkey <path-to-public-key.pem> to verify.", file=sys.stderr)
            return 1
        pubkey = load_pem_public_key(bundled.read_bytes())

    sig_b64 = data.get("signature")
    if not sig_b64:
        print("error: result file has no 'signature' field", file=sys.stderr)
        return 1

    # Re-serialise the payload without the signature field for verification
    payload = {k: v for k, v in data.items() if k != "signature"}
    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()

    try:
        pubkey.verify(base64.b64decode(sig_b64), payload_bytes)
        print(f"✓  Signature valid — {result_path.name}")
        _print_summary(data)
        return 0
    except InvalidSignature:
        print(f"✗  Signature INVALID — {result_path.name}", file=sys.stderr)
        return 1


def cmd_sign(args: argparse.Namespace) -> int:
    """Sign a result JSON file with an Ed25519 private key."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import load_pem_private_key
        import base64
    except ImportError:
        print("error: pip install cryptography  (required for signing)", file=sys.stderr)
        return 1

    result_path = Path(args.result)
    key_path    = Path(args.key)

    if not result_path.exists():
        print(f"error: file not found: {result_path}", file=sys.stderr)
        return 1
    if not key_path.exists():
        print(f"error: key not found: {key_path}", file=sys.stderr)
        return 1

    key_bytes = key_path.read_bytes()
    password  = args.password.encode() if args.password else None
    privkey   = load_pem_private_key(key_bytes, password=password)

    data = json.loads(result_path.read_text())
    # Strip any existing signature before signing
    data.pop("signature", None)

    payload_bytes = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    sig = privkey.sign(payload_bytes)
    data["signature"] = base64.b64encode(sig).decode()

    out_path = Path(args.output) if args.output else result_path
    out_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(f"✓  Signed result written to: {out_path}")
    return 0


def cmd_results(args: argparse.Namespace) -> int:
    """Pretty-print a result JSON summary."""
    result_path = Path(args.result)
    if not result_path.exists():
        print(f"error: file not found: {result_path}", file=sys.stderr)
        return 1
    data = json.loads(result_path.read_text())
    _print_summary(data)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Generate a self-contained HTML report from a result JSON file."""
    from forgecertify.reporter import report_from_file

    result_path = Path(args.result)
    if not result_path.exists():
        print(f"error: file not found: {result_path}", file=sys.stderr)
        return 1

    output_path = Path(args.output) if args.output else None
    out = report_from_file(result_path, output_path)

    print(f"✓  HTML report written to: {out}")
    print(f"   Open in your browser:   file://{out.resolve()}")
    return 0


def cmd_keygen(args: argparse.Namespace) -> int:
    """Generate an Ed25519 keypair for signing your results."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import (
            Encoding, PrivateFormat, PublicFormat, NoEncryption, BestAvailableEncryption
        )
    except ImportError:
        print("error: pip install cryptography", file=sys.stderr)
        return 1

    privkey = Ed25519PrivateKey.generate()
    pubkey  = privkey.public_key()

    enc = BestAvailableEncryption(args.password.encode()) if args.password else NoEncryption()

    priv_path = Path(args.out_prefix + ".key")
    pub_path  = Path(args.out_prefix + ".pub")

    priv_path.write_bytes(privkey.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, enc))
    pub_path.write_bytes(pubkey.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))

    priv_path.chmod(0o600)
    print(f"✓  Private key: {priv_path}  (keep this secret)")
    print(f"✓  Public key:  {pub_path}   (share this when submitting)")
    return 0


def cmd_kernels(_args: argparse.Namespace) -> int:
    """List available kernel adapters."""
    kernels = _available_kernels()
    if not kernels:
        print("No kernel adapters found.")
        print("Install optional libraries to enable adapters:")
        print("  pip install forgecertify[manifold3d]   # Manifold3d (COMMUNITY)")
        print("  pip install forgecertify[ocp]          # OpenCASCADE (PRO)")
        print("  pip install forgecertify[cadquery]     # CadQuery (PRO)")
        return 0
    print(f"Available kernel adapters ({len(kernels)}):\n")
    descriptions = {
        "forgekernel":  "ForgeKernel — SKYFIRE's native B-rep kernel (reference implementation, PRO tier)",
        "manifold3d":   "Manifold3d  — open-source mesh boolean library (COMMUNITY tier)",
        "ocp":          "OCP/OCCT    — OpenCASCADE via pythonocc-core (PRO tier)",
        "cadquery":     "CadQuery    — fluent OCCT wrapper (PRO tier)",
        "cgal":         "CGAL        — polygon mesh processing (COMMUNITY tier)",
        "freecad":      "FreeCAD     — FreeCAD Part workbench (PRO tier)",
        "blender":      "Blender     — Blender BMesh boolean engine (COMMUNITY tier)",
        "parasolid":    "Parasolid   — Siemens Parasolid (stub — licence required)",
    }
    for k in kernels:
        desc = descriptions.get(k, k)
        print(f"  {desc}")
    print()
    print("Usage:  forgecertify run --kernel <name>")
    return 0


# ── summary printer ───────────────────────────────────────────────────────────

def _print_summary(data: dict) -> None:
    r = data.get("results", {})
    env = data.get("env", {})
    print()
    print(f"  Kernel:   {env.get('kernel', 'unknown')}")
    print(f"  Platform: {env.get('platform', 'unknown')}  Python {env.get('python_version', '?')}")
    print(f"  Date:     {data.get('date', 'unknown')}")
    print()
    print(f"  Passed:   {r.get('passed', '?')}")
    print(f"  Failed:   {r.get('failed', '?')}")
    print(f"  Skipped:  {r.get('skipped', '?')}")
    print(f"  Duration: {r.get('duration_seconds', '?'):.1f}s")
    sig = data.get("signature")
    print(f"  Signed:   {'yes (' + sig[:16] + '…)' if sig else 'no'}")
    print()


# ── entry point ───────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="forgecertify",
        description="ForgeCertify — CAD geometry kernel certification suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  forgecertify kernels
  forgecertify run --kernel forgekernel
  forgecertify run --kernel manifold3d -m "not slow"
  forgecertify run --kernel ocp --output ./results --verbose
  forgecertify verify results/forgecertify-result-ocp.json
  forgecertify report results/forgecertify-result-ocp.json
  forgecertify sign   results/forgecertify-result-ocp.json --key my.key
  forgecertify keygen --out-prefix my_kernel

Learn more: https://forgecertify.org
        """,
    )
    parser.add_argument("--version", action="version", version=f"forgecertify {__version__}")

    sub = parser.add_subparsers(dest="command", metavar="command")
    sub.required = True

    # run
    p_run = sub.add_parser("run", help="run the certification suite")
    p_run.add_argument("--kernel",  required=True, metavar="NAME",
                       help="kernel adapter to test (see: forgecertify kernels)")
    p_run.add_argument("--output",  metavar="DIR",
                       help="directory to write JSON result file into")
    p_run.add_argument("-m", "--marks", metavar="EXPR",
                       help="pytest marker expression (e.g. 'not slow')")
    p_run.add_argument("--timeout", type=int, default=120, metavar="SECS",
                       help="per-test timeout in seconds (default: 120)")
    p_run.add_argument("-v", "--verbose", action="store_true")
    p_run.add_argument("-x", "--fail-fast", action="store_true",
                       help="stop after first failure")
    p_run.set_defaults(func=cmd_run)

    # verify
    p_ver = sub.add_parser("verify", help="verify a result file signature")
    p_ver.add_argument("result", metavar="RESULT.json")
    p_ver.add_argument("--pubkey", metavar="FILE",
                       help="PEM public key (defaults to SKYFIRE bundled key)")
    p_ver.set_defaults(func=cmd_verify)

    # sign
    p_sign = sub.add_parser("sign", help="sign a result file")
    p_sign.add_argument("result",   metavar="RESULT.json")
    p_sign.add_argument("--key",    required=True, metavar="FILE",
                        help="PEM Ed25519 private key")
    p_sign.add_argument("--password", metavar="PASS",
                        help="private key password if encrypted")
    p_sign.add_argument("--output", metavar="FILE",
                        help="output path (default: overwrite input)")
    p_sign.set_defaults(func=cmd_sign)

    # results
    p_res = sub.add_parser("results", help="print a result file summary")
    p_res.add_argument("result", metavar="RESULT.json")
    p_res.set_defaults(func=cmd_results)

    # report
    p_rep = sub.add_parser("report", help="generate an HTML report from a result file")
    p_rep.add_argument("result", metavar="RESULT.json",
                       help="signed result JSON file to render")
    p_rep.add_argument("--output", "-o", metavar="FILE",
                       help="output path (default: RESULT.html alongside the input file)")
    p_rep.set_defaults(func=cmd_report)

    # keygen
    p_key = sub.add_parser("keygen", help="generate an Ed25519 signing keypair")
    p_key.add_argument("--out-prefix", default="forgecertify",
                       help="output file prefix (default: forgecertify → forgecertify.key / .pub)")
    p_key.add_argument("--password", metavar="PASS",
                       help="encrypt the private key with this password")
    p_key.set_defaults(func=cmd_keygen)

    # kernels
    p_kern = sub.add_parser("kernels", help="list available kernel adapters")
    p_kern.set_defaults(func=cmd_kernels)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
