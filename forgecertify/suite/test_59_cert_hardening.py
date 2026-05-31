"""
test_59_cert_hardening.py — Sprint 18b outside-audit Gaps 4 + 5 coverage.

Verifies:
  - MANIFEST.json carries the signed `env` block (Gap 4).
  - Tampering with `env.python_version` breaks the Ed25519 signature.
  - cert_runner imports cleanly + emits a cert-result-<date>.json with the
    expected top-level keys (Gap 5).

Pattern follows test_57 / test_58: terse docstrings, no emojis, helpers at top.
"""

from __future__ import annotations

import copy
import importlib
import json
import sys
from pathlib import Path

import pytest


# ── paths ─────────────────────────────────────────────────────────────────────

_THIS_FILE     = Path(__file__).resolve()
_TESTS_DIR     = _THIS_FILE.parent
_REPO_ROOT     = _THIS_FILE.parents[2]    # cert-suite/tests → cert-suite → repo root
_MANIFESTS_DIR = _REPO_ROOT / "cert-suite" / "manifests"
_MANIFEST      = _MANIFESTS_DIR / "MANIFEST.json"
_MANIFEST_SIG  = _MANIFESTS_DIR / "MANIFEST.sig"
_PUB_KEY       = _REPO_ROOT / "forge_test.pub"
_RUNNER_DIR    = _REPO_ROOT / "cert-suite" / "runner"

# Make the cert-suite runner importable for the cert_runner tests below.
if str(_RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(_RUNNER_DIR))

HAS_CRYPTO = True
try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey  # noqa: F401
except ImportError:
    HAS_CRYPTO = False


def _canonical_json(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _ed25519_verify(pub_path: Path, sig_hex: str, payload: bytes) -> bool:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        raw = bytes.fromhex(pub_path.read_text(encoding="ascii").strip())
        pub = Ed25519PublicKey.from_public_bytes(raw)
        pub.verify(bytes.fromhex(sig_hex), payload)
        return True
    except Exception:
        return False


# ══════════════════════════════════════════════════════════════════════════════
# Gap 4 — MANIFEST env block
# ══════════════════════════════════════════════════════════════════════════════

def test_manifest_has_env_block():
    """MANIFEST.json must carry an `env` block with the Sprint-18b schema keys."""
    assert _MANIFEST.exists(), "MANIFEST.json missing — run forge_manifest.py"
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    env = manifest.get("env")
    assert isinstance(env, dict), "MANIFEST.json is missing the `env` block (Gap 4)."
    for key in ("python_version", "platform", "machine", "native_so_sha256", "dep_versions"):
        assert key in env, f"env.{key} missing — re-run forge_manifest.py to refresh schema"
    assert isinstance(env["dep_versions"], dict), "env.dep_versions must be a mapping"


@pytest.mark.skipif(not HAS_CRYPTO, reason="cryptography package not installed")
def test_env_signature_covers_env_block():
    """Tampering with env.python_version must invalidate the manifest signature."""
    assert _MANIFEST.exists() and _MANIFEST_SIG.exists() and _PUB_KEY.exists(), (
        "MANIFEST.json / MANIFEST.sig / forge_test.pub missing"
    )
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    sig_hex  = _MANIFEST_SIG.read_text(encoding="ascii").strip()

    # Sanity: untampered payload must verify (otherwise the signature is broken).
    assert _ed25519_verify(_PUB_KEY, sig_hex, _canonical_json(manifest)), (
        "Live MANIFEST.sig does not verify against MANIFEST.json — re-sign first."
    )

    tampered = copy.deepcopy(manifest)
    assert "env" in tampered, "test_manifest_has_env_block should have caught this"
    tampered["env"]["python_version"] = "0.0.0-tampered"
    assert not _ed25519_verify(_PUB_KEY, sig_hex, _canonical_json(tampered)), (
        "Signature verified after env.python_version was changed — env is not in the signed payload."
    )


# ══════════════════════════════════════════════════════════════════════════════
# Gap 5 — cert_runner
# ══════════════════════════════════════════════════════════════════════════════

def test_cert_runner_imports():
    """cert_runner.py must import without side effects."""
    mod = importlib.import_module("cert_runner")
    assert hasattr(mod, "main"), "cert_runner.main missing"
    assert hasattr(mod, "build_cert_result"), "cert_runner.build_cert_result missing"
    assert mod.CERT_VERSION, "cert_runner.CERT_VERSION must be set"


def test_cert_runner_generates_report(tmp_path):
    """cert_runner.main(--output tmp --no-run) must write cert-result-<date>.json.

    Uses --no-run so we don't recursively invoke pytest from inside pytest;
    the env capture + manifest binding still exercise the full schema.
    """
    import cert_runner
    rc = cert_runner.main(["--output", str(tmp_path), "--no-run"])
    assert rc == 0, "cert_runner.main returned non-zero with --no-run"

    artifacts = sorted(tmp_path.glob("cert-result-*.json"))
    assert artifacts, f"No cert-result-*.json written to {tmp_path}"
    payload = json.loads(artifacts[0].read_text(encoding="utf-8"))
    for key in (
        "cert_version", "date", "captured_at",
        "manifest_path", "manifest_sha256", "manifest_signature_sha256",
        "env", "results", "xfail_inventory",
    ):
        assert key in payload, f"cert-result missing top-level key: {key}"
    assert payload["cert_version"] == cert_runner.CERT_VERSION
    assert isinstance(payload["results"], dict)
    for rkey in ("passed", "failed", "skipped", "xfailed", "duration_seconds"):
        assert rkey in payload["results"], f"results.{rkey} missing"
    # env block must mirror the manifest schema.
    for ekey in ("python_version", "platform", "machine", "dep_versions"):
        assert ekey in payload["env"], f"env.{ekey} missing in cert-result"
