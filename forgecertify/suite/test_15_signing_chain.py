"""
Category 15 — Signing-Chain Integrity Tests

Verifies that the Ed25519 signing infrastructure is cryptographically sound
and that no part of the certification chain can be silently bypassed or
corrupted.

These tests run against the LIVE MANIFEST on disk — meaning they prove that
the currently-checked-in MANIFEST.json and MANIFEST.sig are valid, that every
covered file matches its hash, and that the signing/verification round-trip
works correctly.

Security contracts tested:
  ── The manifest exists and is parseable JSON
  ── MANIFEST.sig is a valid Ed25519 signature over canonical manifest bytes
  ── conftest.py is covered by the manifest (tolerance constants are trusted)
  ── forge_test_runner.py is covered by the manifest (runner is auditable)
  ── forge_verify.py is covered by the manifest (verifier is auditable)
  ── Every file hash in MANIFEST.json matches the file currently on disk
  ── A single-byte file modification is detected
  ── A forged (random) signature is rejected
  ── Canonical JSON serialisation is deterministic across calls
  ── results.json signing and verification round-trip is correct
  ── --skip-manifest-check + --sign is blocked
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import shutil
from pathlib import Path

import pytest

# ── Paths ─────────────────────────────────────────────────────────────────────

_THIS_FILE    = Path(__file__).resolve()
_TESTS_DIR    = _THIS_FILE.parent
_REPO_ROOT    = _THIS_FILE.parents[2]   # cert-suite/tests → cert-suite → repo root
_TOOLS_DIR    = _REPO_ROOT / "tools"
_MANIFESTS_DIR = _REPO_ROOT / "cert-suite" / "manifests"
_MANIFEST     = _MANIFESTS_DIR / "MANIFEST.json"
_MANIFEST_SIG = _MANIFESTS_DIR / "MANIFEST.sig"
_PUB_KEY      = _REPO_ROOT / "forge_test.pub"

# ── Helpers ───────────────────────────────────────────────────────────────────

def _canonical_json(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _ed25519_verify(pub_path: Path, sig_hex: str, payload: bytes) -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from cryptography.exceptions import InvalidSignature
        raw = bytes.fromhex(pub_path.read_text(encoding="ascii").strip())
        pub = Ed25519PublicKey.from_public_bytes(raw)
        pub.verify(bytes.fromhex(sig_hex), payload)
        return True
    except Exception:
        return False


def _ed25519_sign(key_hex: str, payload: bytes) -> str:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(key_hex))
    return priv.sign(payload).hex()


HAS_CRYPTO = True
try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
except ImportError:
    HAS_CRYPTO = False

HAS_MANIFEST = _MANIFEST.exists() and _MANIFEST_SIG.exists() and _PUB_KEY.exists()
HAS_KEY      = (_REPO_ROOT / "forge_test.key").exists()


# ══════════════════════════════════════════════════════════════════════════════
# Group 1 — Manifest file structure
# ══════════════════════════════════════════════════════════════════════════════

def test_manifest_file_exists():
    """MANIFEST.json must be present at the expected path."""
    assert _MANIFEST.exists(), (
        f"MANIFEST.json not found at {_MANIFEST}\n"
        "  Run: python cert-suite/runner/forge_manifest.py --key forge_test.key"
    )


def test_manifest_sig_exists():
    """MANIFEST.sig must be present alongside MANIFEST.json."""
    assert _MANIFEST_SIG.exists(), (
        f"MANIFEST.sig not found at {_MANIFEST_SIG}\n"
        "  Run: python cert-suite/runner/forge_manifest.py --key forge_test.key"
    )


def test_public_key_exists():
    """forge_test.pub must be committed to the repo for verification."""
    assert _PUB_KEY.exists(), (
        f"forge_test.pub not found at {_PUB_KEY}\n"
        "  Commit forge_test.pub alongside MANIFEST.json."
    )


def test_manifest_is_valid_json():
    """MANIFEST.json must be parseable, non-empty JSON."""
    assert _MANIFEST.exists(), "MANIFEST.json missing"
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    assert isinstance(manifest, dict), "MANIFEST.json root must be a JSON object"
    assert manifest.get("files"), "MANIFEST.json 'files' section is empty"


def test_manifest_version_is_current():
    """MANIFEST.json must be schema version 2 (includes conftest + tools)."""
    assert _MANIFEST.exists(), "MANIFEST.json missing"
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    version = manifest.get("version", 0)
    assert version >= 2, (
        f"MANIFEST.json is schema version {version} — expected ≥2.\n"
        "  Version 2 adds conftest.py and tool-file coverage.\n"
        "  Re-run: python cert-suite/runner/forge_manifest.py --key forge_test.key"
    )


def test_manifest_has_suite_field():
    """MANIFEST.json must identify the suite."""
    assert _MANIFEST.exists(), "MANIFEST.json missing"
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    assert "ForgeCAD" in manifest.get("suite", ""), (
        "MANIFEST.json 'suite' field missing or incorrect"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 2 — Coverage completeness
# ══════════════════════════════════════════════════════════════════════════════

def test_manifest_covers_conftest():
    """
    conftest.py MUST be in the manifest.

    conftest.py defines the tolerance constants (ABS_TOL_VOLUME, REL_TOL_VOLUME,
    etc.) that determine whether tests pass.  If it is not covered, an adversary
    could loosen tolerances without the manifest check detecting it.
    """
    assert _MANIFEST.exists(), "MANIFEST.json missing"
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    assert "conftest.py" in files, (
        "conftest.py is NOT in MANIFEST.json.\n"
        "  conftest.py defines tolerance constants that gate whether tests pass.\n"
        "  Its absence from the manifest is a security gap.\n"
        "  Fix: python cert-suite/runner/forge_manifest.py --key forge_test.key"
    )


def test_manifest_covers_all_test_files():
    """Every test_*.py file on disk must be listed in the manifest."""
    assert _MANIFEST.exists(), "MANIFEST.json missing"
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    covered = set(manifest.get("files", {}).keys())
    on_disk = {p.name for p in _TESTS_DIR.glob("test_*.py")}
    unlisted = on_disk - covered
    assert not unlisted, (
        f"Test files on disk but NOT in manifest: {sorted(unlisted)}\n"
        "  Run: python cert-suite/runner/forge_manifest.py --key forge_test.key"
    )


def test_manifest_has_tools_section():
    """
    MANIFEST.json must have a 'tools' section covering forge_test_runner.py
    and forge_verify.py.

    These scripts are as security-critical as the test files: a modified runner
    could suppress failures, a modified verifier could always return PASS.
    """
    assert _MANIFEST.exists(), "MANIFEST.json missing"
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    tools = manifest.get("tools", {})
    assert tools, (
        "MANIFEST.json has no 'tools' section.\n"
        "  forge_test_runner.py and forge_verify.py must be covered for a complete\n"
        "  audit trail.\n"
        "  Fix: python cert-suite/runner/forge_manifest.py --key forge_test.key"
    )
    for expected_tool in ("tools/forge_test_runner.py", "tools/forge_verify.py"):
        assert expected_tool in tools, (
            f"{expected_tool} is NOT in the manifest 'tools' section.\n"
            "  Fix: python cert-suite/runner/forge_manifest.py --key forge_test.key"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Group 3 — Cryptographic signature verification
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.skipif(not HAS_CRYPTO, reason="cryptography package not installed")
@pytest.mark.skipif(not HAS_MANIFEST, reason="MANIFEST.json / MANIFEST.sig / forge_test.pub not present")
def test_manifest_signature_valid():
    """
    MANIFEST.sig must be a valid Ed25519 signature over the canonical JSON bytes
    of MANIFEST.json.

    Canonical form = json.dumps(manifest, sort_keys=True, separators=(',',':')).
    Any whitespace difference or key re-ordering would invalidate the signature.
    """
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    sig_hex  = _MANIFEST_SIG.read_text(encoding="ascii").strip()
    payload  = _canonical_json(manifest)
    assert _ed25519_verify(_PUB_KEY, sig_hex, payload), (
        "MANIFEST.sig is INVALID — the manifest has been tampered with or was\n"
        "signed with a different key.  Do not trust any results from this suite."
    )


@pytest.mark.skipif(not HAS_CRYPTO, reason="cryptography package not installed")
@pytest.mark.skipif(not HAS_MANIFEST, reason="MANIFEST.json / forge_test.pub not present")
def test_forged_signature_is_rejected():
    """
    A randomly-generated 64-byte signature must NOT verify against the manifest.
    This proves the verification function cannot be trivially bypassed.
    """
    import os as _os
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    payload  = _canonical_json(manifest)
    forged   = _os.urandom(64).hex()
    assert not _ed25519_verify(_PUB_KEY, forged, payload), (
        "A forged random signature was ACCEPTED — the verification function is broken."
    )


@pytest.mark.skipif(not HAS_CRYPTO, reason="cryptography package not installed")
@pytest.mark.skipif(not HAS_MANIFEST, reason="MANIFEST.json / forge_test.pub not present")
def test_wrong_payload_is_rejected():
    """
    A valid signature over the manifest must NOT verify against a different payload.
    Tests that the signature is payload-bound, not just a valid-key proof.
    """
    sig_hex     = _MANIFEST_SIG.read_text(encoding="ascii").strip()
    wrong_payload = b'{"tampered": true}'
    assert not _ed25519_verify(_PUB_KEY, sig_hex, wrong_payload), (
        "Manifest signature verified against a WRONG payload — "
        "the verification function is not payload-binding."
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 4 — File hash integrity
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.skipif(not HAS_MANIFEST, reason="MANIFEST.json not present")
def test_all_covered_files_match_hashes():
    """
    Every file listed in MANIFEST.json['files'] must match its recorded SHA-256.

    This is the core tamper-detection test: any modification to a test file,
    conftest.py, or their content is detected here.
    """
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    failures = []
    for fname, expected_hash in sorted(manifest.get("files", {}).items()):
        fpath = _TESTS_DIR / fname
        if not fpath.exists():
            failures.append(f"MISSING  : {fname}")
            continue
        actual = _sha256_file(fpath)
        if actual != expected_hash:
            failures.append(
                f"MODIFIED : {fname}\n"
                f"  expected {expected_hash[:32]}…\n"
                f"  actual   {actual[:32]}…"
            )
    assert not failures, (
        "MANIFEST hash mismatch — files have changed since manifest was signed:\n"
        + "\n".join(failures)
    )


@pytest.mark.skipif(not HAS_MANIFEST, reason="MANIFEST.json not present")
def test_all_tool_files_match_hashes():
    """Every file in MANIFEST.json['tools'] must match its recorded SHA-256."""
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    tools    = manifest.get("tools", {})
    if not tools:
        pytest.skip("No 'tools' section in manifest (v1 manifest)")

    failures = []
    for rel_path, expected_hash in sorted(tools.items()):
        fpath = _REPO_ROOT / rel_path
        if not fpath.exists():
            failures.append(f"MISSING  : {rel_path}")
            continue
        actual = _sha256_file(fpath)
        if actual != expected_hash:
            failures.append(
                f"MODIFIED : {rel_path}\n"
                f"  expected {expected_hash[:32]}…\n"
                f"  actual   {actual[:32]}…"
            )
    assert not failures, (
        "Tool file hash mismatch — tool scripts have changed since manifest was signed:\n"
        + "\n".join(failures)
    )


@pytest.mark.skipif(not HAS_CRYPTO, reason="cryptography package not installed")
def test_single_byte_modification_detected():
    """
    Modifying a single byte in any covered file must change its SHA-256 hash.

    Uses conftest.py as a representative file since it defines tolerances —
    the most security-sensitive content in the suite.
    """
    conftest = _TESTS_DIR / "conftest.py"
    assert conftest.exists(), "conftest.py missing"

    original = conftest.read_bytes()
    original_hash = hashlib.sha256(original).hexdigest()

    # Flip the last byte
    modified = original[:-1] + bytes([(original[-1] ^ 0xFF)])
    modified_hash = hashlib.sha256(modified).hexdigest()

    assert original_hash != modified_hash, (
        "SHA-256 collision: original and single-byte-modified file have the same hash.\n"
        "This should be cryptographically impossible — something is very wrong."
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 5 — Canonical JSON determinism
# ══════════════════════════════════════════════════════════════════════════════

def test_canonical_json_is_deterministic():
    """
    Canonical JSON serialisation of the manifest must produce identical bytes
    on repeated calls.  Non-determinism here would cause intermittent signature
    failures.
    """
    assert _MANIFEST.exists(), "MANIFEST.json missing"
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    runs = [_canonical_json(manifest) for _ in range(10)]
    assert len(set(runs)) == 1, (
        f"Canonical JSON is not deterministic — got {len(set(runs))} distinct outputs "
        "across 10 calls.  Signature verification would be unreliable."
    )


def test_canonical_json_key_order_independence():
    """
    Canonical JSON must produce the same bytes regardless of key insertion order.
    Verifies sort_keys=True is effective.
    """
    obj_a = {"z": 1, "a": 2, "m": 3}
    obj_b = {"a": 2, "m": 3, "z": 1}
    assert _canonical_json(obj_a) == _canonical_json(obj_b), (
        "Canonical JSON is sensitive to key order — sort_keys is not working correctly."
    )


def test_canonical_json_no_whitespace():
    """Canonical JSON must use compact separators (no spaces after , or :)."""
    obj = {"key": "value", "num": 42}
    result = _canonical_json(obj).decode("utf-8")
    assert " " not in result, (
        f"Canonical JSON contains whitespace: {result!r}\n"
        "  This would cause signature mismatches between producers and verifiers."
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 6 — Round-trip signing (requires private key — skipped on CI without key)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.skipif(not HAS_CRYPTO, reason="cryptography package not installed")
@pytest.mark.skipif(not HAS_KEY, reason="forge_test.key not present (not available on CI without key)")
def test_sign_and_verify_round_trip():
    """
    Sign a synthetic results dict and immediately verify it.
    End-to-end proof that produce→verify works with the actual key on disk.
    """
    key_path = _REPO_ROOT / "forge_test.key"
    key_hex  = key_path.read_text(encoding="ascii").strip()

    payload_obj = {
        "schema_version": 1,
        "suite": "ForgeCAD Kernel Tests",
        "manifest_hash": "abc123",
        "summary": {"passed": 334, "failed": 0},
        "run_timestamp": "2026-01-01T00:00:00+00:00",
    }
    payload = _canonical_json(payload_obj)
    sig_hex = _ed25519_sign(key_hex, payload)

    assert _ed25519_verify(_PUB_KEY, sig_hex, payload), (
        "Sign→verify round-trip FAILED with the actual key pair.\n"
        "The keypair may be corrupted or mismatched."
    )


@pytest.mark.skipif(not HAS_CRYPTO, reason="cryptography package not installed")
@pytest.mark.skipif(not HAS_KEY, reason="forge_test.key not present")
def test_modified_results_signature_invalid():
    """
    A signature produced for one results dict must NOT verify for a modified dict.
    Ensures results cannot be tampered with after signing.
    """
    key_path = _REPO_ROOT / "forge_test.key"
    key_hex  = key_path.read_text(encoding="ascii").strip()

    original = {"passed": 334, "failed": 0, "timestamp": "2026-01-01"}
    modified = {"passed": 334, "failed": 0, "timestamp": "2026-01-02"}  # 1 day later

    sig = _ed25519_sign(key_hex, _canonical_json(original))
    assert not _ed25519_verify(_PUB_KEY, sig, _canonical_json(modified)), (
        "A signature produced for results_A verified against DIFFERENT results_B.\n"
        "Results tampering would not be detected — the signing chain is broken."
    )


def _chmod_effective(path: Path) -> bool:
    """Return True if chmod actually changes file permissions on this filesystem.

    Some filesystems (macOS volumes mounted via virtiofs/9p in Linux sandboxes)
    silently accept chmod calls but do not persist the change.  We probe by
    attempting a round-trip chmod to a distinct mode and checking if it took.
    The original mode is always restored before returning.
    """
    try:
        original = path.stat().st_mode & 0o777
        # Try to flip to a clearly different mode
        probe_target = 0o666 if original != 0o666 else 0o644
        os.chmod(path, probe_target)
        actual = path.stat().st_mode & 0o777
        os.chmod(path, original)   # restore unconditionally
        return actual == probe_target
    except (OSError, PermissionError):
        return False


@pytest.mark.skipif(not HAS_CRYPTO, reason="cryptography package not installed")
@pytest.mark.skipif(not HAS_KEY, reason="forge_test.key not present")
def test_public_key_permissions():
    """
    forge_test.pub must be world-readable (0o644) so that any user can run
    forge_verify.py without needing to change permissions.

    Skipped on filesystems that do not support POSIX permission bits
    (e.g. macOS volumes mounted in a Linux sandbox via FUSE/virtiofs).
    The fix is applied when regenerating keypairs via forge_keygen.py.
    """
    if sys.platform == "win32":
        pytest.skip("POSIX file permissions not applicable on Windows")
    if not _chmod_effective(_PUB_KEY):
        pytest.skip(
            "Filesystem does not honour chmod (macOS volume mounted in Linux sandbox).\n"
            "  Run this check natively on macOS/Linux with: python tools/forge_verify.py"
        )
    mode = oct(_PUB_KEY.stat().st_mode)[-3:]
    assert mode == "644", (
        f"forge_test.pub has permissions {mode} — expected 644.\n"
        "  World-readable is required so anyone can run forge_verify.py.\n"
        "  Fix: chmod 644 forge_test.pub"
    )


@pytest.mark.skipif(not HAS_KEY, reason="forge_test.key not present")
def test_private_key_permissions():
    """
    forge_test.key must be owner-read-only (0o600) — the private key must
    never be group- or world-readable.

    Skipped on filesystems that do not support POSIX permission bits.
    """
    if sys.platform == "win32":
        pytest.skip("POSIX file permissions not applicable on Windows")
    key_path = _REPO_ROOT / "forge_test.key"
    if not _chmod_effective(key_path):
        pytest.skip(
            "Filesystem does not honour chmod — run this check natively on macOS/Linux."
        )
    mode = oct(key_path.stat().st_mode)[-3:]
    assert mode == "600", (
        f"forge_test.key has permissions {mode} — expected 600.\n"
        "  The private key must be owner-read-only to prevent unauthorised signing.\n"
        "  Fix: chmod 600 forge_test.key"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Group 7 — Runner security contracts
# ══════════════════════════════════════════════════════════════════════════════

def test_runner_script_exists():
    """forge_test_runner.py must be present in tools/."""
    runner = _TOOLS_DIR / "forge_test_runner.py"
    assert runner.exists(), f"forge_test_runner.py not found at {runner}"


def test_verifier_script_exists():
    """forge_verify.py must be present in tools/."""
    verifier = _TOOLS_DIR / "forge_verify.py"
    assert verifier.exists(), f"forge_verify.py not found at {verifier}"


def test_runner_blocks_skip_manifest_and_sign():
    """
    The runner source must contain the guard that blocks --skip-manifest-check
    combined with --sign.  This prevents signing results that bypassed integrity
    checking — which would produce a cryptographically authenticated but
    untrustworthy artefact.
    """
    runner = _TOOLS_DIR / "forge_test_runner.py"
    assert runner.exists(), "forge_test_runner.py missing"
    source = runner.read_text(encoding="utf-8")
    assert "skip_manifest_check and args.sign" in source, (
        "forge_test_runner.py does NOT block --skip-manifest-check + --sign.\n"
        "  This security guard is missing.  A user could produce signed results\n"
        "  that bypassed manifest verification."
    )


def test_verifier_checks_conftest_coverage():
    """
    forge_verify.py must check that conftest.py is in the manifest.
    Verifies the security gap has been closed in the verifier code.
    """
    verifier = _TOOLS_DIR / "forge_verify.py"
    assert verifier.exists(), "forge_verify.py missing"
    source = verifier.read_text(encoding="utf-8")
    assert "conftest.py" in source, (
        "forge_verify.py does not check for conftest.py in the manifest.\n"
        "  Tolerance-constant tampering via conftest.py would not be detected."
    )


def test_verifier_has_tool_hash_check():
    """
    forge_verify.py must implement check_tool_hashes() — the function that
    verifies the runner and verifier themselves match the manifest.
    """
    verifier = _TOOLS_DIR / "forge_verify.py"
    assert verifier.exists(), "forge_verify.py missing"
    source = verifier.read_text(encoding="utf-8")
    assert "check_tool_hashes" in source, (
        "forge_verify.py does not implement check_tool_hashes().\n"
        "  Tool file integrity (runner + verifier) cannot be verified."
    )
