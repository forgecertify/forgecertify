#!/bin/bash
# ForgeCertify — macOS codesign + notarize script
# Usage: bash scripts/codesign-macos.sh <binary_path>
# Requires env vars: APPLE_CERTIFICATE, APPLE_CERTIFICATE_PASSWORD, APPLE_TEAM_ID, APPLE_APP_PASSWORD

set -euo pipefail

BINARY="${1:?Usage: codesign-macos.sh <binary_path>}"
KEYCHAIN_PASSWORD=$(openssl rand -base64 32)
KEYCHAIN_PATH="$RUNNER_TEMP/forgecertify.keychain-db"

echo "==> Importing certificate into keychain"
echo "$APPLE_CERTIFICATE" | base64 --decode -o "$RUNNER_TEMP/certificate.p12"
security create-keychain -p "$KEYCHAIN_PASSWORD" "$KEYCHAIN_PATH"
security set-keychain-settings -lut 21600 "$KEYCHAIN_PATH"
security unlock-keychain -p "$KEYCHAIN_PASSWORD" "$KEYCHAIN_PATH"
security import "$RUNNER_TEMP/certificate.p12" \
  -P "$APPLE_CERTIFICATE_PASSWORD" \
  -A -t cert -f pkcs12 \
  -k "$KEYCHAIN_PATH"
security list-keychain -d user -s "$KEYCHAIN_PATH"
security set-key-partition-list -S apple-tool:,apple: -s -k "$KEYCHAIN_PASSWORD" "$KEYCHAIN_PATH"

echo "==> Signing binary"
codesign --force --options runtime \
  --sign "Developer ID Application: Theodore Schmidt ($APPLE_TEAM_ID)" \
  --timestamp \
  "$BINARY"

echo "==> Verifying signature"
codesign --verify --verbose "$BINARY"

echo "==> Creating zip for notarization"
ZIP_PATH="${BINARY}.zip"
ditto -c -k --keepParent "$BINARY" "$ZIP_PATH"

echo "==> Debug: APPLE_ID length=$(echo "${APPLE_ID:-}" | wc -c | tr -d ' ')"
echo "==> Debug: APPLE_APP_PASSWORD length=$(echo "${APPLE_APP_PASSWORD:-}" | wc -c | tr -d ' ')"
echo "==> Debug: APPLE_TEAM_ID length=$(echo "${APPLE_TEAM_ID:-}" | wc -c | tr -d ' ')"
echo "==> Submitting for notarization"
CLEAN_APPLE_ID=$(echo "${APPLE_ID:-}" | tr -d '[:space:]')
CLEAN_TEAM_ID=$(echo "${APPLE_TEAM_ID:-}" | tr -d '[:space:]')
CLEAN_PASSWORD=$(echo "${APPLE_APP_PASSWORD:-}" | tr -d '[:space:]')

if [[ -z "$CLEAN_APPLE_ID" || -z "$CLEAN_TEAM_ID" || -z "$CLEAN_PASSWORD" ]]; then
  echo "ERROR: APPLE_ID, APPLE_TEAM_ID, and APPLE_APP_PASSWORD must all be set"
  echo "APPLE_ID set: $([ -n "$CLEAN_APPLE_ID" ] && echo yes || echo NO)"
  echo "APPLE_TEAM_ID set: $([ -n "$CLEAN_TEAM_ID" ] && echo yes || echo NO)"
  echo "APPLE_APP_PASSWORD set: $([ -n "$CLEAN_PASSWORD" ] && echo yes || echo NO)"
  exit 1
fi
xcrun notarytool submit "$ZIP_PATH" \
  --apple-id "$CLEAN_APPLE_ID" \
  --team-id "$CLEAN_TEAM_ID" \
  --password "$CLEAN_PASSWORD" \
  --wait

echo "==> Stapling notarization ticket"
xcrun stapler staple "$BINARY"

echo "==> Done: $BINARY is signed and notarized"
