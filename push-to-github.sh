#!/usr/bin/env bash
# Run once from Terminal to move ForgeCertify to the forgecertify GitHub org.
# Requires: gh CLI authenticated (brew install gh && gh auth login)
#
# STEP 0 (one-time, ~30 seconds in browser):
#   Create the forgecertify org at https://github.com/organizations/new
#   Then run: bash push-to-github.sh
set -euo pipefail

ORG="forgecertify"
REPO_NAME="forgecertify"
REPO="$ORG/$REPO_NAME"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OLD_REPO="ttmschmidt/forgecertify"

# ── 0. Preflight ──────────────────────────────────────────────────────────────

echo ""
echo "── [0/5] Preflight"

if ! command -v gh &>/dev/null; then
  echo "ERROR: gh CLI not found. Install: brew install gh && gh auth login"; exit 1
fi

GH_USER=$(gh api /user --jq '.login' 2>/dev/null || echo "")
if [[ -z "$GH_USER" ]]; then
  echo "ERROR: gh not authenticated. Run: gh auth login"; exit 1
fi
echo "    Authenticated as: $GH_USER"

if ! gh api /orgs/$ORG &>/dev/null; then
  echo ""
  echo "  ✗ The '$ORG' GitHub org does not exist yet."
  echo "  Create it: https://github.com/organizations/new"
  echo "  Then re-run: bash push-to-github.sh"
  exit 1
fi
echo "    Org $ORG: ✓"

# ── 1. Create forgecertify/forgecertify under the org ────────────────────────

echo ""
echo "── [1/5] Creating $REPO"
RESP=$(gh api /orgs/$ORG/repos \
  --method POST \
  -f name="$REPO_NAME" \
  -f description="The open standard for CAD geometry kernel certification — 2,223 tests, signed results, 8 kernel adapters" \
  -f homepage="https://forgecertify.org" \
  -F has_wiki=false \
  -F private=false \
  2>&1 || true)

if echo "$RESP" | grep -q '"already exists"'; then
  echo "    Repo already exists — will push to it ✓"
elif echo "$RESP" | grep -q '"full_name"'; then
  echo "    Created ✓"
else
  echo "    $RESP"
fi

# ── 2. Update remote and push ─────────────────────────────────────────────────

echo ""
echo "── [2/5] Updating remote to $REPO"
cd "$DIR"
REMOTE_URL="https://github.com/$REPO.git"
git remote set-url origin "$REMOTE_URL"
echo "    Remote updated ✓"

# ── 3. Commit pyproject.toml URL change ───────────────────────────────────────

echo ""
echo "── [3/5] Committing URL update"
git add pyproject.toml push-to-github.sh 2>/dev/null || true
if git diff --cached --quiet; then
  echo "    Nothing new to commit"
else
  git commit -m "Move to forgecertify org — independent of ForgeCAD

ForgeCertify is the open standard for CAD kernel certification.
It must be completely independent of any kernel it certifies.
This commit moves the canonical remote to github.com/forgecertify/forgecertify."
fi

# ── 4. Push main ──────────────────────────────────────────────────────────────

echo ""
echo "── [4/5] Pushing to $REPO"
git branch -M main 2>/dev/null || true
git push -u origin main
echo "    Pushed ✓"

# ── 5. Tag v1.0.0 (if not already tagged) ────────────────────────────────────

echo ""
echo "── [5/5] Ensuring v1.0.0 tag"
git tag -l | grep -q "^v1.0.0$" || git tag -a v1.0.0 -m "ForgeCertify 1.0.0"
git push origin v1.0.0 2>/dev/null || git push --tags origin
echo "    Tagged ✓"

# ── Done ─────────────────────────────────────────────────────────────────────

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  ForgeCertify is live                                         ║"
echo "║  https://github.com/forgecertify/forgecertify                 ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""
echo "Old repo (ttmschmidt/forgecertify) can now be deleted or archived."
echo "Next: update any ForgeCAD references from ttmschmidt to forgecertify org."
echo ""
