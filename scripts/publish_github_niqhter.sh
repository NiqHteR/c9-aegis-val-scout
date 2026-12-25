#!/usr/bin/env bash
set -euo pipefail
GH_USER="${1:-NiqHteR}"
GH_REPO="${2:-c9-aegis-val-scout}"

python3 scripts/check_license_clean.py
PYTHONPATH=src python3 -m unittest discover -s tests -v

if [ ! -d .git ]; then
  git init -b main
fi
git checkout -B main
if ! git config user.name >/dev/null 2>&1; then
  git config user.name "Erkan Yabanoglu"
fi
if ! git config user.email >/dev/null 2>&1; then
  git config user.email "niqhter@users.noreply.github.com"
fi
git add -A

if ! git diff --cached --quiet; then
  git commit -m "feat(aegis-v4): Nested OOF Operator profiler, Markov-Stackelberg solver & Live What-If War-Room"
fi

REMOTE_URL="https://github.com/${GH_USER}/${GH_REPO}.git"
if git remote get-url origin >/dev/null 2>&1; then
  git remote set-url origin "${REMOTE_URL}"
else
  git remote add origin "${REMOTE_URL}"
fi

echo "[GIT COMMIT READY] Branch=main -> ${REMOTE_URL}"
if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  gh repo view "${GH_USER}/${GH_REPO}" >/dev/null 2>&1 || gh repo create "${GH_USER}/${GH_REPO}" --public --description "Cloud9 x JetBrains 2026: Spatio-Temporal Bayesian VALORANT Operator Profiler & Stackelberg Utility War-Room"
  git push -u origin main
  gh api -X POST "repos/${GH_USER}/${GH_REPO}/pages" -f build_type="workflow" >/dev/null 2>&1 || true
  echo "[LIVE DEPLOYED] Repo: https://github.com/${GH_USER}/${GH_REPO}"
  echo "[GITHUB PAGES ] https://${GH_USER,,}.github.io/${GH_REPO}/"
else
  echo "[AUTH NEEDED FOR AUTO-PUSH] Run 'gh auth login' or 'git push -u origin main' to publish live."
fi
