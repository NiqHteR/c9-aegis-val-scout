#!/usr/bin/env bash
set -euo pipefail
if [ -z "${GH_TOKEN:-}" ]; then
  echo "Kullanim: GH_TOKEN=ghp_xxx bash scripts/push_with_token.sh"
  exit 1
fi
curl -sS -H "Authorization: Bearer ${GH_TOKEN}" -H "Accept: application/vnd.github+json" \
  https://api.github.com/user/repos -d '{"name":"c9-aegis-val-scout","private":false,"description":"Cloud9 x JetBrains 2026 Category 1: C9 AEGIS VALORANT Tactical War-Room"}' >/dev/null || true
ASKPASS_TMP=$(mktemp)
trap 'rm -f "$ASKPASS_TMP"' EXIT
printf '#!/usr/bin/env bash\necho "%s"\n' "${GH_TOKEN}" > "$ASKPASS_TMP"
chmod 700 "$ASKPASS_TMP"
GIT_TERMINAL_PROMPT=0 GIT_ASKPASS="$ASKPASS_TMP" git push -u "https://NiqHteR@github.com/NiqHteR/c9-aegis-val-scout.git" main
curl -sS -X POST -H "Authorization: Bearer ${GH_TOKEN}" -H "Accept: application/vnd.github+json" \
  "https://api.github.com/repos/NiqHteR/c9-aegis-val-scout/pages" \
  -d '{"source":{"branch":"main","path":"/docs"}}' >/dev/null || true
echo "[CANLI YAYIN TAMAM] Repo: https://github.com/NiqHteR/c9-aegis-val-scout | Pages: https://niqhter.github.io/c9-aegis-val-scout/"
