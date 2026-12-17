#!/usr/bin/env bash
# Mechanical checks for the web track, as CI runs them, ending in a pass/fail
# table. Judgment checks (screenshots, scoping, the envelope) are in SKILL.md.
#
#   .claude/skills/verify-web/checks.sh            # from anywhere in the checkout
#   BASE=<preview url> VERCEL_PROTECTION_BYPASS=<secret> .claude/skills/verify-web/checks.sh
set -uo pipefail
root=$(git rev-parse --show-toplevel) || exit 1
logs=$(mktemp -d "${TMPDIR:-/tmp}/verify-web.XXXXXX")
rows=()
failed=0
notrun=0

# The line of a log that shows the result: a test count, "verified", "All
# checks passed", else the last non-blank line. Colour codes stripped.
evidence() {
  local clean
  clean=$(perl -pe 's/\e\[[0-9;]*m//g' "$1" | grep -E '[^[:space:]]')
  { grep -E 'passed|Tests +[0-9]|verified|All checks|declared|tensorrt==' <<<"$clean" || tail -n 1 <<<"$clean"; } \
    | tail -n 1 | sed 's/^[[:space:]]*//; s/^> .*/no findings (silent on success)/' | cut -c1-80
}

run() {  # run <name> <command...>: in web/, log to a file, record the result
  local name=$1; shift
  local start=$SECONDS
  if (cd "$root/web" && "$@") >"$logs/$name.log" 2>&1; then
    rows+=("$name|pass|$((SECONDS - start))s|$(evidence "$logs/$name.log")")
  else
    rows+=("$name|FAIL|$((SECONDS - start))s|$logs/$name.log")
    failed=1
  fi
}
skip() { rows+=("$1|not run|-|$2"); notrun=1; }

run install pnpm install --frozen-lockfile
run lint pnpm lint
run typecheck pnpm typecheck
run test pnpm test
# CI's placeholder env (ci-web.yml): the build must not dial the database.
run build env NEXT_TELEMETRY_DISABLED=1 \
  DATABASE_URL=postgresql://user:pass@localhost:5432/placeholder \
  AUTH_SECRET=ci-placeholder-secret-value-000000000000 \
  AUTH_GITHUB_ID=placeholder AUTH_GITHUB_SECRET=placeholder \
  AUTH_GOOGLE_ID=placeholder AUTH_GOOGLE_SECRET=placeholder \
  INFERENCE_URL=http://localhost:8000 pnpm build

# The preview for this commit, from Vercel's GitHub deployment, unless given.
base=${BASE:-}
if [ -z "$base" ] && command -v gh >/dev/null 2>&1; then
  sha=$(git -C "$root" rev-parse HEAD)
  id=$(gh api "repos/{owner}/{repo}/deployments?sha=$sha&environment=Preview" --jq '.[0].id // empty' 2>/dev/null)
  [ -n "$id" ] && base=$(gh api "repos/{owner}/{repo}/deployments/$id/statuses" \
    --jq '[.[] | select(.state == "success")][0].environment_url // empty' 2>/dev/null)
fi
if [ -z "$base" ]; then
  skip smoke "no preview for HEAD: push it, or set BASE"
elif [ -z "${VERCEL_PROTECTION_BYPASS:-}" ] && [[ "$base" == *.vercel.app* ]]; then
  skip smoke "$base is behind Vercel login: set VERCEL_PROTECTION_BYPASS"
else
  run smoke env BASE="$base" node scripts/smoke.mjs
fi

printf '\nverify-web  %s  %s\n\n' "$(git -C "$root" rev-parse --short HEAD)" "$(date -u +%FT%TZ)"
printf '%-10s %-8s %-6s %s\n' check result time evidence
printf '%-10s %-8s %-6s %s\n' ---------- -------- ------ --------
for row in "${rows[@]}"; do IFS='|' read -r a b c d <<<"$row"; printf '%-10s %-8s %-6s %s\n' "$a" "$b" "$c" "$d"; done
printf '\nlogs: %s\n' "$logs"
# 1: a check failed. 2: nothing failed, but a check did not run, which is not a pass.
[ "$failed" -eq 1 ] && exit 1
[ "$notrun" -eq 1 ] && exit 2
exit 0
