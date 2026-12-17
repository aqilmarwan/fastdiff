#!/usr/bin/env bash
# Mechanical checks for the media track (docs/media, web/scripts/media,
# web/lib/media). Ends in a pass/fail table. Review sheets and the people rule
# are judgment checks in SKILL.md. Read-only: HEAD requests to the media domain.
set -uo pipefail
root=$(git rev-parse --show-toplevel) || exit 1
logs=$(mktemp -d "${TMPDIR:-/tmp}/verify-media.XXXXXX")
rows=()
failed=0

# The line of a log that shows the result: a test count, "verified", "All
# checks passed", else the last non-blank line. Colour codes stripped.
evidence() {
  local clean
  clean=$(perl -pe 's/\e\[[0-9;]*m//g' "$1" | grep -E '[^[:space:]]')
  { grep -E 'passed|Tests +[0-9]|verified|All checks|declared|tensorrt==' <<<"$clean" || tail -n 1 <<<"$clean"; } \
    | tail -n 1 | sed 's/^[[:space:]]*//' | cut -c1-80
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

run install pnpm install --frozen-lockfile
run tests pnpm test tests/media.test.ts tests/shots.test.ts tests/video-shots.test.ts
# Every file the manifest lists, as a browser fetches it from media.centshot.ai:
# status, size, type, cache lifetime, CORS. No credentials needed.
run r2 pnpm -s media:upload --verify-only

printf '\nverify-media  %s  %s\n\n' "$(git -C "$root" rev-parse --short HEAD)" "$(date -u +%FT%TZ)"
printf '%-10s %-8s %-6s %s\n' check result time evidence
printf '%-10s %-8s %-6s %s\n' ---------- -------- ------ --------
for row in "${rows[@]}"; do IFS='|' read -r a b c d <<<"$row"; printf '%-10s %-8s %-6s %s\n' "$a" "$b" "$c" "$d"; done
printf '\nlogs: %s\n' "$logs"
exit $failed
