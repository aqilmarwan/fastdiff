#!/usr/bin/env bash
# Mechanical checks for the serving track (inference/), as CI runs them, plus
# the two invariants a diff can silently break. Ends in a pass/fail table.
# Judgment checks (output finite and non-constant) are in SKILL.md.
set -uo pipefail
root=$(git rev-parse --show-toplevel) || exit 1
logs=$(mktemp -d "${TMPDIR:-/tmp}/verify-serving.XXXXXX")
rows=()
failed=0
notrun=0

# The line of a log that shows the result: a test count, "verified", "All
# checks passed", else the last non-blank line. Colour codes stripped.
evidence() {
  local clean
  clean=$(perl -pe 's/\e\[[0-9;]*m//g' "$1" | grep -E '[^[:space:]]')
  { grep -E 'passed|Tests +[0-9]|verified|All checks|declared|tensorrt==' <<<"$clean" || tail -n 1 <<<"$clean"; } \
    | tail -n 1 | sed 's/^[[:space:]]*//' | cut -c1-80
}

run() {  # run <name> <command...>: at the repo root, log to a file, record the result
  local name=$1; shift
  local start=$SECONDS
  if (cd "$root" && "$@") >"$logs/$name.log" 2>&1; then
    rows+=("$name|pass|$((SECONDS - start))s|$(evidence "$logs/$name.log")")
  else
    rows+=("$name|FAIL|$((SECONDS - start))s|$logs/$name.log")
    failed=1
  fi
}
skip() { rows+=("$1|not run|-|$2"); notrun=1; }

run ruff ruff check .
if command -v ffmpeg >/dev/null 2>&1; then
  run pytest env STUDIO_DEMO=true pytest inference -q
else
  skip pytest "ffmpeg not installed (clip delivery tests run the real encoder)"
fi
# The TRT execution context is single-threaded: generations go through the lock.
# Every place main takes it must still take it: a count, not "appears once",
# because removing it from one of several endpoints is exactly the bug.
# Compared with main's merge base. Without one (no origin remote, a shallow or
# forked clone) there is nothing to compare against: that is "not run", never a
# pass, because comparing the branch with itself proves nothing.
base_ref=$(git -C "$root" merge-base origin/main HEAD 2>/dev/null) || base_ref=""
if [ -z "$base_ref" ]; then
  skip lock "no merge base with origin/main to compare the lock against (fetch origin)"
else
  # shellcheck disable=SC2329  # called through run, below
  lock_check() {
    local base head
    base=$(git show "$base_ref:inference/main.py" | grep -c "async with _generating")
    head=$(grep -c "async with _generating" inference/main.py)
    grep -q "^_generating = asyncio.Lock()" inference/main.py || { echo "_generating is no longer declared"; return 1; }
    [ "$head" -ge "$base" ] || { echo "_generating taken $head times, main takes it $base"; return 1; }
    echo "_generating declared, taken $head times (main: $base)"
  }
  run lock lock_check
fi
# .plan engines are pinned to the TRT they were built with.
run trt-pin bash -c 'grep -Eq "^tensorrt==10\.3\.0([[:space:]]|#|$)" inference/requirements-gpu.txt && echo "tensorrt==10.3.0"'

printf '\nverify-serving  %s  %s\n\n' "$(git -C "$root" rev-parse --short HEAD)" "$(date -u +%FT%TZ)"
printf '%-10s %-8s %-6s %s\n' check result time evidence
printf '%-10s %-8s %-6s %s\n' ---------- -------- ------ --------
for row in "${rows[@]}"; do IFS='|' read -r a b c d <<<"$row"; printf '%-10s %-8s %-6s %s\n' "$a" "$b" "$c" "$d"; done
printf '\nlogs: %s\n' "$logs"
# 1: a check failed. 2: nothing failed, but a check did not run, which is not a pass.
[ "$failed" -eq 1 ] && exit 1
[ "$notrun" -eq 1 ] && exit 2
exit 0
