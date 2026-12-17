#!/usr/bin/env bash
# Mechanical checks for the engines track (pipelines/, serverless/), on CPU.
# Ends in a pass/fail table. NEVER runs anything on Modal or a GPU: GPU steps
# (builds, the gate) stop at a cost estimate, per SKILL.md.
set -uo pipefail
root=$(git rev-parse --show-toplevel) || exit 1
logs=$(mktemp -d "${TMPDIR:-/tmp}/verify-engines.XXXXXX")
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
run serverless pytest serverless/tests -q
if python3 -c "import torch, diffusers, onnx" >/dev/null 2>&1; then
  run pipelines pytest pipelines/tests -q
else
  skip pipelines "needs CPU torch: see pipelines/requirements-test.txt"
fi
# A promoted engine lands in a catalog; it has to have come through a gate.
base_ref=$(git -C "$root" merge-base origin/main HEAD 2>/dev/null) || base_ref=""
if [ -z "$base_ref" ]; then
  skip catalog "no merge base with origin/main, so changed catalogs are unknown (fetch origin)"
fi
changed=""
[ -n "$base_ref" ] && changed=$(git -C "$root" diff --name-only "$base_ref" HEAD -- 'inference/*.yaml')
if [ -n "$changed" ]; then
  skip catalog "changed: $(echo "$changed" | tr "\n" " ")- needs gate output in the PR (SKILL.md)"
fi

printf '\nverify-engines  %s  %s\n\n' "$(git -C "$root" rev-parse --short HEAD)" "$(date -u +%FT%TZ)"
printf '%-10s %-8s %-6s %s\n' check result time evidence
printf '%-10s %-8s %-6s %s\n' ---------- -------- ------ --------
for row in "${rows[@]}"; do IFS='|' read -r a b c d <<<"$row"; printf '%-10s %-8s %-6s %s\n' "$a" "$b" "$c" "$d"; done
printf '\nlogs: %s\n' "$logs"
# 1: a check failed. 2: nothing failed, but a check did not run, which is not a pass.
[ "$failed" -eq 1 ] && exit 1
[ "$notrun" -eq 1 ] && exit 2
exit 0
