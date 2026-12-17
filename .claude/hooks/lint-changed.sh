#!/usr/bin/env bash
# PostToolUse hook for Edit/Write: lint the one file Claude just changed and hand
# any findings straight back to it (exit 2 puts stderr in front of Claude), so a
# lint error is fixed in the same turn rather than found later by CI.
#
#   .py         ruff check, with the repo's pinned version and rules (pyproject.toml)
#   .ts / .tsx  eslint, with web/'s own config, for files under web/
#
# Anything else, or a tool that is not installed, passes silently: this is a fast
# early warning, not the gate. CI and the verify skills are the gate.
set -uo pipefail

file=$(python3 -c 'import json, sys; print(json.load(sys.stdin).get("tool_input", {}).get("file_path", ""))' 2>/dev/null) || exit 0
[ -n "$file" ] && [ -f "$file" ] || exit 0

# The root of the checkout that holds the file, which is not the session's project
# dir when an owner works in its own worktree.
root=$(git -C "$(dirname "$file")" rev-parse --show-toplevel 2>/dev/null) || exit 0

case "$file" in
  *.py)
    command -v ruff >/dev/null 2>&1 || exit 0
    if ! out=$(cd "$root" && ruff check --quiet "$file" 2>&1); then
      printf 'ruff found problems in %s (fix them before moving on):\n%s\n' "$file" "$out" >&2
      exit 2
    fi
    ;;
  *.ts | *.tsx)
    case "$file" in "$root"/web/*) ;; *) exit 0 ;; esac
    eslint="$root/web/node_modules/.bin/eslint"
    [ -x "$eslint" ] || exit 0
    if ! out=$(cd "$root/web" && "$eslint" --no-warn-ignored "$file" 2>&1); then
      printf 'eslint found problems in %s (fix them before moving on):\n%s\n' "$file" "$out" >&2
      exit 2
    fi
    ;;
esac
exit 0
