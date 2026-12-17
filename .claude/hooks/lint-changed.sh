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
# Resolve symlinks (macOS /tmp is /private/tmp), so the web/ test below compares
# like with like.
file=$(cd "$(dirname "$file")" && pwd -P)/$(basename "$file")

# The root of the checkout that holds the file, which is not the session's project
# dir when an owner works in its own worktree.
root=$(git -C "$(dirname "$file")" rev-parse --show-toplevel 2>/dev/null) || exit 0
root=$(cd "$root" && pwd -P)

case "$file" in
  *.py)
    command -v ruff >/dev/null 2>&1 || exit 0
    if ! out=$(cd "$root" && ruff check --quiet "$file" 2>&1); then
      # pyproject.toml pins ruff's version; a different one refuses to run, which
      # is a setup problem, not a finding in the file.
      if grep -q "Required version" <<<"$out"; then
        printf 'lint hook: the ruff on PATH is not the pinned one, so %s was not checked.\n%s\nRun: pip install -r requirements-dev.txt\n' "$file" "$out" >&2
        exit 2
      fi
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
