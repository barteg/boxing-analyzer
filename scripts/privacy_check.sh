#!/usr/bin/env bash
# Fail if staged/tracked content contains names from athletes.local.yaml, or media / run outputs.
# Used by .githooks/pre-commit and by the Claude Code PreToolUse hook (.claude/settings.json).
cd "$(git rev-parse --show-toplevel)" || exit 0
fail=0
if [ -f athletes.local.yaml ]; then
  names=$(grep -E '^\s*-?\s*name:' athletes.local.yaml | sed -E 's/.*name:\s*//; s/\s*#.*//' | grep -v '^$')
  if [ -n "$names" ]; then
    hits=$(git grep --cached -n -i -w -F -f <(printf '%s\n' "$names") -- . ':!athletes.example.yaml' 2>/dev/null)
    [ -n "$hits" ] && { echo "privacy_check: names of people from athletes.local.yaml found:" >&2; echo "$hits" | head -20 >&2; fail=1; }
  fi
fi
media=$(git diff --cached --name-only | grep -Ei '\.(mp4|mov|avi|mkv|jpg|jpeg|png|npz)$|^(runs|share|sessions)/|athletes\.local|CLAUDE\.local')
[ -n "$media" ] && { echo "privacy_check: media, run outputs or local files staged:" >&2; echo "$media" >&2; fail=1; }
[ $fail = 1 ] && echo "Commit blocked. Remove these, or use 'athlete' / 'partner' wording. See CLAUDE.md privacy rule." >&2
exit $fail
