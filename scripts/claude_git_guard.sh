#!/usr/bin/env bash
# Claude Code PreToolUse hook: run the privacy check before Claude runs git commit / git push.
cmd=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("command",""))' 2>/dev/null)
case "$cmd" in *"git commit"*|*"git push"*|*"gh pr create"*) "$CLAUDE_PROJECT_DIR/scripts/privacy_check.sh" || exit 2;; esac
exit 0
