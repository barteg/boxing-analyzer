---
name: handoff
description: Write a shareable handoff of the current Claude session to docs/handoffs/ so teammates (and their Claude) can pick up the context. Use at the end of meaningful work, before opening a PR, or when the user says "handoff", "save context", "share this session" or "write up what we did".
---

# Session handoff

Claude Code chat history stays on one person's machine. A handoff is how this team shares context.

1. Pick a short kebab-case topic. Write `docs/handoffs/YYYY-MM-DD-<topic>.md` (today's date) with:
   ```
   # <topic>
   **Author:** <git config user.name> · **Branch:** <current branch> · **Date:** YYYY-MM-DD

   ## Goal
   ## What changed            (files and behaviour, with links to commits/PR if any)
   ## Decisions and why       (include options rejected and the reason)
   ## Evidence                (before/after numbers, which clip, what was checked visually)
   ## Gotchas                 (things that wasted time; pipeline weak spots found)
   ## Next steps              (concrete, ordered; who might pick each up)
   ```
2. **Privacy:** no names or heights of people in the videos (say "athlete" / "partner"), no personal stats,
   no frames, no absolute home paths, no artifact links. Code, metrics definitions and aggregate test-clip
   numbers are fine.
3. If a decision is durable (a convention, a threshold, an architectural choice), also append one line to
   `docs/decisions.md`: `- YYYY-MM-DD: <decision>, because <why>. (<handoff file>)`
4. Keep it under about 80 lines. Link, don't paste, long outputs.
5. Stage the files (`git add docs/`) and tell the user they go in with the next commit or PR. Don't push.
