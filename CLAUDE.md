# Boxing technique analyser

Turns boxing videos into body-mechanics data (pose, centre of mass, balance, guard, footwork, punch
sequencing), highlight clips with optional corrections, and a phone-friendly page. CLI usage is in README.md.

This is a team repo and everyone works with Claude Code. This file, `.claude/agents/`, `.claude/skills/`,
`.claude/settings.json` and `docs/handoffs/` are shared. Personal things stay local and gitignored:
- `athletes.local.yaml`: who is who in *your* videos: names, heights, stance, appearance, corrections opt-in.
  Copy it from `athletes.example.yaml`. **Read it before naming anyone or passing `--names` / `--heights`.**
- `CLAUDE.local.md`: your machine (GPU, disk, paths, test clip, your page links).
- `runs/`, `share/`, `sessions/`, videos and model weights.

## Layout
- `boxer/`: pipeline: extract → identify → kinematics → punches → report → visuals → highlights → page
- `analyze`: launcher (`./analyze VIDEO …`, `./analyze page …`). `coach` / `buddy`: start the agent sessions.
- `docs/handoffs/`: shared session handoffs (see "Sharing context" below).
- A/B labels are assigned **per video** by detection count. Check `runs/<name>/people.jpg` against the
  appearance notes in `athletes.local.yaml`.

## Branches and workflow
- `main` is protected: changes arrive by pull request with one review (a human, or `qa-reviewer` plus a human).
- Branch names: `feat/<topic>`, `fix/<topic>`, `exp/<topic>` (experiments), `feature/multicam-3d` (long-running).
- Coding agents work in a git worktree on their branch, and never commit straight to `main`.
- Commit messages: imperative summary line, then the why. Commits end with the attribution lines from the
  session instructions.

## Sharing context between teammates
Claude Code chat history is per person and per machine, so we share context explicitly:
- At the end of meaningful work, run `/handoff`. It writes `docs/handoffs/YYYY-MM-DD-<topic>.md`
  (goal, decisions with reasons, what was tried, results, next steps), and you commit it with your PR.
- When starting work, read the latest handoffs for your area before asking questions already answered there.
- Durable decisions go in `docs/decisions.md` (one line each: date, decision, why).

## Rules every agent follows
- **Privacy:** never commit footage, frames, run outputs, names, heights or training logs. Videos contain
  real people. Pages with results are published **private** (owner only). Never update a shared/public artifact.
  Before any `git push`, run `git diff --cached --stat` plus a grep for names from `athletes.local.yaml`.
- **No punch snapshot sheets** (`punches_*.jpg`) in anything published or sent. Clips only.
- `--corrections` is opt-in per athlete (`corrections: true` in `athletes.local.yaml`).
- `--shadow` for shadowboxing videos (no target, so no out-of-range flag).
- Honest limits: 2D single camera, usually 30 fps, heuristic flags. Never present estimates as measurements.
- Validate before claiming. Detection changes are checked on a 60 s test clip (see `CLAUDE.local.md`) and
  by looking at rendered frames, not only at numbers.
- Never pip-install torch into `.venv`. Reuse a system CUDA torch (`--system-site-packages`).

## Checks
```
python -c "import ast,sys;[ast.parse(open(f).read()) for f in sys.argv[1:]]" boxer/*.py
./analyze "$TEST_VIDEO" --start 380 --end 440 --out runs/test_pads --no-video   # names/heights from athletes.local.yaml
```

## License
AGPL-3.0 (required by Ultralytics YOLO). Anything built on this repo and offered to others, including as a web
service, must publish its source.
