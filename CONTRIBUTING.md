# Contributing

1. Set up as in the README. Copy `athletes.example.yaml` to `athletes.local.yaml` and run `git config core.hooksPath .githooks`.
2. Branch from `main`: `feat/<topic>`, `fix/<topic>` or `exp/<topic>`.
3. Pipeline changes need evidence in the PR: before/after numbers on a test clip **and** what you checked
   visually (describe it; don't attach frames of real people unless they agreed).
4. End the session with `/handoff` and commit the file in `docs/handoffs/` with your PR.
5. Open a PR. One review is required. `qa-reviewer` (`claude --agent qa-reviewer`) can do a first pass.

Ideas and open problems are tracked in GitHub issues. Good first areas: footwork metrics, 60 fps support,
multi-camera 3D (`feature/multicam-3d`).
