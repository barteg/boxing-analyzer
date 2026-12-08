# Boxing technique analyser

Turns a boxing video (pads, shadowboxing, sparring) into body-mechanics data, an overlay video and a
coaching report. A person can read it, and so can Claude.

## Setup
```
git clone git@github.com:barteg/boxing-analyzer.git && cd boxing-analyzer
python -m venv .venv --system-site-packages   # reuse a CUDA torch you already have; otherwise install torch first
.venv/bin/pip install -r requirements.txt
git config core.hooksPath .githooks           # privacy check before every commit
cp athletes.example.yaml athletes.local.yaml  # who is who in your videos (stays local)
```
The YOLO11 pose weights download automatically on the first run, into `models/`. Any NVIDIA GPU with 4 GB or more works,
and so does a CPU (slowly).

```
./analyze VIDEO [options]
./analyze ~/Videos/boxing/session.mp4 --heights A=1.80,B=1.72 --names A=Alex,B=Coach
```

Output goes to `runs/<video name>/`:

| file | what it is |
|---|---|
| `report.md` | coaching notes, punch table, technique flags, stance/balance/guard numbers, timestamps to review |
| `report.html` | interactive timeline charts (speed, CoM, balance, guard, head movement, range) |
| `annotated.mp4` | overlay: skeletons, centre of mass + plumb line, base of support, guard indicators, punch labels and speeds |
| `people.jpg` | who is A / B (check it, then rerun with `--names`) |
| `punches_<A/B>_N.jpg` | snapshot strips of selected punches (onset, peak speed, extension, return) |
| `punches.csv` | one row per punch, about 40 metrics |
| `frames.csv.gz` / `frames_10hz.csv` | every frame for each person: CoM, balance, joint angles, guard, speeds |
| `summary.json` | all summary numbers |
| `clips/` | cropped highlight clips (fastest punches, combos, each kind of mistake), each at normal speed then slow motion, plus `clips.json` |
| `page/` | ready-to-publish page: overlay video in phone-sized parts, clips, numbers, key |
| `poses.npz` | cached raw pose detections (re-runs skip pose estimation) |

## Options

- `--people N`: how many people to track (default 2)
- `--heights A=1.80,B=1.75`: body heights, used to convert to metres and m/s (default 1.75 m)
- `--names A=Me,B=Coach`: rename people after checking `people.jpg`
- `--stance A=orthodox,B=southpaw`: override the automatic stance detection
- `--start 60 --end 180`: analyse only part of the video (seconds)
- `--stride 2`: analyse every 2nd frame (faster, less accurate for fast punches)
- `--punch-threshold 1.2`: minimum wrist speed to count as a punch (body heights/s)
- `--corrections`: **opt-in**. Every mistake clip shows the correct way: a green ghost (hand back at the
  guard, head over the front knee, straight launch line, hip turn, how far short), a coaching cue, and a
  side-by-side with your own best clean rep of the same punch
- `--shadow`: shadowboxing (no target), so punches aren't judged as out of range
- `--clips-per-flag 2`, `--no-clips`, `--no-page`, `--title "Pad session"`
- `--no-video`: skip the overlay video. `--redo`: force pose estimation again.

## Fight footage (referee, broadcast camera cuts)
Track the referee as well, so he isn't confused with a boxer, then drop him by name:
```
./analyze round1.mp4 --people 3          # first pass: check people.jpg to see who is A/B/C
./analyze round1.mp4 --people 3 --names A=Red,B=Blue,C=-
```
Identity uses a red / blue / colourless torso signature (corner colours) and resets motion continuity at
camera cuts, so multi-camera broadcasts work. Cuts are detected from the picture (`boxer/scenes.py`,
cached in `cuts.json`). Every shot is smoothed and differentiated on its own, sudden whole-body jumps (identity
swaps in clinches) are treated the same way, and punches that span a cut, or are faster than 9 H/s, are discarded. Labels can differ between rounds, so check `people.jpg` for each one.

## Combined page for several sessions

```
./analyze page "runs/padwork=Pad session" "runs/shadowboxing=Shadowboxing" --out share/all --title "Boxing analysis"
```

This builds `share/all/index.html` with one tab per session. Publish that folder as an artifact to view it on a phone.

## Two cameras: sync and 3D

Film the same session with two phones from different angles (60 to 120 degrees apart works best;
both should see the whole body most of the time). Clap once in view of both at the start if you can.

```
./analyze multicam CAM_A.mp4 CAM_B.mp4 --name my-session --height 1.75 --people 1 --shadow
./analyze sync CAM_A.mp4 CAM_B.mp4            # only align them
```

- **sync**: offset and clock drift from the sound (onset envelope + GCC-PHAT), checked against picture
  motion; motion alone when a file has no audio. Writes `sync/a.mp4`, `sync/b.mp4` (same start, same
  constant fps, frame i = same instant), `side_by_side.mp4`, `sync_check.jpg`, `sync.json`. Override with `--offset`.
- **2D**: the usual analysis on each synced copy (`cam_a/`, `cam_b/`); unknown options are passed through.
- **3D** (`3d/`): the cameras are calibrated from the body itself (no checkerboard): essential matrix from
  joint correspondences over a grid of focal lengths, refined with reprojection error plus constant bone
  lengths. Every frame is triangulated, left/right swaps between views are resolved, the floor (planted
  ankles) is z = 0 and the scale comes from `--height`. Outputs `skeleton3d.csv.gz` (metres), `summary3d.json`,
  `report3d.md`, `calibration.json`, `pose_check.png` and `viewer.html` (rotatable skeleton synced to both videos).
- 3D measures: stance width, CoM height and position between the feet, knee angles, head movement,
  hip/shoulder rotation, and punches from the 3D arm-extension curve (type, hand speed, extension, hip turn, guard).
- Limits: focal lengths are estimated (a few % error in lengths), lens distortion is ignored, joints seen
  by one camera only are left empty, and 30 fps smoothing underestimates peak hand speed.

## What it measures

- **Pose**: YOLO11-L pose (17 COCO keypoints) with ByteTrack. People are told apart by clothing colour
  plus motion continuity. Left/right limb flips (common for the far arm in side views) are repaired
  using temporal continuity.
- **Body scale**: the person's height in pixels is estimated every frame from limb lengths, so values
  are given in body heights (H) and are independent of camera distance. Metres use `--heights`.
- **Centre of mass**: a segmental model using de Leva (1996) segment masses and CoM locations, with
  the glove mass added to the hand.
  - `com_height`: CoM height divided by body height (about 0.56 standing tall, lower = more bent knees)
  - `front_load`: where the CoM sits between the feet (0 = over the rear foot, 1 = over the lead foot)
  - `bos_margin`: distance from the CoM to the edge of the base of support (negative = off balance)
- **Stance and posture**: knee angles, trunk lean, stance length, head position relative to the lead foot.
- **Guard**: whether each wrist is high enough that the glove covers the chin, measured between punches.
- **Punches**: fast arm extensions, classified as jab / cross / lead or rear hook / uppercut and as
  head or body. Each punch has:
  - peak fist speed, extension time and return time, arm extension, elbow angle
  - whether the other hand stayed up, whether the hand returned to the guard
  - wind-up (telegraphing), weight transfer, shoulder and hip turn
  - kinetic chain timing (hip → shoulder → elbow → wrist), overreach, and distance to the target
  - combinations
- **Footwork, head, range**: distance moved, % of time moving, head movement relative to the hips,
  distance to the partner.
- **Footwork and coordination** (`boxer/mechanics.py`, `summary.json → mechanics`):
  - footwork: share of punches thrown from a static base or with a step, steps per minute, vertical bounce,
    movement out or off at an angle after each attack, head off the line after each attack
  - hand–foot timing on step-punches: whether the front foot lands before, with or after the hand
  - order of movements per punch type: how far the hip and shoulder lead the hand, how much the body
    is involved, body travel, hip and shoulder turn, rear-leg drive
  - rhythm: gap between punches inside combinations and its variability, single-punch share, time between attacks
  - foot measures only use frames where both legs are clearly separated. The share is reported as
    `legs_separated_pct`, and percentages are withheld when too few punches are measurable.
- **Coaching**: every item has an area (Footwork, Coordination, Order of movement, Guard, Stance…),
  a priority, a cue and a drill. Items are sorted by priority, and "What's working" lists strengths.
- **Fatigue**: punch speed and rate per minute and per session third.

## Limits (be honest with yourself about these)

- It is 2D, from one camera. Motion towards or away from the camera is foreshortened. Speeds read low
  and hooks or straights can be confused when punching towards the lens. **Film side-on, with the
  whole body in frame and the camera fixed**, for the best numbers.
- 30 fps is coarse for punches (a jab lasts 5–8 frames). Kinetic-chain timings have about 33 ms
  resolution. Filming at 60 fps helps a lot; the iPhone original is 60 fps 4K, and downscaling it to
  1080p60 is a good input.
- The flags are heuristics with default thresholds. Use them to find moments to watch, not as a verdict.
- For a pad holder, the "punches" are mostly pad movements.

## Working with Claude Code (team setup)

Everyone on the team uses Claude Code. The repo ships the shared setup:

| what | where | how to use |
|---|---|---|
| project instructions | `CLAUDE.md` | loaded automatically. Personal notes go in `CLAUDE.local.md` (gitignored) |
| agent team | `.claude/agents/` | `./coach` starts the orchestrator; `./buddy` starts the casual chat buddy |
| skills | `.claude/skills/` | `/analyze-session` for a new video, `/handoff` to share session context |
| permissions + hooks | `.claude/settings.json` | privacy check before Claude commits or pushes |
| shared context | `docs/handoffs/`, `docs/decisions.md` | Chat history is per person, so end meaningful sessions with `/handoff` |

A run folder is plain files, so Claude can read `report.md` / `summary.json`, query `punches.csv` and
`frames_10hz.csv`, and look at clip posters and `people.jpg` to check technique visually.

## Privacy
Videos show real people. Footage, frames, `runs/`, `share/`, names, heights and training logs never go into git:
`.gitignore`, `scripts/privacy_check.sh` and the pre-commit hook enforce this. Publish result pages privately.

## License
AGPL-3.0, because the project depends on Ultralytics YOLO (AGPL-3.0).
