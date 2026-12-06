# footwork-coordination
**Author:** barteg (with Claude) · **Branch:** feat/footwork-coordination · **Date:** 2026-12-06

## Goal
The coaching tips were generic and dominated by guard/hands. Add footwork, hand–foot coordination and
order-of-movement analysis, and rank all tips by priority with a cue and a drill.

## What changed
- New `boxer/mechanics.py`: `analyze(prep, frames, punches, fps)` and `notes(M)` → (items, strengths).
- `report.coaching()` merges mechanics items with the guard/technique rules into one priority-ordered list
  (area, severity, text, cue, drill). `summary.json` gains `mechanics`, `coaching` and `strengths`.
- Page: "What to work on" shows area tags, cue and drill, plus a "What's working" list. The key figure "head moves"
  is replaced by "attacks followed by a step out".

## Decisions and why
- Body motion uses the **hip centre**, not the CoM, because the CoM moves with the punching arm.
- Foot measures are gated on frames where both legs are visibly separated (ankle x-gap > 0.08 H, knee gap > 0.04 H).
  On side-on footage the pose model often draws both legs on the same leg. That's the source of the old
  "feet swap 12×/min" note, which has been removed.
- `punches_with_step_pct` is withheld below 50% measurability: legs separate mostly *while* stepping,
  so a low-measurability sample is biased towards "always steps" (it showed 100% on the test clip).
- Dropped two metrics that turned out to be artefacts: balance-recovery time (always 0, because the hips are already
  still at extension) and body-before-hand lead time (stuck at the window edge).
- Rear-leg drive is low priority and flagged "needs a 45° camera" (front/back leg labels are unreliable side-on).

## Evidence (60 s test clip and two full sessions, aggregate)
- Pads, athlete: hooks have hips moving *with* the hand (0 ms) and 63% of the cross's hip turn → arm-hook note.
  Crosses: hips lead by about 67 ms (strength). Hand–foot timing split 33/30/37 (foot first / together / hand first) → inconsistency note.
- Shadowboxing: different profile (hooks fine at n=6, slow chaining at 567 ms), so the rules aren't one-size-fits-all.
- **Not yet verified on frames.** Needs a qa-reviewer pass on: arm hooks (pads), move-after-attack detection, hand–foot timing.

## Gotchas
- Thresholds (MOVE_V, STEP_V, STEP_DX, HEAD_DX) are first guesses at 30 fps, and still need calibrating against labelled clips.
- Chain timings come from peak segment speeds, quantised to 33 ms. Only medians over at least about 20 punches mean anything.

## Next steps
1. qa-reviewer: check 10 hooks and 10 "stayed after attack" cases visually, and report precision.
2. Add clips for footwork findings (e.g. "arm hook" and "stayed in place" examples) to the clip wall.
3. Film at 60 fps from 45° with the feet in frame, and re-check stance width, pivots and leg drive.
