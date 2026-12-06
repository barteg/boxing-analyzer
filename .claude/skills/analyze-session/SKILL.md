---
name: analyze-session
description: Analyse a new boxing training video end to end (pose → who's who → metrics → clips → coaching notes), using athletes.local.yaml for names and heights. Use when the user gives a new video or says "analyse this session".
---

# Analyse a training session

1. Read `athletes.local.yaml` (if it's missing, copy `athletes.example.yaml` and ask the user to fill it in).
   Ask what kind of session it is (pads / shadowboxing / sparring / bag) if that's unclear.
2. Identity pass (pose estimation is cached for later passes):
   `./analyze VIDEO --out runs/<date>-<type> --no-video --no-clips --no-page [--shadow]`
   For long videos, run it in the background (about 1 min of compute per minute of video on a 4 GB GPU).
3. Open `runs/<name>/people.jpg` and match labels A/B to the athletes by appearance. If it's unclear, show the user.
4. Full pass: `./analyze VIDEO --out runs/<name> --names A=..,B=.. --heights A=..,B=.. [--corrections] [--shadow] --title "..."`.
   Add `--corrections` only for athletes with `corrections: true`.
5. Read `runs/<name>/report.md` and `summary.json`. Report, per person:
   - footwork and coordination first: stance width/length, weight transfer when punching, stepping with punches,
     kinetic-chain order (legs → hips → shoulders → hand), recovery to stance
   - then guard, punch mix, speed and fatigue
   - each item with numbers plus clip names, flagging anything that is a known pipeline weakness
6. Optional: append to the local training log `sessions/` and compare with the previous session.
7. Never publish or send results unless asked. If asked, publish private only and leave out `punches_*.jpg`.
