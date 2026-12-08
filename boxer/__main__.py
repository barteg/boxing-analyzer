"""Boxing technique analyser.

  python -m boxer VIDEO [--people 2] [--heights A=1.80,B=1.75] [--names A=Me,B=Coach] ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import mechanics, scenes, extract, identify, kinematics, punches as punch_mod, report, visuals, highlights, page

ROOT = Path(__file__).resolve().parent.parent


def kv(s, cast=str):
    out = {}
    for part in filter(None, (s or "").split(",")):
        k, v = part.split("=")
        out[k.strip()] = cast(v.strip())
    return out


def decide_lead(f, pu, override):
    """Lead hand: user override > clearly separated feet > hand that starts combinations."""
    if override:
        return ("L" if override.lower().startswith("o") else "R"), "given"
    ff = f.front_foot[(f.front_foot_margin > 0.08) & f.front_foot.notna()]
    if len(ff) > 30:
        fl = (ff == "L").mean()
        if fl > 0.7 or fl < 0.3:
            return ("L" if fl > 0.5 else "R"), f"feet ({max(fl, 1 - fl):.0%} of frames)"
    if len(pu) >= 6:
        first = pu.groupby("combo").head(1)
        cl = (first.hand == "L").mean()
        return ("L" if cl >= 0.5 else "R"), f"combo openers ({max(cl, 1 - cl):.0%} with that hand)"
    return "L", "default"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "page":
        return page.main(argv[1:])
    if argv and argv[0] == "sync":
        from . import sync
        return sync.main(argv[1:])
    if argv and argv[0] == "multicam":
        return multicam(argv[1:])
    ap = argparse.ArgumentParser(prog="boxer", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", help="output dir (default: runs/<video name>)")
    ap.add_argument("--people", type=int, default=2, help="number of people to track")
    ap.add_argument("--heights", default="", help="body height in metres per person, e.g. A=1.80,B=1.72 (default 1.75)")
    ap.add_argument("--names", default="", help="rename people, e.g. A=Alex,B=Coach; use C=- to drop a tracked person (e.g. the referee)")
    ap.add_argument("--stance", default="", help="override stance per person, e.g. A=orthodox,B=southpaw")
    ap.add_argument("--model", default=str(ROOT / "models" / "yolo11l-pose.pt"))
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--end", type=float, default=None, help="seconds")
    ap.add_argument("--stride", type=int, default=1, help="analyse every Nth frame")
    ap.add_argument("--punch-threshold", type=float, default=1.2, help="min peak wrist speed relative to hips (body heights/s)")
    ap.add_argument("--sheet-punches", type=int, default=24, help="punches per person in snapshot sheets")
    ap.add_argument("--shadow", action="store_true",
                    help="shadowboxing / no target: don't judge punch range against the partner")
    ap.add_argument("--corrections", action="store_true",
                    help="opt-in: show the correct way on every mistake clip (ghost overlay, cue, side-by-side with your best rep)")
    ap.add_argument("--clips-per-flag", type=int, default=2, help="mistake clips per flag type and person")
    ap.add_argument("--no-clips", action="store_true", help="skip highlight clips")
    ap.add_argument("--no-page", action="store_true", help="skip building the publishable page folder")
    ap.add_argument("--title", default=None, help="session title for the page")
    ap.add_argument("--no-video", action="store_true", help="skip annotated video")
    ap.add_argument("--redo", action="store_true", help="re-run pose estimation even if cached")
    a = ap.parse_args(argv)

    video = Path(a.video).resolve()
    out = Path(a.out) if a.out else ROOT / "runs" / video.stem
    out.mkdir(parents=True, exist_ok=True)
    poses = out / "poses.npz"
    params = dict(video=str(video), start=a.start, end=a.end, stride=a.stride, imgsz=a.imgsz, model=a.model)
    pfile = out / "poses_params.json"
    if a.redo or not poses.exists() or not pfile.exists() or json.loads(pfile.read_text()) != params:
        print(f"[1/6] pose estimation on {video.name}", file=sys.stderr)
        extract.extract(video, poses, model=a.model, imgsz=a.imgsz, start=a.start, end=a.end, stride=a.stride)
        pfile.write_text(json.dumps(params))
    else:
        print("[1/6] using cached poses", file=sys.stderr)
    D = dict(np.load(poses, allow_pickle=False))
    fps_v, stride = float(D["fps"]), int(D["stride"])
    fps = fps_v / stride
    t = D["frame_idx"] / fps_v

    cuts = scenes.detect_cuts(video, D["frame_idx"], cache=out / "cuts.json")
    if cuts.sum():
        print(f"    {int(cuts.sum())} camera cuts: each shot is analysed separately", file=sys.stderr)
    print("[2/6] identifying people", file=sys.stderr)
    people = identify.assign(D, a.people, cuts=cuts)
    names, heights, stances = kv(a.names), kv(a.heights, float), kv(a.stance)
    # name a tracked person "-" to drop them after identification (e.g. the referee: tracking him
    # keeps him from being confused with a boxer, but he needs no report)
    people = [p for p in people if names.get(p["label"]) != "-"]
    for p in people:
        p["name"] = names.get(p["label"], p["label"])
        p["height"] = heights.get(p["label"], heights.get(p["name"], 1.75))
        p["prep"] = kinematics.prep(p["K"], fps, cuts)

    print("[3/6] kinematics, centre of mass, punches", file=sys.stderr)
    frames, plist, fb = [], [], {}
    for i, p in enumerate(people):
        opp = None
        if len(people) > 1:  # nearest other person = partner
            others = [q for j, q in enumerate(people) if j != i]
            opp = max(others, key=lambda q: q["n"])["prep"]
        f = kinematics.features(p["prep"], opp, t, fps, p["height"], "L")
        pu = punch_mod.detect(p["prep"], f, opp, fps, p["height"], thr=a.punch_threshold, range_flags=not a.shadow)
        lead, src = decide_lead(f, pu, stances.get(p["label"], stances.get(p["name"])))
        p["stance"], p["stance_source"] = ("orthodox" if lead == "L" else "southpaw"), src
        print(f"    {p['name']}: {p['stance']} (from {src})", file=sys.stderr)
        if lead != "L":
            f = kinematics.features(p["prep"], opp, t, fps, p["height"], lead)
            pu = punch_mod.detect(p["prep"], f, opp, fps, p["height"], thr=a.punch_threshold, range_flags=not a.shadow)
        f.insert(0, "person", p["name"])
        fb[p["name"]] = f
        frames.append(f)
        if len(pu):
            pu["person"] = p["name"]
            plist.append(pu)
    frames = pd.concat(frames, ignore_index=True)
    punches = pd.concat(plist, ignore_index=True) if plist else pd.DataFrame(
        columns=["person", "t", "name", "type", "flags", "speed"])

    frames.round(4).to_csv(out / "frames.csv.gz", index=False)
    step = max(1, int(round(fps / 10)))
    frames[frames.groupby("person").cumcount() % step == 0].round(3).to_csv(out / "frames_10hz.csv", index=False)
    punches.round(3).to_csv(out / "punches.csv", index=False)

    print("[4/6] snapshot sheets", file=sys.stderr)
    meta = dict(video=video.name, fps=fps, fps_video=fps_v, stride=stride, W=int(D["W"]), H=int(D["H"]),
                frame_idx=D["frame_idx"], start=float(t[0]), end=float(t[-1]),
                heights={p["name"]: p["height"] for p in people})
    visuals.people_sheet(video, out / "people.jpg", meta, people)
    sheets = {}
    for i, p in enumerate(people):
        pu = punches[punches.person == p["name"]].reset_index(drop=True) if len(punches) else punches
        sheets[p["name"]] = visuals.punch_sheets(video, out, meta, p, i, fb[p["name"]], pu, max_n=a.sheet_punches)

    print("[5/6] report", file=sys.stderr)
    summaries = []
    for p in people:
        pu = punches[punches.person == p["name"]] if len(punches) else punches
        mech = mechanics.analyze(p["prep"], fb[p["name"]], pu.reset_index(drop=True), fps) if len(pu) else None
        sm = report.summarize(p["name"], fb[p["name"]], pu, fps, len(people) > 1, mech)
        sm.setdefault("stance", {}).update(stance=p["stance"], stance_source=p["stance_source"])
        summaries.append(sm)
    jmeta = {k: v for k, v in meta.items() if k != "frame_idx"}
    (out / "summary.json").write_text(json.dumps(dict(meta=jmeta, people=summaries), indent=1, ensure_ascii=False, default=str))
    report.write_markdown(out / "report.md", meta, summaries, punches, "people.jpg", sheets)
    report.write_html(out / "report.html", meta, frames, punches, summaries)

    if not a.no_video:
        print("[6/8] rendering annotated video", file=sys.stderr)
        visuals.render_video(video, out / "annotated.mp4", meta, people, fb, punches)
    if not a.no_clips:
        print(f"[7/8] highlight clips{' + corrections' if a.corrections else ''}", file=sys.stderr)
        clips = highlights.make(video, out, meta, people, fb, punches, corrections=a.corrections,
                                per_flag=a.clips_per_flag)
        print(f"    {len(clips)} clips", file=sys.stderr)
    if not a.no_page:
        print("[8/8] building page folder", file=sys.stderr)
        page.build([f"{out}={a.title or video.stem}"], out / "page", a.title or "Boxing analysis")
    print(f"done -> {out}", file=sys.stderr)


def multicam(argv):
    """Two recordings of one session from different angles -> synced copies, 2D analysis of each, 3D skeleton."""
    from . import sync, multiview
    ap = argparse.ArgumentParser(prog="boxer multicam", description=multicam.__doc__ + """

  ./analyze multicam CAM_A CAM_B --name NAME [--height 1.75] [--people 1] [--shadow ...]

Any option not listed here is passed to the 2D analysis of each camera (e.g. --shadow, --names, --heights).
Outputs in runs/NAME/: sync/ (a.mp4, b.mp4, side_by_side.mp4, sync.json), cam_a/ and cam_b/ (the usual
2D run), 3d/ (skeleton3d.csv.gz, summary3d.json, report3d.md, viewer.html), page/ (2D page folder).""",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cam_a")
    ap.add_argument("cam_b")
    ap.add_argument("--name", help="run name (default: <A stem>+<B stem>)")
    ap.add_argument("--height", type=float, default=1.75, help="height of the tracked person in metres (3D scale)")
    ap.add_argument("--people", type=int, default=1, help="people to track in each view")
    ap.add_argument("--person", default="A,A", help="which tracked label is the athlete in cam A,cam B (see people.jpg)")
    ap.add_argument("--stance", default=None, choices=["orthodox", "southpaw"], help="override stance for 3D")
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate of the synced copies")
    ap.add_argument("--offset", type=float, help="known sync offset: B time = A time + OFFSET s")
    ap.add_argument("--no-2d", action="store_true", help="only pose estimation per camera, skip 2D reports/clips")
    ap.add_argument("--title", default=None)
    a, rest = ap.parse_known_args(argv)
    ca, cb = Path(a.cam_a).resolve(), Path(a.cam_b).resolve()
    out = ROOT / "runs" / (a.name or f"{ca.stem[:20]}+{cb.stem[:20]}")
    log = lambda s: print(s, file=sys.stderr)  # noqa: E731
    log("[multicam 1/3] syncing the recordings")
    sync.run(ca, cb, out / "sync", fps=a.fps, offset=a.offset, log=log)
    for X in "ab":
        clip, run_dir = out / "sync" / f"{X}.mp4", out / f"cam_{X}"
        log(f"[multicam 2/3] camera {X.upper()}: {'pose estimation' if a.no_2d else '2D analysis'}")
        if a.no_2d:
            run_dir.mkdir(parents=True, exist_ok=True)
            if not (run_dir / "poses.npz").exists():
                extract.extract(clip, run_dir / "poses.npz", model=str(ROOT / "models" / "yolo11l-pose.pt"))
        else:
            main([str(clip), "--out", str(run_dir), "--people", str(a.people), "--no-page", *rest])
    log("[multicam 3/3] calibration, triangulation, 3D metrics")
    pa, pb = (a.person.split(",") + ["A"])[:2]
    S, punches = multiview.run(out / "cam_a" / "poses.npz", out / "cam_b" / "poses.npz", out / "3d",
                               height_m=a.height, n_people=a.people, person=(pa.strip(), pb.strip()),
                               stance=a.stance, log=log, video_a="../sync/a.mp4", video_b="../sync/b.mp4")
    log(f"    3D: {S['punches']} punches, stance {S['stance']}, stance width {S['stance_width_m']} m")
    if not a.no_2d:
        page.build([f"{out / 'cam_a'}=Camera A", f"{out / 'cam_b'}=Camera B"], out / "page",
                   a.title or "Boxing analysis (two cameras)")
    log(f"done -> {out}  (open 3d/viewer.html)")


if __name__ == "__main__":
    main()
