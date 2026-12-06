"""Stage 7: cropped highlight clips (fastest punches, combos, mistakes) with slow-motion replay.

With corrections=True (opt-in) every mistake clip also gets a green "ghost" showing the correction,
a coaching cue, and a side-by-side clip against the person's own best clean rep of the same punch.
"""
import json
import subprocess
import textwrap
import cv2
import numpy as np
from .skeleton import *  # noqa: F401,F403
from .visuals import draw_person, _Row
from .punches import FLAG_TEXT

GHOST = (90, 255, 120)
SLOW = 3            # slow-motion factor (each frame repeated)
CLIP_H = 540        # output clip height (px)

CUES = {
    "other_hand_dropped": "Keep the non-punching glove glued to your cheek the whole time.",
    "no_return_to_guard": "Bring the punching hand straight back to your chin.",
    "slow_return": "Come back as fast as you go out. The return is part of the punch.",
    "hand_left_out": "Don't leave the arm hanging out. Snap it back right away.",
    "telegraph": "Launch straight from the guard, with no pull-back or dip first.",
    "overreach": "Keep your head over your front knee. Step in instead of leaning.",
    "chain_order": "Start from the ground: back foot, then hips, then shoulder, then arm.",
    "arm_only": "Drive off the back foot and turn your hips and shoulders through the punch.",
    "out_of_range": "Close the distance first (step), then punch. This one fell short.",
}
FLAG_ORDER = ["other_hand_dropped", "overreach", "telegraph", "no_return_to_guard", "hand_left_out",
              "slow_return", "arm_only", "chain_order", "out_of_range"]
# how to rank examples of each flag (column, ascending?)
SEVERITY = {"other_hand_dropped": ("other_guard", True), "overreach": ("head_over_lead", False),
            "telegraph": ("windup_back", False), "no_return_to_guard": ("speed", False),
            "hand_left_out": ("speed", False), "slow_return": ("return_time", False),
            "arm_only": ("speed", False), "chain_order": ("speed", False),
            "out_of_range": ("contact_dist", False)}


def _flags(p):
    return [x for x in str(p["flags"] if p["flags"] == p["flags"] else "").split(",") if x]


def ts(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def select(pu, n_fast=3, n_combo=2, n_flag=2):
    items = []
    if not len(pu):
        return items
    for i, p in pu.nlargest(n_fast, "speed").iterrows():
        items.append(dict(kind="fastest", idx=[i], flag=None,
                          title=f"Fastest: {p['name']} {p.speed:.1f} m/s"))
    groups = [g for _, g in pu.groupby("combo") if len(g) >= 3]
    groups.sort(key=lambda g: (-len(g), -g.speed.mean()))
    for g in groups[:n_combo]:
        items.append(dict(kind="combo", idx=list(g.index), flag=None,
                          title=f"{len(g)}-punch combo: " + ", ".join(g["name"])))
    used = set()
    for fl in FLAG_ORDER:
        cand = pu[pu.apply(lambda p: fl in _flags(p), axis=1)]
        if not len(cand):
            continue
        col, asc = SEVERITY[fl]
        cand = cand.sort_values(col, ascending=asc)
        n = 0
        for i, p in cand.iterrows():
            if i in used or n >= n_flag:
                continue
            used.add(i)
            n += 1
            items.append(dict(kind="mistake", idx=[i], flag=fl,
                              title=f"{FLAG_TEXT[fl].capitalize()} ({p['name']})"))
    return items


def best_clean(pu, name, exclude):
    c = pu[(pu["name"] == name) & (pu["flags"].fillna("") == "") & (~pu.index.isin(exclude))]
    if not len(c):
        return None
    return c.speed.idxmax()


# ---------------------------------------------------------------- drawing helpers
def _dashed(img, p, q, col, th=2, seg=10):
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = np.linalg.norm(q - p)
    n = max(2, int(L / seg))
    for i in range(0, n, 2):
        a = p + (q - p) * i / n
        b = p + (q - p) * min(i + 1, n) / n
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), col, th, cv2.LINE_AA)


def _txt(img, s, org, scale, col, th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def _guard_target(P, row, Y, lead):
    s, H = row.face, row.H_px
    nose, sho = P[NOSE], (P[LSHO] + P[RSHO]) / 2
    if np.isnan(nose).any() or np.isnan(sho).any() or s != s:
        return None
    chin = np.array([nose[0], nose[1] + 0.4 * (sho[1] - nose[1])])
    S = SIDE[Y]
    w = chin + [s * (0.07 if lead else 0.0) * H, 0.04 * H]
    e = np.array([w[0] - s * 0.03 * H, P[S["sho"], 1] + 0.15 * H])
    return P[S["sho"]], e, w


def ghost_guard(img, P, row, Y, lead, k, label):
    g = _guard_target(P, row, Y, lead)
    if g is None or np.isnan(g[0]).any():
        return
    sh, e, w = [x * k for x in g]
    _dashed(img, sh, e, GHOST, 3)
    _dashed(img, e, w, GHOST, 3)
    cv2.circle(img, tuple(w.astype(int)), int(7 * k), GHOST, 2, cv2.LINE_AA)
    actual = P[SIDE[Y]["wri"]] * k
    if not np.isnan(actual).any() and np.linalg.norm(actual - w) > 0.05 * row.H_px * k:
        cv2.arrowedLine(img, tuple(actual.astype(int)), tuple(w.astype(int)), GHOST, 2, cv2.LINE_AA, tipLength=0.15)
    _txt(img, label, (int(w[0] + 10 * k), int(w[1])), 0.4 * k, GHOST)


def ghost_head(img, P, row, k):
    s, H = row.face, row.H_px
    ears = np.nanmean(np.stack([P[LEAR], P[REAR]]), 0)
    head = np.where(np.isnan(ears), P[NOSE], ears)
    kn = P[LKNE] if row.front_foot == "L" else P[RKNE]
    hip, sho = (P[LHIP] + P[RHIP]) / 2, (P[LSHO] + P[RSHO]) / 2
    if any(np.isnan(x).any() for x in (head, kn, hip, sho)):
        return
    excess = (head[0] - kn[0]) * s
    if excess <= 0:
        return
    shift = np.array([-s * excess, 0])
    _dashed(img, hip * k, (sho + shift) * k, GHOST, 3)
    cv2.circle(img, tuple(((head + shift) * k).astype(int)), int(0.05 * H * k), GHOST, 2, cv2.LINE_AA)
    cv2.arrowedLine(img, tuple((head * k).astype(int)), tuple(((head + shift) * k).astype(int)), GHOST, 2,
                    cv2.LINE_AA, tipLength=0.2)
    _dashed(img, (kn[0] * k, (head[1] - 0.05 * H) * k), (kn[0] * k, kn[1] * k), GHOST, 1)
    _txt(img, "head over front knee", (int((head[0] + shift[0]) * k - 60 * k), int((head[1] - 0.09 * H) * k)),
         0.4 * k, GHOST)


def ghost_line(img, a, b, k, label):
    if np.isnan(a).any() or np.isnan(b).any():
        return
    _dashed(img, a * k, b * k, GHOST, 3)
    cv2.circle(img, tuple((b * k).astype(int)), int(5 * k), GHOST, -1, cv2.LINE_AA)
    _txt(img, label, (int(a[0] * k), int(a[1] * k + 24 * k)), 0.4 * k, GHOST)


def ghost_hips(img, P, row, k):
    s, H = row.face, row.H_px
    hip = (P[LHIP] + P[RHIP]) / 2
    if np.isnan(hip).any():
        return
    c = tuple((hip * k).astype(int))
    ax = (int(0.09 * H * k), int(0.035 * H * k))
    a0, a1 = (200, 340) if s > 0 else (-160, -20)
    cv2.ellipse(img, c, ax, 0, a0, a1, GHOST, 2, cv2.LINE_AA)
    end = (c[0] + int(s * ax[0] * 0.95), c[1] + int(ax[1] * 0.3))
    cv2.arrowedLine(img, (end[0] - int(s * 8 * k), end[1] + int(4 * k)), end, GHOST, 2, cv2.LINE_AA, tipLength=0.8)
    ra = P[RANK] if row.front_foot == "L" else P[LANK]
    if not np.isnan(ra).any():
        p0 = ra * k
        cv2.arrowedLine(img, tuple(p0.astype(int)), tuple((p0 + [s * 0.08 * H * k, -0.03 * H * k]).astype(int)),
                        GHOST, 2, cv2.LINE_AA, tipLength=0.3)
    _txt(img, "push + turn hips first", (c[0] - int(70 * k), c[1] + int(0.08 * H * k)), 0.4 * k, GHOST)


def draw_correction(img, flag, P, row, punch, i, k, opp_P, trail):
    X, lead = punch.hand, bool(punch.lead)
    O = OTHER[X]
    if flag == "other_hand_dropped" and punch.i_onset <= i <= punch.i_end:
        ghost_guard(img, P, row, O, not lead, k, "keep this hand here")
    elif flag in ("no_return_to_guard", "hand_left_out", "slow_return") and i >= punch.i_ext:
        ghost_guard(img, P, row, X, lead, k, "snap back here")
    elif flag == "overreach" and i >= punch.i_ext - 2:
        ghost_head(img, P, row, k)
    elif flag == "telegraph":
        if trail:
            pts = (np.array(trail) * k).astype(int)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (70, 70, 255), 2, cv2.LINE_AA)
        if i >= punch.i_onset and punch.get("_guard_xy") is not None:
            ghost_line(img, punch["_guard_xy"], punch["_ext_xy"], k, "straight from guard")
    elif flag in ("chain_order", "arm_only") and punch.i_onset - 5 <= i <= punch.i_ext:
        ghost_hips(img, P, row, k)
    elif flag == "out_of_range" and i >= punch.i_ext and opp_P is not None:
        w, e = P[SIDE[X]["wri"]], P[SIDE[X]["elb"]]
        fist = w + 0.25 * (w - e)
        tp = opp_P[[NOSE, LSHO, RSHO, LWRI, RWRI]]
        d = np.linalg.norm(tp - fist, axis=1)
        if not np.isnan(d).all():
            j = int(np.nanargmin(d))
            cm = d[j] * row.m_per_px * 100
            _dashed(img, fist * k, tp[j] * k, (70, 70, 255), 2)
            _txt(img, f"{cm:.0f} cm short: step in", (int(fist[0] * k), int(fist[1] * k - 14 * k)), 0.45 * k, GHOST)


# ---------------------------------------------------------------- rendering
class Clipper:
    def __init__(self, video, meta, people, frames_by, punches, out_dir):
        self.video, self.meta, self.people = video, meta, people
        self.rows = {p["name"]: frames_by[p["name"]].to_dict("records") for p in people}
        self.punches, self.out = punches, out_dir
        self.cap = cv2.VideoCapture(str(video))
        self.k = 2.0 if min(meta["W"], meta["H"]) < 600 else 1.0

    def _read(self, i0, i1):
        fidx, stride = self.meta["frame_idx"], self.meta["stride"]
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx[i0]))
        out = []
        for f in range(int(fidx[i0]), int(fidx[i1]) + 1):
            ok, img = self.cap.read()
            if not ok:
                break
            if (f - fidx[0]) % stride == 0:
                out.append(img)
        return out

    def _crop_box(self, person, i0, i1, partner=None):
        B = person["box"][i0:i1 + 1]
        if partner is not None:
            B = np.vstack([B, partner["box"][i0:i1 + 1]])
        if np.isnan(B).all():
            return None
        x1, y1 = np.nanmin(B[:, 0]), np.nanmin(B[:, 1])
        x2, y2 = np.nanmax(B[:, 2]), np.nanmax(B[:, 3])
        mx, my = 0.15 * (x2 - x1) + 10, 0.06 * (y2 - y1) + 6
        W, H = self.meta["W"], self.meta["H"]
        return (int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(W, x2 + mx)), int(min(H, y2 + my)))

    def render_seq(self, pi, person, punches, i0, i1, box, flag=None, corrections=False, opp=None, header=""):
        """Returns list of (frame_bgr) at CLIP_H height: normal speed then slow-mo of the action."""
        k = self.k
        imgs = self._read(i0, i1)
        x1, y1, x2, y2 = [int(v * k) for v in box]
        rows = self.rows[person["name"]]
        P_all = person["prep"]["P"]
        opp_P_all = opp["prep"]["P"] if opp is not None else None
        p_main = _Row(punches.iloc[0].to_dict())
        # telegraph: precompute guard position at onset & fist at extension, and wrist trail
        if corrections and flag == "telegraph":
            g = _guard_target(P_all[int(p_main.i_onset)], _Row(rows[int(p_main.i_onset)]), p_main.hand, bool(p_main.lead))
            p_main["_guard_xy"] = None if g is None else g[2]
            p_main["_ext_xy"] = P_all[int(p_main.i_ext), SIDE[p_main.hand]["wri"]]
        frames, trail = [], []
        for j, img in enumerate(imgs):
            i = i0 + j
            big = cv2.resize(img, None, fx=k, fy=k) if k != 1 else img.copy()
            cur = None
            for _, p in punches.iterrows():
                if p.i_onset <= i <= p.i_end + 8:
                    cur = p
            row = _Row(rows[i])
            draw_person(big, P_all[i], row, PERSON_COLORS[pi % 4], k, person["name"], cur)
            if corrections and flag:
                if flag == "telegraph" and p_main.i_onset - 8 <= i <= p_main.i_ext:
                    w = P_all[i, SIDE[p_main.hand]["wri"]]
                    if not np.isnan(w).any():
                        trail.append(w.copy())
                draw_correction(big, flag, P_all[i], row, p_main, i, k,
                                opp_P_all[i] if opp_P_all is not None else None, trail)
            c = big[y1:y2, x1:x2]
            c = cv2.resize(c, (int(CLIP_H * c.shape[1] / c.shape[0]) // 2 * 2, CLIP_H))
            frames.append(c)
        # assemble: normal speed, then slow-mo of the action window
        fps = self.meta["fps"]
        a = max(0, int(punches.i_onset.min()) - i0 - int(0.15 * fps))
        b = min(len(frames), int(punches.i_end.max()) - i0 + int(0.2 * fps))
        out = []
        for f in frames:
            g = f.copy()
            _txt(g, header, (8, 24), 0.6, (255, 255, 255), 1)
            out.append(g)
        cue = CUES.get(flag) if corrections and flag else None
        for f in frames[a:b]:
            g = f.copy()
            _txt(g, header, (8, 24), 0.6, (255, 255, 255), 1)
            _txt(g, f"SLOW-MO 1/{SLOW}", (8, 50), 0.55, (120, 220, 255), 1)
            if cue:
                self._cue(g, cue)
            out += [g] * SLOW
        return out, frames[a:b]

    @staticmethod
    def _cue(img, cue):
        lines = textwrap.wrap(cue, max(18, int(img.shape[1] / 11)))
        h = 24 * len(lines) + 12
        ov = img.copy()
        cv2.rectangle(ov, (0, img.shape[0] - h), (img.shape[1], img.shape[0]), (20, 60, 20), -1)
        cv2.addWeighted(ov, 0.75, img, 0.25, 0, img)
        for n, ln in enumerate(lines):
            cv2.putText(img, ln, (10, img.shape[0] - h + 26 + 24 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        GHOST, 1, cv2.LINE_AA)

    def write(self, frames, path, fps):
        h, w = frames[0].shape[:2]
        w2 = max(f.shape[1] for f in frames)
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w2}x{h}",
               "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            if f.shape[1] != w2:
                f = cv2.copyMakeBorder(f, 0, 0, 0, w2 - f.shape[1], cv2.BORDER_CONSTANT)
            pr.stdin.write(f.tobytes())
        pr.stdin.close()
        pr.wait()


def make(video, out_dir, meta, people, frames_by, punches, corrections=False, per_flag=2):
    cdir = out_dir / "clips"
    cdir.mkdir(exist_ok=True)
    for old in cdir.glob("*"):
        old.unlink()
    C = Clipper(video, meta, people, frames_by, punches, cdir)
    fps = meta["fps"]
    index = []
    for pi, person in enumerate(people):
        nm = person["name"]
        pu = punches[punches.person == nm] if len(punches) else punches
        if not len(pu):
            continue
        partner = max([q for q in people if q is not person], key=lambda q: q["n"], default=None)
        items = select(pu, n_flag=per_flag)
        for n, it in enumerate(items):
            sel = pu.loc[it["idx"]].sort_values("t")
            i0 = max(0, int(sel.i_onset.min()) - int(0.8 * fps))
            i1 = min(len(meta["frame_idx"]) - 1, int(sel.i_end.max()) + int(0.8 * fps))
            box = C._crop_box(person, i0, i1, partner if it["flag"] == "out_of_range" else None)
            if box is None:
                continue
            t0 = float(sel.t_onset.min())
            header = f"{nm}  {ts(t0)}  {sel.iloc[0]['name'].upper() if len(sel) == 1 else 'COMBO'}  {sel.speed.max():.1f} m/s"
            frames, slow = C.render_seq(pi, person, sel, i0, i1, box, it["flag"], corrections, partner, header)
            if not frames:
                continue
            base = f"{person['label']}_{n:02d}_{it['kind']}{'_' + it['flag'] if it['flag'] else ''}"
            C.write(frames, cdir / f"{base}.mp4", fps)
            pidx = len(slow) // 2
            cv2.imwrite(str(cdir / f"{base}.jpg"), slow[min(pidx, len(slow) - 1)] if slow else frames[0],
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
            entry = dict(person=nm, kind=it["kind"], flag=it["flag"], title=it["title"], t=round(t0, 2),
                         punches=[dict(t=round(float(r.t), 2), name=r["name"], speed=round(float(r.speed), 2),
                                       flags=r["flags"] if r["flags"] == r["flags"] else "") for _, r in sel.iterrows()],
                         file=f"clips/{base}.mp4", poster=f"clips/{base}.jpg",
                         explain=FLAG_TEXT.get(it["flag"]) if it["flag"] else None,
                         cue=CUES.get(it["flag"]) if (corrections and it["flag"]) else None)
            # side-by-side with the person's own best clean rep of the same punch
            if corrections and it["kind"] == "mistake":
                p = sel.iloc[0]
                j = best_clean(pu, p["name"], it["idx"])
                if j is not None:
                    q = pu.loc[[j]]
                    qi0 = max(0, int(q.i_onset.iloc[0]) - int(0.3 * fps))
                    qi1 = min(len(meta["frame_idx"]) - 1, int(q.i_end.iloc[0]) + int(0.4 * fps))
                    qbox = C._crop_box(person, qi0, qi1)
                    _, good = C.render_seq(pi, person, q, qi0, qi1, qbox, header="")
                    if good and slow:
                        L = max(len(slow), len(good))
                        pad = lambda s: s + [s[-1]] * (L - len(s))
                        A, B = pad(slow), pad(good)
                        comp = []
                        for fa, fb in zip(A, B):
                            fa, fb = fa.copy(), fb.copy()
                            _txt(fa, "THIS REP", (8, 24), 0.6, (90, 90, 255), 2)
                            _txt(fb, f"YOUR BEST CLEAN {p['name'].upper()} ({ts(float(q.t.iloc[0]))})", (8, 24), 0.5, GHOST, 1)
                            g = np.hstack([fa, np.full((CLIP_H, 6, 3), 30, np.uint8), fb])
                            Clipper._cue(g, CUES[it["flag"]])
                            comp += [g] * SLOW
                        C.write(comp, cdir / f"{base}_compare.mp4", fps)
                        cv2.imwrite(str(cdir / f"{base}_compare.jpg"), comp[len(comp) // 2], [cv2.IMWRITE_JPEG_QUALITY, 80])
                        entry["compare"] = f"clips/{base}_compare.mp4"
                        entry["compare_poster"] = f"clips/{base}_compare.jpg"
                        entry["model_t"] = round(float(q.t.iloc[0]), 2)
            index.append(entry)
    (cdir / "clips.json").write_text(json.dumps(dict(corrections=corrections, clips=index), indent=1))
    return index
