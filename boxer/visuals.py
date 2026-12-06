"""Stage 6: annotated video, identification thumbnails and punch snapshot sheets."""
import subprocess
import cv2
import numpy as np
from .skeleton import *  # noqa: F401,F403


def _pt(p, k):
    return None if p is None or np.isnan(p).any() else (int(p[0] * k), int(p[1] * k))


def draw_person(img, P, row, color, k, label, punch=None):
    """P: (17,2) smoothed keypoints, row: frame features (pandas row), k: draw scale."""
    th = max(1, int(round(2 * k / 2)))
    for a, b in EDGES:
        pa, pb = _pt(P[a], k), _pt(P[b], k)
        if pa and pb:
            cv2.line(img, pa, pb, color, th + 1, cv2.LINE_AA)
    for j in range(5, 17):
        p = _pt(P[j], k)
        if p:
            cv2.circle(img, p, th + 1, (255, 255, 255), -1, cv2.LINE_AA)
    # guard indicators on wrists
    for X in "LR":
        p = _pt(P[SIDE[X]["wri"]], k)
        g = row.get(f"guard_{X}")
        if p and g == g:
            cv2.circle(img, p, 5 * th, (60, 220, 60) if g > 0.5 else (60, 60, 230), th, cv2.LINE_AA)
    # centre of mass + plumb line + base of support
    if row.com_x == row.com_x and row.floor_y == row.floor_y:
        c = (int(row.com_x * k), int(row.com_y * k))
        fy = int(row.floor_y * k)
        inside = row.bos_margin >= 0 if row.bos_margin == row.bos_margin else True
        bcol = (60, 220, 60) if inside else (60, 60, 230)
        la, ra = (P[LANK], P[RANK]) if row.lead_side == "L" else (P[RANK], P[LANK])
        if not (np.isnan(la).any() or np.isnan(ra).any()):
            s, H = row.face, row.H_px
            x1, x2 = int((ra[0] - s * 0.04 * H) * k), int((la[0] + s * 0.11 * H) * k)
            cv2.line(img, (x1, fy), (x2, fy), bcol, 3 * th, cv2.LINE_AA)
        cv2.line(img, c, (c[0], fy), (230, 230, 230), 1, cv2.LINE_AA)
        cv2.circle(img, c, 6 * th, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, c, 4 * th, (0, 255, 255), -1, cv2.LINE_AA)
    head = _pt(P[NOSE], k)
    if head:
        txt = label
        if row.front_load == row.front_load:
            txt += f"  load {row.front_load * 100:.0f}%"
        cv2.putText(img, txt, (head[0] - 30, head[1] - int(40 * k / 2)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45 * k, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, txt, (head[0] - 30, head[1] - int(40 * k / 2)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45 * k, color, 1 + (k > 1.5), cv2.LINE_AA)
    if punch is not None:
        w = _pt(P[SIDE[punch.hand]["wri"]], k)
        if w:
            col = PUNCH_COLORS.get(punch.type, (255, 255, 255))
            txt = f"{punch['name'].upper()} {punch.speed:.1f}m/s"
            cv2.putText(img, txt, (w[0] - 40, w[1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, txt, (w[0] - 40, w[1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, col, 1 + (k > 1.5), cv2.LINE_AA)
            if punch["flags"]:
                cv2.putText(img, punch["flags"].replace(",", " "), (w[0] - 40, w[1] + 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.35 * k, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, punch["flags"].replace(",", " "), (w[0] - 40, w[1] + 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.35 * k, (120, 200, 255), 1, cv2.LINE_AA)


def render_video(video, out, meta, people, frames_by, punches, scale=None):
    fps, stride = meta["fps_video"], meta["stride"]
    fidx = meta["frame_idx"]
    cap = cv2.VideoCapture(str(video))
    W, H = meta["W"], meta["H"]
    k = scale or max(1.0, 720 / min(W, H))
    ow, oh = int(W * k) // 2 * 2, int(H * k) // 2 * 2
    f0, f1 = fidx[0], fidx[-1] + 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}",
           "-r", f"{fps}", "-i", "-", "-ss", f"{f0 / fps}", "-t", f"{(f1 - f0) / fps}", "-i", str(video),
           "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    active = {p["label"]: punches[punches.person == p["name"]] if len(punches) else punches for p in people}
    rows = {p["name"]: frames_by[p["name"]].to_dict("records") for p in people}
    for f in range(f0, f1):
        ok, img = cap.read()
        if not ok:
            break
        i = min(len(fidx) - 1, (f - f0) // stride)
        img = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_LINEAR)
        t = f / fps
        for pi, p in enumerate(people):
            P = p["prep"]["P"][i]
            if np.isnan(P).all():
                continue
            row = _Row(rows[p["name"]][i])
            pu = active[p["label"]]
            cur = None
            if len(pu):
                m = pu[(pu.t_onset <= t) & (pu.t_end + 0.35 >= t)]
                if len(m):
                    cur = m.iloc[-1]
            draw_person(img, P, row, PERSON_COLORS[pi % 4], k, p["name"], cur)
        y = 22
        for pi, p in enumerate(people):
            pu = active[p["label"]]
            n = int((pu.t <= t).sum()) if len(pu) else 0
            txt = f"{p['name']}: punches {n}"
            cv2.putText(img, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, PERSON_COLORS[pi % 4], 2, cv2.LINE_AA)
            y += 24
        cv2.putText(img, f"{int(t // 60):02d}:{t % 60:05.2f}", (ow - 120, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    proc.wait()
    cap.release()


class _Row(dict):
    __getattr__ = dict.get


def _read(cap, f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
    ok, img = cap.read()
    return img if ok else None


def people_sheet(video, out, meta, people):
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for pi, p in enumerate(people):
        idx = np.where(~np.isnan(p["box"][:, 0]))[0]
        crops = []
        for i in idx[np.linspace(0, len(idx) - 1, 4).astype(int)] if len(idx) else []:
            img = _read(cap, meta["frame_idx"][i])
            x1, y1, x2, y2 = p["box"][i].astype(int)
            c = img[max(0, y1):y2, max(0, x1):x2]
            if c.size:
                crops.append(cv2.resize(c, (int(220 * c.shape[1] / c.shape[0]), 220)))
        if crops:
            row = np.hstack(crops)
            bar = np.zeros((34, row.shape[1], 3), np.uint8)
            cv2.putText(bar, f"{p['name']}  ({p['n']} detections)", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        PERSON_COLORS[pi % 4], 2, cv2.LINE_AA)
            tiles.append(np.vstack([bar, row]))
    if tiles:
        w = max(t.shape[1] for t in tiles)
        cv2.imwrite(str(out), np.vstack([cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]))


def punch_sheets(video, outdir, meta, person, pi, frames, punches, max_n=24, per_sheet=8):
    """Strips of (onset, peak, extension, return) for selected punches, so a human or an AI can inspect them."""
    if not len(punches):
        return []
    flagged = punches[punches["flags"] != ""].sort_values("speed", ascending=False)
    sel = list(punches.nlargest(max(4, max_n // 3), "speed").index)
    sel += [i for i in flagged.index if i not in sel][:max_n - len(sel)]
    rest = [i for i in punches.sample(frac=1, random_state=0).index if i not in sel]
    sel += rest[:max_n - len(sel)]
    sel = sorted(sel, key=lambda i: punches.t[i])
    cap = cv2.VideoCapture(str(video))
    rows_all = frames.to_dict("records")
    strips = []
    for i in sel:
        p = punches.loc[i]
        idxs = [int(p.i_onset), int(p.i_peak), int(p.i_ext), int(p.i_end)]
        B = person["box"][idxs[0]:idxs[-1] + 1]
        if np.isnan(B).all():
            continue
        x1, y1 = np.nanmin(B[:, 0]), np.nanmin(B[:, 1])
        x2, y2 = np.nanmax(B[:, 2]), np.nanmax(B[:, 3])
        mx, my = 0.25 * (x2 - x1), 0.08 * (y2 - y1)
        x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
        x2, y2 = int(min(meta["W"], x2 + mx)), int(min(meta["H"], y2 + my))
        tiles = []
        for lab, j in zip(["onset", "peak speed", "extension", "return"], idxs):
            img = _read(cap, meta["frame_idx"][j])
            if img is None:
                continue
            k = 2.0
            big = cv2.resize(img, None, fx=k, fy=k)
            draw_person(big, person["prep"]["P"][j], _Row(rows_all[j]), PERSON_COLORS[pi % 4], k, "",
                        p if lab == "extension" else None)
            c = big[int(y1 * k):int(y2 * k), int(x1 * k):int(x2 * k)]
            c = cv2.resize(c, (int(300 * c.shape[1] / c.shape[0]), 300))
            cv2.putText(c, lab, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(c)
        if not tiles:
            continue
        strip = np.hstack(tiles)
        bar = np.zeros((30, strip.shape[1], 3), np.uint8)
        t = p.t
        cv2.putText(bar, f"#{i} {int(t // 60):02d}:{t % 60:04.1f}  {p['name']} {p.target}  {p.speed:.1f} m/s  "
                         f"ext {p.extension:.2f}  elbow {p.elbow_ext:.0f}  {p['flags']}",
                    (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        strips.append(np.vstack([bar, strip]))
    files = []
    for s in range(0, len(strips), per_sheet):
        chunk = strips[s:s + per_sheet]
        w = max(x.shape[1] for x in chunk)
        sheet = np.vstack([cv2.copyMakeBorder(x, 0, 4, 0, w - x.shape[1], cv2.BORDER_CONSTANT) for x in chunk])
        fn = outdir / f"punches_{person['label']}_{s // per_sheet + 1}.jpg"
        cv2.imwrite(str(fn), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        files.append(fn.name)
    return files
