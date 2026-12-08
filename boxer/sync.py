"""Align two recordings of the same session filmed from different angles.

  ./analyze sync CAM_A CAM_B [--out runs/<name>/sync] [--offset S] [--fps 30]

Finds the time offset (and clock drift) between the two files from their sound, checks it against
the motion in the picture, and writes copies trimmed to the part both cameras saw, at one constant
frame rate, so frame i of a.mp4 and frame i of b.mp4 show the same moment.

Phones start recording at different times, may run at 30 or 60 fps or a variable rate, and their
clocks drift by tens of ppm. All of that is handled here. Sound is the main signal (punches,
footsteps, music and speech reach both mics); picture motion is the fallback when one file has no
usable audio. Tip for next time: clap once in view of both cameras at the start.

Time model: t_B = t_A * (1 + drift) + offset, both in seconds from the start of each file.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import signal, stats

SR = 8000          # audio sample rate for matching
ENV_HZ = 100       # onset envelope rate


# ----------------------------------------------------------------------------- probing / decoding
def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
                          "-show_streams", str(path)], capture_output=True, text=True, check=True)
    j = json.loads(out.stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)

    def rate(s):
        n, d = s.split("/")
        return float(n) / float(d) if float(d) else 0.0
    rot = 0
    for sd in v.get("side_data_list", []):
        rot = int(sd.get("rotation", rot))
    rot = int(v.get("tags", {}).get("rotate", rot))
    vdur = float(v.get("duration") or j["format"]["duration"]) + float(v.get("start_time") or 0)
    W, H = int(v["width"]), int(v["height"])
    if rot % 180:
        W, H = H, W
    r, avg = rate(v["r_frame_rate"]), rate(v.get("avg_frame_rate", "0/1"))
    return dict(path=str(path), duration=min(vdur, float(j["format"]["duration"])),
                start=float(j["format"].get("start_time", 0) or 0), W=W, H=H,
                fps=avg or r, vfr=bool(avg and abs(avg - r) > 0.01 * r), has_audio=a is not None)


def load_audio(path, sr=SR):
    """Mono float audio on the file's timeline (sample 0 = t 0), or None."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
           "-af", f"aresample={sr}:async=1:first_pts=0", "-f", "f32le", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode or not p.stdout:
        return None
    x = np.frombuffer(p.stdout, np.float32).astype(np.float64)
    if len(x) < sr or np.std(x) < 1e-5:
        return None  # missing or silent track
    return x


def motion_energy(path, fps, width=160):
    """Mean absolute frame difference per frame at a fixed rate (cheap, no pose model)."""
    info = probe(path)
    w = width
    h = int(round(info["H"] * w / info["W"] / 2)) * 2
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale={w}:{h},format=gray",
           "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h
    prev, out = None, []
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        f = np.frombuffer(buf, np.uint8).astype(np.float32)
        out.append(0.0 if prev is None else float(np.abs(f - prev).mean()))
        prev = f
    p.wait()
    return np.array(out)


# ----------------------------------------------------------------------------- signal matching
def onset_envelope(x, sr=SR, hz=ENV_HZ):
    """Positive log-spectral flux: peaks at hits, steps, claps. Insensitive to mic colour."""
    hop = sr // hz
    f, t, Z = signal.stft(x, sr, nperseg=4 * hop, noverlap=3 * hop, boundary=None, padded=False)
    band = (f > 80) & (f < 3800)
    L = np.log1p(1000 * np.abs(Z[band]))
    flux = np.maximum(np.diff(L, axis=1), 0).sum(0)
    flux = np.concatenate([[0], flux])
    return _whiten(flux, hz)


def _whiten(e, hz, win_s=3.0):
    """Remove slow level changes so loud passages don't dominate the correlation."""
    k = int(win_s * hz) | 1
    from scipy.ndimage import median_filter, uniform_filter1d
    e = e - median_filter(e, k, mode="nearest")
    sd = np.sqrt(uniform_filter1d(e ** 2, k, mode="nearest")) + 1e-9
    return np.clip(e / sd, -4, 8)


def xcorr(b, a, max_lag=None):
    """c[k] = sum_t b[t+k] a[t] for lags -max_lag..max_lag. Peak k: event at a-sample t is at b-sample t+k."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    lags = np.concatenate([np.arange(0, len(b)), np.arange(-len(a) + 1, 0)])
    c = np.concatenate([c[:len(b)], c[n - len(a) + 1:]])
    if max_lag is not None:
        keep = np.abs(lags) <= max_lag
        lags, c = lags[keep], c[keep]
    o = np.argsort(lags)
    return lags[o], c[o]


def gcc_phat(b, a, sr=SR, max_lag=None, band=(150, 3800), gamma=0.8):
    """Generalised cross-correlation with (partial) phase transform: sharp peak on impulsive sounds."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    R = np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n))
    f = np.fft.rfftfreq(n, 1 / sr)
    R = R / (np.abs(R) ** gamma + 1e-12)
    R[(f < band[0]) | (f > band[1])] = 0
    c = np.fft.irfft(R, n)
    lags = np.concatenate([np.arange(0, len(b)), np.arange(-len(a) + 1, 0)])
    c = np.concatenate([c[:len(b)], c[n - len(a) + 1:]])
    if max_lag is not None:
        keep = np.abs(lags) <= max_lag
        lags, c = lags[keep], c[keep]
    o = np.argsort(lags)
    return lags[o], c[o]


def peak(lags, c, rate, exclude_s=0.3):
    """Best lag (sub-sample, parabolic) and how much it stands out from the next-best peak."""
    i = int(np.argmax(c))
    d = 0.0
    if 0 < i < len(c) - 1:
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        den = y0 - 2 * y1 + y2
        d = 0.5 * (y0 - y2) / den if den else 0.0
    far = np.abs(lags - lags[i]) > exclude_s * rate
    second = c[far].max() if far.any() else 0.0
    noise = np.std(c[far]) if far.any() else 1.0
    ratio = float(c[i] / second) if second > 0 else float("inf")
    return (lags[i] + d) / rate, ratio, float((c[i] - np.median(c)) / (noise + 1e-12))


def audio_offset(xa, xb, max_lag_s=None):
    """Global offset from the onset envelopes, refined to sample accuracy with GCC-PHAT."""
    ea, eb = onset_envelope(xa), onset_envelope(xb)
    ml = None if max_lag_s is None else int(max_lag_s * ENV_HZ)
    lags, c = xcorr(eb, ea, ml)
    coarse, ratio_env, z_env = peak(lags, c, ENV_HZ)
    lags, c = gcc_phat(xb, xa, max_lag=int(max_lag_s * SR) if max_lag_s else None)
    fine_all, ratio_phat, z_phat = peak(lags, c, SR)
    # refine near the envelope answer; GCC-PHAT on its own can lock onto hum or repeated music
    near = np.abs(lags / SR - coarse) <= 0.06
    fine = peak(lags[near], c[near], SR, exclude_s=0.01)[0] if near.sum() > 2 else coarse
    return dict(coarse=coarse, fine=fine, phat_global=fine_all, ratio_env=ratio_env, z_env=z_env,
                ratio_phat=ratio_phat, z_phat=z_phat)


def local_offsets(xa, xb, offset, win_s=20.0, hop_s=10.0, search_s=0.25):
    """Offset measured in windows along the overlap -> reveals clock drift."""
    res = []
    W, S = int(win_s * SR), int(search_s * SR)
    for s in np.arange(0, len(xa) - W, int(hop_s * SR)):
        b0 = int(s + offset * SR) - S
        if b0 < 0 or b0 + W + 2 * S > len(xb):
            continue
        a, b = xa[s:s + W], xb[b0:b0 + W + 2 * S]
        if np.std(a) < 1e-4 or np.std(b) < 1e-4:
            continue
        lags, c = gcc_phat(b, a, max_lag=None)
        keep = (lags >= 0) & (lags <= 2 * S)
        lag, ratio, z = peak(lags[keep], c[keep], SR, exclude_s=0.02)
        res.append((s / SR + win_s / 2, b0 / SR - s / SR + lag, ratio, z))
    return np.array(res).reshape(-1, 4)


def fit_drift(loc, offset, min_windows=5, tol_s=0.012):
    """Robust line through the local offsets. Returns (offset_at_0, drift, n_used)."""
    if len(loc) < min_windows:
        return offset, 0.0, len(loc)
    good = (loc[:, 3] > 5) & (np.abs(loc[:, 1] - offset) < 0.1)
    if good.sum() < min_windows:
        return offset, 0.0, int(good.sum())
    t, o = loc[good, 0], loc[good, 1]
    slope, icpt, lo, hi = stats.theilslopes(o, t)
    resid = np.abs(o - (icpt + slope * t))
    keep = resid < max(3 * np.median(resid), 0.002)
    slope, icpt, lo, hi = stats.theilslopes(o[keep], t[keep])
    span = t[keep].max() - t[keep].min()
    if lo < 0 < hi or abs(slope) * span < tol_s:
        return float(np.median(o[keep])), 0.0, int(keep.sum())
    return float(icpt), float(slope), int(keep.sum())


def motion_offset(ma, mb, fps, max_lag_s=None):
    ea, eb = _whiten(np.log1p(ma), fps, 2.0), _whiten(np.log1p(mb), fps, 2.0)
    lags, c = xcorr(eb, ea, None if max_lag_s is None else int(max_lag_s * fps))
    off, ratio, z = peak(lags, c, fps, exclude_s=0.5)
    return dict(offset=off, ratio=ratio, z=z)


# ----------------------------------------------------------------------------- rendering
def _atempo(f):
    return f"atempo={f:.9f}" if abs(f - 1) > 1e-7 else "anull"


def render(src, dst, start, dur_src, speed, fps, nframes, max_h=1080, crf=20):
    """Cut [start, start+dur_src) from src, play it `speed` times faster, resample to fps, exactly nframes."""
    info = probe(src)
    vf = f"setpts=(PTS-STARTPTS)/{speed:.9f},fps={fps},scale=-2:'min({max_h},ih)'"
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.6f}", "-i", str(src), "-t", f"{dur_src + 1:.6f}",
           "-vf", vf, "-frames:v", str(nframes), "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
           "-pix_fmt", "yuv420p"]
    if info["has_audio"]:
        cmd += ["-af", f"asetpts=PTS-STARTPTS,{_atempo(speed)}", "-c:a", "aac", "-b:a", "128k", "-shortest"]
    subprocess.run(cmd + [str(dst)], check=True)


def side_by_side(a, b, dst, h=540):
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(a), "-i", str(b), "-filter_complex",
           f"[0:v]scale=-2:{h}[l];[1:v]scale=-2:{h}[r];[l][r]hstack=2[v]", "-map", "[v]", "-map", "0:a?",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-c:a", "aac", "-b:a", "96k", str(dst)]
    subprocess.run(cmd, check=True)


def check_sheet(a, b, dst, n=4, h=300):
    """Frames at the same index from both synced clips, at the moments with most motion: eyeball check."""
    import cv2
    ma = motion_energy(a, probe(a)["fps"], 96)
    if len(ma) < 10:
        return
    idx = []
    for i in np.argsort(ma)[::-1]:
        if all(abs(i - j) > len(ma) / (2 * n) for j in idx):
            idx.append(int(i))
        if len(idx) == n:
            break
    rows = []
    for i in sorted(idx):
        pair = []
        for p in (a, b):
            cap = cv2.VideoCapture(str(p))
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
            cap.release()
            if not ok:
                f = np.zeros((h, h, 3), np.uint8)
            pair.append(cv2.resize(f, (int(f.shape[1] * h / f.shape[0]), h)))
        row = np.hstack(pair)
        cv2.putText(row, f"frame {i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        rows.append(row)
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
    cv2.imwrite(str(dst), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


# ----------------------------------------------------------------------------- main
def estimate(cam_a, cam_b, fps=30.0, max_lag_s=None, log=print):
    ia, ib = probe(cam_a), probe(cam_b)
    for k, i in (("A", ia), ("B", ib)):
        log(f"    cam {k}: {Path(i['path']).name}  {i['W']}x{i['H']}  {i['fps']:.2f} fps"
            f"{' (variable)' if i['vfr'] else ''}  {i['duration']:.1f} s  audio={'yes' if i['has_audio'] else 'no'}")
    res = dict(cam_a=ia, cam_b=ib, fps=fps)
    xa = load_audio(cam_a) if ia["has_audio"] else None
    xb = load_audio(cam_b) if ib["has_audio"] else None
    log("    motion energy (picture)...")
    ma, mb = motion_energy(cam_a, fps), motion_energy(cam_b, fps)
    mot = motion_offset(ma, mb, fps, max_lag_s)
    res["motion"] = mot
    offset, drift, method, conf = mot["offset"], 0.0, "motion", "low"
    if xa is not None and xb is not None:
        log("    audio cross-correlation...")
        au = audio_offset(xa, xb, max_lag_s)
        res["audio"] = au
        trusted = au["ratio_env"] > 1.25 or au["z_env"] > 12
        if trusted:
            loc = local_offsets(xa, xb, au["fine"], search_s=max(0.25, 2e-4 * len(xa) / SR))
            o0, drift, nwin = fit_drift(loc, au["fine"])
            res["audio"].update(windows=len(loc), windows_used=nwin,
                                local=np.round(loc, 4).tolist())
            offset, method = o0, "audio"
            conf = "high" if (au["ratio_env"] > 1.5 and nwin >= 5) else "medium"
        agree = abs(mot["offset"] - au["fine"]) < 0.1
        if agree and not trusted:
            offset, method, conf = au["fine"], "audio (confirmed by motion)", "medium"
        elif agree and conf == "medium" and au["ratio_env"] > 1.5:
            conf = "high"
        if trusted and res["audio"].get("windows_used", 0) < 5:
            res["drift_note"] = "clock drift not measured (too few clean audio windows); assumed 0"
            log("    note: " + res["drift_note"])
            if conf == "high" and res["cam_a"]["duration"] > 600:
                conf = "medium"   # over long recordings unmeasured drift can exceed a frame
        if trusted and not agree:
            log(f"    WARNING: audio ({au['fine']:+.3f} s) and picture motion ({mot['offset']:+.3f} s) disagree; "
                "using audio. Check sync_check.jpg.")
        res["audio_motion_agree"] = bool(agree)
    elif mot["ratio"] > 1.3:
        conf = "medium"
    res.update(offset=float(offset), drift=float(drift), method=method, confidence=conf)
    return res


def plan(res):
    """Overlap window in A-clock and where it starts in each file."""
    o, r = res["offset"], res["drift"]
    da, db = res["cam_a"]["duration"], res["cam_b"]["duration"]
    t0 = max(0.0, (0 - o) / (1 + r))
    t1 = min(da, (db - o) / (1 + r))
    if t1 - t0 < 2:
        raise SystemExit(f"the recordings barely overlap ({t1 - t0:.1f} s) with offset {o:.3f} s")
    fps = res["fps"]
    n = int(np.floor((t1 - t0) * fps)) - 1
    return dict(a_start=t0, b_start=t0 * (1 + r) + o, duration=n / fps, frames=n,
                b_speed=1 + r)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="boxer sync", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cam_a")
    ap.add_argument("cam_b")
    ap.add_argument("--out", help="output dir (default runs/<A stem>+<B stem>/sync)")
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate of the synced copies")
    ap.add_argument("--offset", type=float, help="skip estimation: B time = A time + OFFSET seconds")
    ap.add_argument("--drift", type=float, default=0.0, help="with --offset: clock drift (ppm / 1e6)")
    ap.add_argument("--max-lag", type=float, help="only search offsets up to this many seconds")
    ap.add_argument("--max-height", type=int, default=1080, help="downscale synced copies above this height")
    ap.add_argument("--no-render", action="store_true", help="only estimate, don't write video")
    a = ap.parse_args(argv)
    return run(a.cam_a, a.cam_b, a.out, fps=a.fps, offset=a.offset, drift=a.drift, max_lag=a.max_lag,
               max_h=a.max_height, render_video=not a.no_render)


def run(cam_a, cam_b, out=None, fps=30.0, offset=None, drift=0.0, max_lag=None, max_h=1080,
        render_video=True, log=lambda s: print(s, file=sys.stderr)):
    cam_a, cam_b = Path(cam_a).resolve(), Path(cam_b).resolve()
    root = Path(__file__).resolve().parent.parent
    out = Path(out) if out else root / "runs" / f"{cam_a.stem[:20]}+{cam_b.stem[:20]}" / "sync"
    out.mkdir(parents=True, exist_ok=True)
    jf = out / "sync.json"
    key = dict(a=str(cam_a), b=str(cam_b), fps=fps, offset=offset, drift=drift, max_lag=max_lag, max_h=max_h,
               mtime=[cam_a.stat().st_mtime, cam_b.stat().st_mtime])
    if jf.exists() and json.loads(jf.read_text()).get("key") == key and (out / "b.mp4").exists():
        log("    using cached sync")
        return json.loads(jf.read_text())
    if offset is None:
        res = estimate(cam_a, cam_b, fps, max_lag, log)
    else:
        res = dict(cam_a=probe(cam_a), cam_b=probe(cam_b), fps=fps, offset=offset, drift=drift,
                   method="given", confidence="given")
    res["key"] = key
    res["plan"] = p = plan(res)
    log(f"    offset: B = A {res['offset']:+.3f} s, drift {res['drift'] * 1e6:+.1f} ppm "
        f"({res['method']}, confidence {res['confidence']})")
    log(f"    overlap: {p['duration']:.1f} s  (A from {p['a_start']:.2f} s, B from {p['b_start']:.2f} s)")
    if res["confidence"] == "low":
        log("    WARNING: low confidence. Check sync_check.jpg / side_by_side.mp4, or pass --offset.")
    if render_video:
        log("    writing synced copies...")
        render(cam_a, out / "a.mp4", p["a_start"], p["duration"], 1.0, fps, p["frames"], max_h)
        render(cam_b, out / "b.mp4", p["b_start"], p["duration"] * p["b_speed"], p["b_speed"], fps,
               p["frames"], max_h)
        side_by_side(out / "a.mp4", out / "b.mp4", out / "side_by_side.mp4")
        check_sheet(out / "a.mp4", out / "b.mp4", out / "sync_check.jpg")
    jf.write_text(json.dumps(res, indent=1, default=float))
    log(f"    -> {out}")
    return res


if __name__ == "__main__":
    main()
