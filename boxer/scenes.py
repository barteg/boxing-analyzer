"""Camera-cut detection for edited / broadcast footage.

A cut is a frame whose colour histogram differs strongly from the previous frame's. Kinematics are then
computed per shot, so smoothing, velocities and body scale never run across a cut.
"""
import json
from pathlib import Path

import cv2
import numpy as np


def _sig(frame):
    small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return h / (h.sum() + 1e-9), cv2.Canny(gray, 40, 120) > 0


def detect_cuts(video, frame_idx, thresh=0.65, cache=None):
    """Bool array over the analysed frames: True where a new camera shot starts."""
    frame_idx = np.asarray(frame_idx)
    if cache and Path(cache).exists():
        c = json.loads(Path(cache).read_text())
        if c.get("v") == 2 and c.get("n") == len(frame_idx) and c.get("first") == int(frame_idx[0]):
            out = np.zeros(len(frame_idx), bool)
            out[c["cuts"]] = True
            return out
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx[0]))
    want = set(frame_idx.tolist())
    pos, prev, score = int(frame_idx[0]), None, {}
    last = int(frame_idx[-1])
    while pos <= last:
        ok, fr = cap.read()
        if not ok:
            break
        if pos in want:
            sig = _sig(fr)
            if prev is not None:
                hist_d = 0.5 * np.abs(sig[0] - prev[0]).sum()                 # 0..1 colour change
                inter, union = (sig[1] & prev[1]).sum(), (sig[1] | prev[1]).sum()
                edge_d = 1 - inter / max(1, union)                            # 0..1 structure change
                score[pos] = max(edge_d, 2 * hist_d)
            prev = sig
        pos += 1
    cap.release()
    s = np.array([score.get(int(f), 0.0) for f in frame_idx])
    # a cut is a large jump that also stands out from its neighbours (not a slow flash / pan)
    med = np.array([np.median(s[max(0, i - 5):i + 6]) for i in range(len(s))])
    cuts = (s > thresh) & (s > 1.8 * med)
    # merge cuts closer than 3 frames (dissolves)
    idx = np.flatnonzero(cuts)
    keep = [i for k, i in enumerate(idx) if k == 0 or i - idx[k - 1] > 2]
    out = np.zeros(len(frame_idx), bool)
    out[keep] = True
    if cache:
        Path(cache).write_text(json.dumps(dict(v=2, n=len(frame_idx), first=int(frame_idx[0]), cuts=[int(i) for i in keep])))
    return out


def segments(cuts):
    """(start, end_exclusive) of each shot."""
    b = [0] + [int(i) for i in np.flatnonzero(cuts) if i > 0] + [len(cuts)]
    return [(a, z) for a, z in zip(b[:-1], b[1:]) if z > a]
