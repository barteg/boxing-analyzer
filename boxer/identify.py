"""Stage 2: turn per-frame detections into N consistent people (appearance + motion continuity)."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def _kmeans(X, k, iters=60, restarts=8, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        C = [X[rng.integers(len(X))]]
        for _ in range(1, k):
            d = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), 1) + 1e-12
            C.append(X[rng.choice(len(X), p=d / d.sum())])
        C = np.array(C)
        for _ in range(iters):
            lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        inertia = ((X - C[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, C)
    return best[1]


# feature layout per region (torso, thighs): 48 hue x saturation bins + 6 brightness bins.
# The torso colour separates people best; brightness and thighs change with lighting / are often all black.
FEAT_W = np.concatenate([np.ones(48), np.full(6, 0.3), np.full(48, 0.35), np.full(6, 0.15)]).astype(np.float32)


CORNER_W = 2.0   # weight of the compact red / blue / colourless torso signature (boxing corner colours)


def corner_colour(feat):
    """Share of the torso that is saturated red, saturated blue, or colourless (black/white/grey)."""
    h = (np.nan_to_num(feat[:, :48]) ** 2).reshape(-1, 12, 4)
    sat = h[:, :, 1:].sum(2)
    out = np.stack([sat[:, [0, 10, 11]].sum(1), sat[:, [6, 7, 8]].sum(1), h[:, :, 0].sum(1)], 1)
    out[np.isnan(feat[:, 0])] = np.nan
    return np.sqrt(out)


def camera_cuts(fi, tid, T):
    """Frames where the tracker loses everyone at once (a broadcast camera cut): no id continues."""
    cut = np.zeros(T, bool)
    prev = set()
    starts = np.searchsorted(fi, np.arange(T + 1))
    for i in range(T):
        cur = set(tid[starts[i]:starts[i + 1]].tolist()) - {-1}
        if prev and len(cur) >= 2 and not (cur & prev):
            cut[i] = True
        if cur:
            prev = cur
    return cut


def assign(D, n_people, max_app=4.0, cuts=None):
    fi, tid, box, conf, feat = D["fi"], D["tid"], D["box"], D["conf"], D["feat"]
    T = len(D["frame_idx"])
    fps = float(D["fps"]) / int(D["stride"])
    h = box[:, 3] - box[:, 1]
    ok = conf >= 0.35
    if not ok.any():
        raise SystemExit("no people detected")
    ok &= h >= 0.5 * np.percentile(h[ok], 90)  # ignore small people far in the background

    # smooth appearance along each tracker id
    F = feat.copy()
    if feat.shape[1] == len(FEAT_W):
        F = np.concatenate([F, corner_colour(feat)], 1)
    for t in np.unique(tid[tid >= 0]):
        idx = np.where((tid == t) & ok)[0]
        if len(idx) > 1:
            F[idx] = pd.DataFrame(F[idx]).rolling(31, center=True, min_periods=1).mean().values
    colmean = np.nanmean(F[ok], 0)
    colmean = np.where(np.isnan(colmean), 0, colmean)
    F = np.where(np.isnan(F), colmean, F)
    if F.shape[1] == len(FEAT_W) + 3:
        F = F * np.concatenate([FEAT_W, np.full(3, CORNER_W, np.float32)])
    cuts = camera_cuts(fi, tid, T) | (np.asarray(cuts, bool) if cuts is not None else False)
    if cuts.any():
        print(f"    {int(cuts.sum())} camera cuts detected", flush=True)

    samp = np.where(ok)[0]
    if len(samp) > 6000:
        samp = np.random.default_rng(0).choice(samp, 6000, replace=False)
    C = _kmeans(F[samp], n_people)
    d0 = np.median(np.sqrt(((F[samp][:, None] - C[None]) ** 2).sum(-1)).min(1)) + 1e-6

    pid = -np.ones(len(fi), int)
    last_pos = np.full((n_people, 2), np.nan)
    last_h = np.ones(n_people)
    last_i = np.full(n_people, -10 ** 9)
    starts = np.searchsorted(fi, np.arange(T + 1))
    ctr = np.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1)
    for i in range(T):
        idx = np.arange(starts[i], starts[i + 1])
        idx = idx[ok[idx]]
        if cuts[i]:
            last_i[:] = -10 ** 9          # positions mean nothing across a camera cut
        if not len(idx):
            continue
        cost = np.sqrt(((F[idx][:, None] - C[None]) ** 2).sum(-1)) / d0
        app = cost.copy()
        recent = (i - last_i) < 0.7 * fps
        if recent.any():
            jump = np.linalg.norm(ctr[idx][:, None] - last_pos[None], axis=-1) / last_h[None]
            cost = cost + np.where(recent[None], 1.5 * np.nan_to_num(jump, nan=0), 0)
        r, c = linear_sum_assignment(cost)
        for a, p in zip(r, c):
            if cost[a, p] < 8 and app[a, p] < max_app:  # looks like nobody we know -> bystander
                j = idx[a]
                pid[j] = p
                last_pos[p], last_h[p], last_i[p] = ctr[j], h[j], i

    # order people by how often they appear
    counts = [(pid == p).sum() for p in range(n_people)]
    order = np.argsort(counts)[::-1]
    remap = {old: new for new, old in enumerate(order)}
    pid = np.array([remap.get(p, -1) for p in pid])

    people = []
    for p in range(n_people):
        K = np.full((T, 17, 3), np.nan, np.float32)
        B = np.full((T, 4), np.nan, np.float32)
        sel = np.where(pid == p)[0]
        K[fi[sel]] = D["kp"][sel]
        B[fi[sel]] = box[sel]
        people.append(dict(label=chr(65 + p), K=K, box=B, n=len(sel)))
    return people
