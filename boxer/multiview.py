"""Two cameras -> 3D skeleton in metres.

The person is the calibration object: their joints, seen by both phones in thousands of frames,
give the relative pose of the two cameras (essential matrix over a grid of focal lengths, then a
refinement in which reprojection error and constant bone lengths both count). The absolute scale
comes from the person's height. Every frame is then triangulated; left/right labels that one view
swapped relative to the other are resolved by reprojection error; the floor (planted ankles) becomes
z = 0, z points up.

Honest limits: no checkerboard, so focal lengths are estimated (expect ~5-10 % error in absolute
lengths beyond the height scaling), lens distortion is ignored, and joints seen by only one camera
are left empty rather than guessed.
"""
import json
from itertools import product

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from .skeleton import *  # noqa: F401,F403
from .signals import interp_gaps, savgol_nan, odd, nanmedian, nanmean, norm
from .kinematics import center_of_mass, fix_lr_swaps

J_CAL = [NOSE, LSHO, RSHO, LELB, RELB, LWRI, RWRI, LHIP, RHIP, LKNE, RKNE, LANK, RANK]
SWAP_GROUPS = [([LSHO, LELB, LWRI], [RSHO, RELB, RWRI]),
               ([LHIP, LKNE, LANK], [RHIP, RKNE, RANK]),
               ([LEYE, LEAR], [REYE, REAR])]
BONES = [(a, b) for a, b, _ in SEG_RATIOS] + [(LSHO, RSHO), (LHIP, RHIP)]


# ----------------------------------------------------------------------------- camera geometry
def intrinsics(f, W, H):
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def projections(cams):
    Ka = intrinsics(cams["fa"], cams["WA"], cams["HA"])
    Kb = intrinsics(cams["fb"], cams["WB"], cams["HB"])
    Pa = Ka @ np.hstack([np.eye(3), np.zeros((3, 1))])
    Pb = Kb @ np.hstack([cams["R"], np.reshape(cams["t"], (3, 1))])
    return Pa, Pb


def triangulate(xa, xb, Pa, Pb):
    """Linear (DLT) two-view triangulation, vectorised. xa, xb (..., 2) pixels -> (..., 3)."""
    sh = xa.shape[:-1]
    xa, xb = xa.reshape(-1, 2), xb.reshape(-1, 2)
    A = np.stack([xa[:, :1] * Pa[2] - Pa[0], xa[:, 1:] * Pa[2] - Pa[1],
                  xb[:, :1] * Pb[2] - Pb[0], xb[:, 1:] * Pb[2] - Pb[1]], 1)
    X = np.full((len(xa), 3), np.nan)
    ok = np.isfinite(A).all((1, 2))
    if ok.any():
        A = A[ok] / (np.linalg.norm(A[ok], axis=2, keepdims=True) + 1e-12)
        h = np.linalg.svd(A)[2][:, -1]
        with np.errstate(divide="ignore", invalid="ignore"):
            X[ok] = h[:, :3] / h[:, 3:]
    return X.reshape(*sh, 3)


def project(X, P):
    h = X @ P[:, :3].T + P[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        return h[..., :2] / h[..., 2:], h[..., 2]


def reproj_error(X, xa, xb, Pa, Pb):
    """Per-point worst-view reprojection error in px (inf if behind a camera)."""
    pa, da = project(X, Pa)
    pb, db = project(X, Pb)
    e = np.maximum(norm(pa - xa), norm(pb - xb))
    return np.where((da > 0) & (db > 0), e, np.inf)


def swap_b(xb, combo):
    """Swap left/right groups of view B per frame. combo: tuple of bools, one per SWAP_GROUPS."""
    xb = xb.copy()
    for on, (L, R) in zip(combo, SWAP_GROUPS):
        if on:
            xb[:, L + R] = xb[:, R + L]
    return xb


def resolve_swaps(xa, xb, Pa, Pb):
    """For each frame pick the left/right labelling of view B that agrees best with view A."""
    combos = list(product([False, True], repeat=len(SWAP_GROUPS)))
    errs, cands = [], []
    for c in combos:
        xbc = swap_b(xb, c)
        e = reproj_error(triangulate(xa, xbc, Pa, Pb), xa, xbc, Pa, Pb)
        e = np.where(np.isnan(e), np.nan, np.minimum(e, 1e4))
        errs.append(np.nanmean(np.minimum(e, 200), 1) + 0.5 * c.count(True))  # tiny bias to "no swap"
        cands.append(xbc)
    errs = np.nan_to_num(np.array(errs), nan=1e9)
    best = errs.argmin(0)
    out = np.stack(cands)[best, np.arange(len(xa))]
    return out, best


# ----------------------------------------------------------------------------- calibration
def _t_from(th, ph):
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def calibrate(KA, KB, size_a, size_b, conf=0.5, log=print):
    """Relative pose + focal lengths of camera B w.r.t. camera A, from body keypoints. Scale: |t| = 1."""
    WA, HA = size_a
    WB, HB = size_b
    vis = (KA[:, J_CAL, 2] > conf) & (KB[:, J_CAL, 2] > conf)
    frames = np.where(vis.sum(1) >= 9)[0]
    if len(frames) < 60:
        raise SystemExit(f"only {len(frames)} frames where both cameras see most of the body: can't calibrate")
    ti, ji = np.nonzero(vis[frames])
    jj = np.array(J_CAL)[ji]
    pa, pb = KA[frames[ti], jj, :2].astype(float), KB[frames[ti], jj, :2].astype(float)
    rng = np.random.default_rng(0)
    if len(pa) > 30000:
        s = rng.choice(len(pa), 30000, replace=False)
        pa, pb = pa[s], pb[s]

    # 1) grid of focal lengths -> essential matrix by RANSAC
    mults = [0.55, 0.7, 0.85, 1.0, 1.2, 1.45]
    trials = []
    for ma, mb in product(mults, mults):
        fa, fb = ma * max(WA, HA), mb * max(WB, HB)
        na = (pa - [WA / 2, HA / 2]) / fa
        nb = (pb - [WB / 2, HB / 2]) / fb
        thr = 4.0 / np.sqrt(fa * fb)
        E, inl = cv2.findEssentialMat(na, nb, np.eye(3), cv2.RANSAC, 0.999, thr)
        if E is None or E.shape != (3, 3):
            continue
        n, R, t, inl2 = cv2.recoverPose(E, na, nb, np.eye(3), mask=inl.copy())
        trials.append((int(n), fa, fb, R, t.ravel()))
    if not trials:
        raise SystemExit("calibration failed: no consistent camera geometry found")
    trials.sort(key=lambda x: -x[0])

    # 2) refine the best few: focal lengths, rotation, translation direction
    sel = frames[np.linspace(0, len(frames) - 1, min(400, len(frames))).astype(int)]
    xa = KA[sel, :, :2].astype(float)
    xb0 = KB[sel, :, :2].astype(float)
    xa[KA[sel, :, 2] <= conf] = np.nan
    xb0[KB[sel, :, 2] <= conf] = np.nan
    f0a, f0b = 0.8 * max(WA, HA), 0.8 * max(WB, HB)
    bone_idx = np.array(BONES)

    def unpack(p):
        R = cv2.Rodrigues(p[2:5])[0]
        return dict(fa=float(np.exp(p[0])), fb=float(np.exp(p[1])), R=R, t=_t_from(p[5], p[6]),
                    WA=WA, HA=HA, WB=WB, HB=HB)

    def residuals(p, xb):
        Pa, Pb = projections(unpack(p))
        X = triangulate(xa, xb, Pa, Pb)
        pa_, da = project(X, Pa)
        pb_, db = project(X, Pb)
        r = np.concatenate([(pa_ - xa).reshape(-1, 2), (pb_ - xb).reshape(-1, 2)])
        r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0).ravel()
        behind = np.nan_to_num(np.minimum(da, 0) + np.minimum(db, 0), nan=0.0).ravel() * 1e3
        L = norm(X[:, bone_idx[:, 0]] - X[:, bone_idx[:, 1]])
        rel = L / nanmedian(L, 0) - 1
        rb = 30 * np.nan_to_num(np.clip(rel, -1, 1), nan=0.0).ravel()
        prior = [(p[0] - np.log(f0a)) * 3, (p[1] - np.log(f0b)) * 3]
        return np.concatenate([r, behind, rb, prior])

    best = None
    for n, fa, fb, R, t in trials[:3]:
        th, ph = np.arccos(np.clip(t[2], -1, 1)), np.arctan2(t[1], t[0])
        p = np.concatenate([[np.log(fa), np.log(fb)], cv2.Rodrigues(R)[0].ravel(), [th, ph]])
        xb = xb0
        for _ in range(3):
            Pa, Pb = projections(unpack(p))
            xb, _ = resolve_swaps(xa, xb0, Pa, Pb)
            sol = least_squares(residuals, p, args=(xb,), loss="soft_l1", f_scale=3.0, x_scale="jac",
                                max_nfev=300)
            p = sol.x
        cost = sol.cost
        log(f"    candidate f=({fa:.0f},{fb:.0f}) inliers={n} -> refined f=({np.exp(p[0]):.0f},"
            f"{np.exp(p[1]):.0f}) cost={cost:.0f}")
        if best is None or cost < best[0]:
            best = (cost, p, xb)
    cost, p, xb = best
    cams = unpack(p)
    Pa, Pb = projections(cams)
    X = triangulate(xa, xb, Pa, Pb)
    e = reproj_error(X, xa, xb, Pa, Pb)
    L = norm(X[:, bone_idx[:, 0]] - X[:, bone_idx[:, 1]])
    cv = np.nanmedian(np.nanstd(L, 0) / nanmedian(L, 0))
    # camera B centre in A coords, angle between optical axes
    cb = -cams["R"].T @ cams["t"]
    axis_b = cams["R"].T @ [0, 0, 1]
    ang = np.degrees(np.arccos(np.clip(axis_b[2], -1, 1)))
    cams.update(R=cams["R"].tolist(), t=cams["t"].tolist(), cam_b_center=cb.tolist(),
                angle_between_cameras_deg=float(ang), reproj_median_px=float(np.nanmedian(e[np.isfinite(e)])),
                bone_length_cv=float(cv), frames_used=int(len(sel)), frames_both_visible=int(len(frames)))
    return cams


# ----------------------------------------------------------------------------- reconstruction
def reconstruct(KA, KB, cams, fps, conf=0.3):
    """All frames -> (T,17,3) in camera-A coordinates (|t| = 1 units), per-joint error, swap choice."""
    Pa, Pb = projections({**cams, "R": np.array(cams["R"]), "t": np.array(cams["t"])})
    xa = KA[..., :2].astype(float)
    xb = KB[..., :2].astype(float)
    xa[~(KA[..., 2] > conf)] = np.nan
    xb[~(KB[..., 2] > conf)] = np.nan
    xa = fix_lr_swaps(xa, fps)  # temporal consistency in view A; B is then matched to A
    xb, combo = resolve_swaps(xa, xb, Pa, Pb)
    X = triangulate(xa, xb, Pa, Pb)
    e = reproj_error(X, xa, xb, Pa, Pb)
    thr = max(12.0, 0.025 * max(cams["HA"], cams["WA"], cams["HB"], cams["WB"]))
    X[~(e < thr)] = np.nan
    return X, e, combo


def anatomical_lr(X, fps):
    """Left/right from anatomy, in the world frame (z up): facing = nose ahead of the shoulders, so the
    left shoulder/hip/ear must lie to the left of it. Fixes frames where the side-on camera (whose
    left and right joints overlap) labelled the whole side wrong. Returns fixed X and swap fraction."""
    X = X.copy()
    sho = (X[:, LSHO] + X[:, RSHO]) / 2
    face = (X[:, NOSE] - sho)[:, :2]
    left = np.stack([-face[:, 1], face[:, 0]], 1)
    left /= norm(left)[:, None] + 1e-9
    groups = [([LSHO, LELB, LWRI], [RSHO, RELB, RWRI], LSHO, RSHO),
              ([LHIP, LKNE, LANK], [RHIP, RKNE, RANK], LHIP, RHIP),
              ([LEYE, LEAR], [REYE, REAR], LEAR, REAR)]
    frac = []
    for L, R, a, b in groups:
        side = ((X[:, a] - X[:, b])[:, :2] * left).sum(1)
        # need a clear signal: joints at least 4 cm apart sideways; otherwise keep labels
        bad = side < -0.04 if a != LHIP else side < -0.03
        # hips follow the shoulders when the hip signal is weak (torso can't twist 180 degrees)
        X[np.ix_(bad, L + R)] = X[np.ix_(bad, R + L)]
        frac.append(float(np.mean(bad)))
    return X, frac


CHAINS = [(LSHO, LELB, LWRI), (RSHO, RELB, RWRI), (LHIP, LKNE, LANK), (RHIP, RKNE, RANK)]


def rigid_limbs(X):
    """Bones don't stretch: keep each limb segment's direction, set its length to the session median.
    Two-view triangulation noise mostly shows up as segment length changes (a wrist 'flying' off)."""
    X = X.copy()
    for a, b, c in CHAINS:
        for p, q in ((a, b), (b, c)):
            d = X[:, q] - X[:, p]
            L = norm(d)
            med = nanmedian(L)
            # a segment more than 35 % off its length is a bad triangulation: drop the far joint
            bad = np.abs(L / med - 1) > 0.35
            X[:, q] = X[:, p] + d / (L[:, None] + 1e-9) * med
            X[bad, q] = np.nan
            if q == b:
                X[bad, c] = np.nan
    return X


def smooth(X, fps):
    maxgap = max(2, int(0.25 * fps))
    w = odd(fps * 0.13)
    out = np.full_like(X, np.nan)
    V = np.full_like(X, np.nan)
    for j in range(X.shape[1]):
        for d in range(3):
            xi = interp_gaps(X[:, j, d], maxgap)
            out[:, j, d] = savgol_nan(xi, w, 2)
            V[:, j, d] = savgol_nan(xi, odd(fps * 0.1), 2, deriv=1, delta=1 / fps)
    return out, V


def body_height_units(X):
    est = [nanmedian(norm(X[:, a] - X[:, b])) / r for a, b, r in SEG_RATIOS]
    return float(np.nanmedian(est))


def to_world(X, height_m, fps):
    """Scale to metres from body height; floor = plane of planted ankles at z=0; z up; x = camera A's
    viewing direction projected on the floor. Returns X_world, (scale, Rw, origin)."""
    s = height_m / body_height_units(X)
    Xm = X * s
    up = np.array([0.0, -1.0, 0.0])  # camera A held roughly upright: image y points down
    ank = np.concatenate([Xm[:, LANK], Xm[:, RANK]])
    va = np.concatenate([norm(np.gradient(Xm[:, LANK], axis=0)), norm(np.gradient(Xm[:, RANK], axis=0))]) * fps
    pts = ank[(va < 0.3) & np.isfinite(ank).all(1)]
    if len(pts) < 30:
        pts = ank[np.isfinite(ank).all(1)]
    floor_from = "ankles"
    if len(pts) >= 30:
        # robust plane fit: drop the highest ankles (lifted feet) relative to the current up estimate
        for _ in range(3):
            h = pts @ up
            keep = h < np.percentile(h, 60)
            c = pts[keep].mean(0)
            n = np.linalg.svd(pts[keep] - c)[2][-1]
            if n @ up < 0:
                n = -n
            if np.degrees(np.arccos(np.clip(n @ up, -1, 1))) < 45:  # sane: floor can't be a wall
                up = n
        ank_h = np.percentile(pts @ up, 30)
    else:
        # feet (almost) never seen by both cameras: keep camera A's up and hang the floor below the head
        head = Xm[:, NOSE]
        hh = head[np.isfinite(head).all(1)] @ up
        if not len(hh):
            raise SystemExit("3D: too few joints triangulated (both cameras rarely see the same body parts)")
        ank_h = np.percentile(hh, 90) - 0.89 * height_m
        floor_from = "head height (feet not seen by both cameras): floor and up direction are rough"
    fwd = np.array([0.0, 0.0, 1.0]) - up * up[2]
    fwd /= np.linalg.norm(fwd)
    left = np.cross(up, fwd)
    Rw = np.stack([fwd, left, up])                    # rows: world x, y, z in camera-A coords
    hip = nanmedian((Xm[:, LHIP] + Xm[:, RHIP]) / 2, 0)
    origin = hip - up * (hip @ up - ank_h)            # floor point under the median hip position
    Xw = (Xm - origin) @ Rw.T
    Xw[..., 2] += 0.07                                 # ankle joint sits ~7 cm above the floor
    return Xw, dict(scale=float(s), Rw=Rw.tolist(), origin=origin.tolist(), floor_from=floor_from)


def camera_world_pose(cams, frame):
    """Camera centres and viewing directions in world coords (for the viewer)."""
    Rw, o, s = np.array(frame["Rw"]), np.array(frame["origin"]), frame["scale"]
    R, t = np.array(cams["R"]), np.array(cams["t"])
    out = []
    for C, ax in ((np.zeros(3), np.array([0, 0, 1.0])), (-R.T @ t, R.T @ [0, 0, 1.0])):
        cw = (C * s - o) @ Rw.T + [0, 0, 0.07]
        out.append(dict(center=cw.round(3).tolist(), axis=(ax @ Rw.T).round(3).tolist()))
    return out


# ----------------------------------------------------------------------------- 3D measurements
def _yaw(v):
    return np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def _unwrap_deg(a):
    ok = np.isfinite(a)
    out = a.copy()
    out[ok] = np.degrees(np.unwrap(np.radians(a[ok])))
    return out


def _angle3(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (norm(u) * norm(v) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def pd_fill(a):
    """Fill NaN gaps by holding neighbours, so gap edges don't look like peaks."""
    import pandas as pd
    return pd.Series(a).ffill().bfill().fillna(0).values


def _med(a, nd):
    a = [x for x in a if x is not None and np.isfinite(x)]
    return round(float(np.median(a)), nd) if a else None


def metrics(P, V, fps, height_m, stance=None, events=None):
    """P, V: (T,17,3) world metres, smoothed. Returns (summary dict, punches list, per-frame dict)."""
    T = len(P)
    t = np.arange(T) / fps
    present = np.isfinite(P[:, J_CAL, 0]).sum(1) >= 11
    com, q = center_of_mass(P)
    head = nanmean(np.stack([P[:, LEAR], P[:, REAR], P[:, NOSE]]), 0)
    sho, hip = (P[:, LSHO] + P[:, RSHO]) / 2, (P[:, LHIP] + P[:, RHIP]) / 2

    # facing direction on the floor: perpendicular to the shoulder line, pointing where the nose is
    sl = (P[:, RSHO] - P[:, LSHO])[:, :2]
    perp = np.stack([-sl[:, 1], sl[:, 0]], 1)
    nose_dir = (P[:, NOSE] - sho)[:, :2]
    sgn = np.sign((perp * nose_dir).sum(1))
    face = perp * sgn[:, None]
    face /= norm(face)[:, None] + 1e-9
    k = odd(fps)
    from .signals import roll
    face = np.stack([roll(face[:, 0], k, "median"), roll(face[:, 1], k, "median")], 1)
    face /= norm(face)[:, None] + 1e-9
    side = np.stack([-face[:, 1], face[:, 0]], 1)      # to the person's left

    # stance: which foot is forward along the facing direction
    dfoot = ((P[:, LANK] - P[:, RANK])[:, :2] * face).sum(1)
    if stance is None:
        stance = "orthodox" if np.nanmedian(dfoot) > 0 else "southpaw"
    lead = "L" if stance == "orthodox" else "R"
    rear = OTHER[lead]

    feet = (P[:, LANK] - P[:, RANK])[:, :2]
    stance_w = norm(feet)
    sho_w = norm(P[:, LSHO] - P[:, RSHO])
    # CoM over base of support: position along the rear-foot -> lead-foot segment (0 = rear, 1 = lead)
    a_lead, a_rear = P[:, SIDE[lead]["ank"], :2], P[:, SIDE[rear]["ank"], :2]
    seg = a_lead - a_rear
    u = ((com[:, :2] - a_rear) * seg).sum(1) / ((seg ** 2).sum(1) + 1e-9)
    rel_ = com[:, :2] - a_rear
    lat = np.abs(seg[:, 0] * rel_[:, 1] - seg[:, 1] * rel_[:, 0]) / (norm(seg) + 1e-9)
    inside = (u > -0.05) & (u < 1.05) & (lat < 0.15)

    knee = {X: _angle3(P[:, SIDE[X]["hip"]], P[:, SIDE[X]["kne"]], P[:, SIDE[X]["ank"]]) for X in "LR"}
    elbow = {X: _angle3(P[:, SIDE[X]["sho"]], P[:, SIDE[X]["elb"]], P[:, SIDE[X]["wri"]]) for X in "LR"}
    hip_yaw = _unwrap_deg(_yaw(P[:, RHIP] - P[:, LHIP]))
    sho_yaw = _unwrap_deg(_yaw(P[:, RSHO] - P[:, LSHO]))
    sep = (sho_yaw - hip_yaw + 180) % 360 - 180

    # punches: wrist speed peaks that end in an arm extension
    arm_len = {X: nanmedian(norm(P[:, SIDE[X]["sho"]] - P[:, SIDE[X]["elb"]])) +
               nanmedian(norm(P[:, SIDE[X]["elb"]] - P[:, SIDE[X]["wri"]])) for X in "LR"}
    sp_ = {}
    ext_ = {}
    for X in "LR":
        rel_v = V[:, SIDE[X]["wri"]] - (V[:, LSHO] + V[:, RSHO]) / 2   # hand speed relative to the torso
        sp_[X] = np.nan_to_num(norm(rel_v))
        ext_[X] = norm(P[:, SIDE[X]["wri"]] - P[:, SIDE[X]["sho"]]) / arm_len[X]
    # candidates: (peak-extension frame, hand, 2D event or None)
    cands = []
    if events is None:
        for X in "LR":
            # same rule as the 2D detector: punches are peaks of the arm-extension curve
            pk, _ = find_peaks(pd_fill(ext_[X]), height=0.7, prominence=0.3, distance=max(1, int(0.2 * fps)))
            cands += [(int(ip), X, None) for ip in pk]
    else:
        for ev in events:
            X = ev["hand"]
            a = max(0, int(round((ev.get("t_onset", ev["t"] - 0.15) - 0.05) * fps)))
            b = min(T - 1, int(round((ev.get("t_end", ev["t"] + 0.2) + 0.05) * fps)))
            seg = ext_[X][a:b + 1]
            ip = a + int(np.nanargmax(seg)) if np.isfinite(seg).any() else int(round(ev["t"] * fps))
            cands.append((min(ip, T - 1), X, ev))
    punches = []
    for ip, X, ev in cands:
        s_, e_, w_ = SIDE[X]["sho"], SIDE[X]["elb"], SIDE[X]["wri"]
        sp, ext = sp_[X], ext_[X]
        w0 = max(0, ip - int(0.3 * fps))
        ok3d = bool(np.isfinite(ext[ip]) and np.isfinite(P[w0:ip + 1, w_]).all())
        if ev is None and (not ok3d or sp[w0:ip + 1].max() < 2.0):
            continue  # slow reach, not a punch
        i = w0 + int(np.argmax(sp[w0:ip + 1]))                # moment of peak hand speed
        i0 = max(0, i - int(0.25 * fps))
        kind = None
        if ok3d:
            d = P[ip, w_] - P[ip, s_]
            path = P[i0:ip + 1, w_]
            sweep = np.nan_to_num(np.abs(np.diff(path[:, :2], axis=0) @ side[ip]).sum())
            push = np.nan_to_num(np.abs(np.diff(path[:, :2], axis=0) @ face[ip]).sum())
            rise = np.nan_to_num(path[-1, 2] - path[0, 2])
            el = float(elbow[X][ip])
            if rise > 0.18 and rise > 0.8 * push and d[2] > -0.15:
                kind = "uppercut"
            elif el < 130 and sweep > 0.9 * push:
                kind = "hook"
            else:
                kind = "jab" if X == lead else "cross"
        if ev is not None:   # 2D names: jab, cross, lead hook, rear uppercut, ...
            k2 = str(ev.get("name", "")).split()[-1] if ev.get("name") else None
            kind = k2 if (k2 and (kind is None or ev.get("both_views"))) else (kind or k2 or "punch")
        o = OTHER[X]
        guard = P[ip, SIDE[o]["wri"], 2] - P[ip, NOSE, 2]
        fin = lambda *ix: all(np.isfinite(np.asarray(v)).all() for v in ix)  # noqa: E731
        punches.append(dict(
            t=round(float(t[ip]), 3), hand=X, type=kind, measured_3d=ok3d,
            views=ev.get("views") if ev else "3d",
            speed_ms=round(float(sp[i]), 2) if ok3d else None,
            extension=round(float(ext[ip]), 2) if ok3d else None,
            elbow_deg=round(float(elbow[X][ip]), 0) if ok3d else None,
            forward_m=round(float((P[ip, w_] - P[ip, s_])[:2] @ face[ip]), 2) if ok3d else None,
            hip_rot_deg=round(float(np.abs(hip_yaw[ip] - hip_yaw[i0])), 0) if fin(hip_yaw[[i0, ip]]) else None,
            sho_rot_deg=round(float(np.abs(sho_yaw[ip] - sho_yaw[i0])), 0) if fin(sho_yaw[[i0, ip]]) else None,
            other_hand_vs_nose_m=round(float(guard), 2) if fin(guard) else None,
            guard_dropped=bool(fin(guard) and guard < -0.28),
            com_shift_m=round(float((com[ip, :2] - com[i0, :2]) @ face[ip]), 2) if fin(com[[i0, ip]]) else None,
            lean_m=round(float((head[ip, :2] - (P[ip, LANK, :2] + P[ip, RANK, :2]) / 2) @ face[ip]), 2)
            if fin(head[ip], P[ip, LANK], P[ip, RANK]) else None))
    punches.sort(key=lambda p: p["t"])

    def q3(a, nd=2):
        a = a[np.isfinite(a)]
        if not len(a):
            return None
        return [round(float(x), nd) for x in np.percentile(a, [25, 50, 75])]

    act = present
    by_type = {}
    for p in punches:
        by_type.setdefault(p["type"], []).append(p)
    summary = dict(
        frames=T, seconds=round(T / fps, 1), tracked_3d=round(float(present.mean()), 3),
        stance=stance, height_m=height_m,
        stance_width_m=q3(stance_w[act]), stance_width_vs_shoulders=q3((stance_w / sho_w)[act]),
        com_height_m=q3(com[act, 2]), com_height_vs_height=q3(com[act, 2] / height_m),
        com_over_base=round(float(np.mean(inside[act & np.isfinite(u)])), 3) if (act & np.isfinite(u)).any() else None,
        com_position_rear0_lead1=q3(u[act]),
        weight_on_lead_pct=round(float(np.clip(np.nanmedian(u[act]), 0, 1) * 100), 0) if np.isfinite(u[act]).any() else None,
        head_height_range_m=round(float(np.nanpercentile(head[act, 2], 95) - np.nanpercentile(head[act, 2], 5)), 2) if act.any() else None,
        head_floor_travel_m=round(float(np.nansum(norm(np.diff(head[act, :2], axis=0)))), 1) if act.sum() > 1 else None,
        lead_knee_deg=q3(knee[lead][act], 0), rear_knee_deg=q3(knee[rear][act], 0),
        hip_shoulder_separation_deg=q3(np.abs(sep[act]), 0),
        punches=len(punches),
        punches_measured_3d=int(sum(p["measured_3d"] for p in punches)),
        by_type={k: dict(n=len(v), speed_ms=_med([p["speed_ms"] for p in v], 1),
                         extension=_med([p["extension"] for p in v], 2),
                         hip_rot_deg=round(float(np.nanmedian([p["hip_rot_deg"] if p["hip_rot_deg"] is not None else np.nan for p in v])), 0),
                         guard_dropped_pct=round(100 * float(np.mean([p["guard_dropped"] for p in v])), 0))
                 for k, v in sorted(by_type.items())},
    )
    per_frame = dict(com=com, face=face, inside=inside, u=u, stance_w=stance_w, hip_yaw=hip_yaw,
                     sho_yaw=sho_yaw, knee_L=knee["L"], knee_R=knee["R"], elbow_L=elbow["L"], elbow_R=elbow["R"])
    return summary, punches, per_frame


# ----------------------------------------------------------------------------- 2D event fusion
def fuse_events(csv_a, csv_b, merge_s=0.15):
    """Union of the two cameras' 2D punch detections. Each camera misses punches the other sees
    (foreshortened straight punches, blur, the far arm), so the union is the event list; a punch
    seen by both is one event. Returns dicts with t, t_onset, t_end, hand, name, views."""
    import pandas as pd
    evs = []
    for cam, f in (("A", csv_a), ("B", csv_b)):
        if f is None or not f.exists():
            continue
        d = pd.read_csv(f)
        for _, r in d.iterrows():
            evs.append(dict(t=float(r["t"]), t_onset=float(r.get("t_onset", r["t"] - 0.15)),
                            t_end=float(r.get("t_end", r["t"] + 0.2)), hand=str(r["hand"]),
                            name=str(r.get("name", r.get("type", "punch"))), views=cam))
    evs.sort(key=lambda e: e["t"])
    out = []
    for e in evs:
        prev = out[-1] if out else None
        if prev and prev["views"] != e["views"] and abs(e["t"] - prev["t"]) < merge_s and \
                (e["hand"] == prev["hand"] or abs(e["t"] - prev["t"]) < 0.1):
            prev.update(views="AB", both_views=True, t_onset=min(prev["t_onset"], e["t_onset"]),
                        t_end=max(prev["t_end"], e["t_end"]))
            if prev["hand"] != e["hand"]:
                prev["hand_disagree"] = True   # keep A's (side view has the whole body more often)
            continue
        out.append(dict(e))
    return out


# ----------------------------------------------------------------------------- pipeline entry
def run(poses_a, poses_b, out, height_m=1.75, n_people=1, person=("A", "A"), stance=None,
        log=print, video_a=None, video_b=None, punches_a=None, punches_b=None):
    from . import identify
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    Ds = [dict(np.load(p, allow_pickle=False)) for p in (poses_a, poses_b)]
    fps = float(Ds[0]["fps"]) / int(Ds[0]["stride"])
    Ks = []
    for D, lab in zip(Ds, person):
        people = identify.assign(D, n_people)
        p = next((q for q in people if q["label"] == lab), people[0])
        Ks.append(p["K"])
    T = min(len(Ks[0]), len(Ks[1]))
    KA, KB = Ks[0][:T], Ks[1][:T]
    size_a = (int(Ds[0]["W"]), int(Ds[0]["H"]))
    size_b = (int(Ds[1]["W"]), int(Ds[1]["H"]))
    log("    calibrating cameras from the body...")
    cams = calibrate(KA, KB, size_a, size_b, log=log)
    log(f"    cameras {cams['angle_between_cameras_deg']:.0f} deg apart, reprojection "
        f"{cams['reproj_median_px']:.1f} px, bone length variation {cams['bone_length_cv'] * 100:.1f} %")
    if cams["angle_between_cameras_deg"] < 12:
        log("    WARNING: the cameras look from almost the same direction; depth will be poor.")
    X, err, combo = reconstruct(KA, KB, cams, fps)
    Xw, frame = to_world(X, height_m, fps)
    Xw, lr_fix = anatomical_lr(Xw, fps)
    Xw = fix_lr_swaps(Xw, fps)
    Xw = rigid_limbs(Xw)
    if frame["floor_from"] != "ankles":
        log("    WARNING: " + frame["floor_from"])
    P, V = smooth(Xw, fps)
    events = fuse_events(punches_a, punches_b) if (punches_a or punches_b) else None
    if events is not None:
        log(f"    punches from both cameras' 2D detections: {len(events)} "
            f"({sum(e['views'] == 'AB' for e in events)} seen by both)")
    summary, punches, pf = metrics(P, V, fps, height_m, stance, events)
    summary["punch_source"] = "2D detections of both cameras, measured in 3D" if events is not None else "3D"
    summary["calibration"] = {k: v for k, v in cams.items() if k not in ("R", "t")}
    summary["floor_from"] = frame["floor_from"]
    summary["lr_fixed_by_anatomy_pct"] = [round(100 * f, 1) for f in lr_fix]
    summary["views_swapped_lr_pct"] = round(float((combo > 0).mean() * 100), 1)
    cams_w = camera_world_pose(cams, frame)

    np.savez_compressed(out / "skeleton3d.npz", P=P.astype(np.float32), raw=Xw.astype(np.float32),
                        err=np.nan_to_num(err, posinf=1e4).astype(np.float32), fps=fps)
    rows = {"t": np.round(np.arange(T) / fps, 4)}
    for j, n in enumerate(KP_NAMES):
        for d, ax in enumerate("xyz"):
            rows[f"{n}_{ax}"] = np.round(P[:, j, d], 4)
    for d, ax in enumerate("xyz"):
        rows[f"com_{ax}"] = np.round(pf["com"][:, d], 4)
    pd.DataFrame(rows).to_csv(out / "skeleton3d.csv.gz", index=False)
    (out / "calibration.json").write_text(json.dumps(_clean(dict(cameras=cams, world=frame, cameras_world=cams_w)), indent=1))
    (out / "summary3d.json").write_text(json.dumps(_clean(dict(summary=summary, punches=punches)), indent=1))
    write_viewer(out / "viewer.html", P, pf, punches, cams_w, fps, summary, video_a, video_b)
    write_report(out / "report3d.md", summary, punches)
    snapshot(out / "pose_check.png", P, cams_w, fps)
    return summary, punches


# ----------------------------------------------------------------------------- outputs
def _clean(o):
    """NaN/inf -> None so the JSON is strict."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def write_report(path, S, punches):
    c = S["calibration"]
    L = [f"# 3D analysis ({S['seconds']} s, {S['punches']} punches)", "",
         "Two cameras, self-calibrated from the body. Lengths are scaled to the given height "
         f"({S['height_m']} m); expect a few cm of error. Joints seen by one camera only are left out.", "",
         "## Calibration",
         f"- cameras {c['angle_between_cameras_deg']:.0f} degrees apart; median reprojection error "
         f"{c['reproj_median_px']:.1f} px; bone lengths vary {c['bone_length_cv'] * 100:.1f} % frame to frame",
         f"- body reconstructed in 3D in {S['tracked_3d'] * 100:.0f} % of frames", "",
         "## Stance and balance",
         f"- stance: {S['stance']}",
         f"- stance width (median): {S['stance_width_m'][1] if S['stance_width_m'] else '-'} m "
         f"({S['stance_width_vs_shoulders'][1] if S['stance_width_vs_shoulders'] else '-'} x shoulder width)",
         f"- centre of mass height: {S['com_height_m'][1] if S['com_height_m'] else '-'} m "
         f"({S['com_height_vs_height'][1] if S['com_height_vs_height'] else '-'} x body height)",
         f"- weight on the lead foot (CoM position between feet): {S['weight_on_lead_pct']} %",
         f"- CoM over the base of support: {S['com_over_base'] * 100 if S['com_over_base'] is not None else 0:.0f} % of the time",
         f"- knee angles (median): lead {S['lead_knee_deg'][1] if S['lead_knee_deg'] else '-'} deg, "
         f"rear {S['rear_knee_deg'][1] if S['rear_knee_deg'] else '-'} deg",
         f"- head: {S['head_height_range_m']} m up/down range, {S['head_floor_travel_m']} m travelled over the floor",
         "", "## Punches (3D)", "",
         "| type | n | median hand speed m/s | extension | hip turn deg | other hand dropped |",
         "|---|---|---|---|---|---|"]
    for k, v in S["by_type"].items():
        L.append(f"| {k} | {v['n']} | {v['speed_ms']} | {v['extension']} | {v['hip_rot_deg']} | {v['guard_dropped_pct']:.0f} % |")
    L += ["", "Hand speed is relative to the torso; extension is shoulder-to-wrist distance over arm length."]
    path.write_text("\n".join(L) + "\n")


VIEWER = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>3D skeleton</title>
<meta name="claude:search" content="Interactive 3D stick-figure replay of a boxing session reconstructed from two camera angles. Drag to rotate the skeleton, scrub or play it in step with both videos, and click a punch in the table to jump to it. Shows stance width, centre of mass, balance and per-punch speed, extension and hip turn, like a motion-capture viewer.">
<style>
:root{--bg:#f6f5f1;--fg:#1c1c1a;--mut:#6b6a64;--line:#d9d6cc;--a:#d9480f;--b:#1971c2;--com:#2b8a3e}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#141413;--fg:#ecebe6;--mut:#9a988f;--line:#34332f}}
:root[data-theme=dark]{--bg:#141413;--fg:#ecebe6;--mut:#9a988f;--line:#34332f}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{padding:12px 16px;border-bottom:1px solid var(--line)}h1{font-size:17px;margin:0}
.sub{color:var(--mut);font-size:12.5px}
main{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:12px;padding:12px}
@media(max-width:860px){main{grid-template-columns:1fr}}
#cv{width:100%;aspect-ratio:4/3;background:transparent;border:1px solid var(--line);border-radius:8px;touch-action:none;cursor:grab}
.vids{display:grid;grid-template-columns:1fr 1fr;gap:8px}.vids video{width:100%;border-radius:8px;background:#000}
.ctl{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:8px 0}
button,select{font:inherit;padding:5px 10px;border:1px solid var(--line);border-radius:6px;background:transparent;color:var(--fg);cursor:pointer}
input[type=range]{flex:1;min-width:160px}
table{border-collapse:collapse;font-size:12.5px;width:100%}td,th{padding:3px 6px;border-bottom:1px solid var(--line);text-align:left}
th{color:var(--mut);font-weight:500}tr.p{cursor:pointer}tr.p:hover{background:color-mix(in srgb,var(--fg) 6%,transparent)}
.stat{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px;margin:8px 0}
.stat div{border:1px solid var(--line);border-radius:8px;padding:6px 8px}.stat b{display:block;font-size:16px}
.stat span{color:var(--mut);font-size:12px}#hud{font-variant-numeric:tabular-nums;color:var(--mut);font-size:12.5px}
.leg{font-size:12px;color:var(--mut)}.leg i{display:inline-block;width:10px;height:3px;margin:0 4px 2px 8px;vertical-align:middle}
</style></head><body>
<header><h1>3D skeleton from two cameras</h1>
<div class="sub">Drag to rotate, scroll to zoom. Scale from body height; estimates, not lab measurements.</div></header>
<main><section>
<canvas id="cv"></canvas>
<div class="ctl"><button id="play">Play</button><input id="seek" type="range" min="0" value="0" step="1">
<select id="rate"><option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="1" selected>1x</option></select>
<label><input type="checkbox" id="trail" checked> hand trails</label>
<button id="cam">View: free</button></div>
<div id="hud"></div>
<div class="leg"><i style="background:var(--a)"></i>left<i style="background:var(--b)"></i>right<i style="background:var(--com)"></i>centre of mass on floor</div>
</section><section>
<div class="vids"><video id="va" muted playsinline preload="auto"></video><video id="vb" muted playsinline preload="auto"></video></div>
<div class="stat" id="stats"></div>
<table id="pt"><thead><tr><th>t</th><th>punch</th><th>speed</th><th>ext.</th><th>hip turn</th><th>guard</th></tr></thead><tbody></tbody></table>
</section></main>
<script>
const D=__DATA__;
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
const N=D.T, fps=D.fps, J=17;
const EDGES=D.edges;
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
let yaw=-0.6,pitch=0.35,zoom=1,frame=0,playing=false,last=null,camMode=0;
const va=document.getElementById('va'),vb=document.getElementById('vb');
if(D.video_a){va.src=D.video_a;vb.src=D.video_b;}else{document.querySelector('.vids').style.display='none'}
const seek=document.getElementById('seek');seek.max=N-1;
function P(f,j){const o=(f*J+j)*3;const x=D.P[o];return x===null||x===undefined?null:[x/1000,D.P[o+1]/1000,D.P[o+2]/1000]}
function resize(){const r=cv.getBoundingClientRect(),d=devicePixelRatio||1;cv.width=r.width*d;cv.height=r.height*d}
addEventListener('resize',()=>{resize();draw()});resize();
const ctr=D.center;
function proj(p){let x=p[0]-ctr[0],y=p[1]-ctr[1],z=p[2]-ctr[2];
 const cy=Math.cos(yaw),sy=Math.sin(yaw);let x1=cy*x+sy*y,y1=-sy*x+cy*y;
 const cp=Math.cos(pitch),sp=Math.sin(pitch);let z1=cp*z-sp*y1,d=sp*z+cp*y1;
 const s=Math.min(cv.width,cv.height)*0.32*zoom,dist=6;const k=s*dist/(dist+d);
 return [cv.width/2+x1*k,cv.height*0.55-z1*k,d]}
function line(a,b,c,w){if(!a||!b)return;const p=proj(a),q=proj(b);ctx.strokeStyle=c;ctx.lineWidth=w;ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.stroke()}
function draw(){const d=devicePixelRatio||1;ctx.clearRect(0,0,cv.width,cv.height);
 const lc=css('--line'),fg=css('--fg'),A=css('--a'),B=css('--b'),G=css('--com');
 // floor grid
 for(let i=-3;i<=3;i++){line([i*0.5+ctr[0],-1.5+ctr[1],0],[i*0.5+ctr[0],1.5+ctr[1],0],lc,1*d);line([-1.5+ctr[0],i*0.5+ctr[1],0],[1.5+ctr[0],i*0.5+ctr[1],0],lc,1*d)}
 // cameras
 D.cams.forEach((c,i)=>{const p=c.center,a=c.axis;line(p,[p[0]+a[0]*0.4,p[1]+a[1]*0.4,p[2]+a[2]*0.4],css('--mut'),2*d);
  const q=proj(p);ctx.fillStyle=css('--mut');ctx.font=(12*d)+'px system-ui';ctx.fillText('cam '+'AB'[i],q[0]+4,q[1]-4)});
 const f=frame;
 // trails
 if(document.getElementById('trail').checked){[[9,A],[10,B]].forEach(([j,c])=>{ctx.globalAlpha=0.45;
  for(let k=Math.max(0,f-12);k<f;k++)line(P(k,j),P(k+1,j),c,2*d);ctx.globalAlpha=1})}
 // CoM shadow + feet line
 const com=D.com[f];if(com){const g=[com[0]/1000,com[1]/1000,0];line(g,[com[0]/1000,com[1]/1000,com[2]/1000],G,1*d);
  const p=proj(g);ctx.fillStyle=G;ctx.beginPath();ctx.arc(p[0],p[1],5*d,0,7);ctx.fill()}
 line(P(f,15)&&[P(f,15)[0],P(f,15)[1],0],P(f,16)&&[P(f,16)[0],P(f,16)[1],0],G,2*d);
 // skeleton
 EDGES.forEach(([a,b])=>{const c=(a%2===1&&b%2===1&&a>4)?A:(a%2===0&&b%2===0&&a>4)?B:fg;line(P(f,a),P(f,b),c,3.5*d)});
 const h=P(f,0);if(h){const p=proj(h);ctx.strokeStyle=fg;ctx.lineWidth=2*d;ctx.beginPath();ctx.arc(p[0],p[1],0.11*Math.min(cv.width,cv.height)*0.32*zoom,0,7);ctx.stroke()}
 const pu=D.punches.find(p=>Math.abs(p.t*fps-f)<fps*0.2);
 document.getElementById('hud').textContent=`t ${(f/fps).toFixed(2)} s  ·  frame ${f}`+(pu?`  ·  ${pu.type} (${pu.hand}) ${pu.speed_ms} m/s`:'');
 seek.value=f}
function setFrame(f,fromVideo){frame=Math.max(0,Math.min(N-1,Math.round(f)));if(!fromVideo&&D.video_a){const t=frame/fps;
 if(Math.abs(va.currentTime-t)>0.05)va.currentTime=t;if(Math.abs(vb.currentTime-t)>0.05)vb.currentTime=t}draw()}
function tick(ts){if(!playing)return;const r=+document.getElementById('rate').value;
 if(D.video_a&&va.readyState>=2){setFrame(va.currentTime*fps,true);if(Math.abs(vb.currentTime-va.currentTime)>0.08)vb.currentTime=va.currentTime}
 else{if(last!==null)frame+=(ts-last)/1000*fps*r;if(frame>=N-1)frame=0;setFrame(frame,true)}
 last=ts;requestAnimationFrame(tick)}
document.getElementById('play').onclick=e=>{playing=!playing;e.target.textContent=playing?'Pause':'Play';last=null;
 const r=+document.getElementById('rate').value;if(D.video_a){[va,vb].forEach(v=>{v.playbackRate=r;playing?v.play().catch(()=>{}):v.pause()})}
 if(playing)requestAnimationFrame(tick)};
document.getElementById('rate').onchange=e=>{[va,vb].forEach(v=>v.playbackRate=+e.target.value)};
seek.oninput=e=>setFrame(+e.target.value);
document.getElementById('cam').onclick=e=>{camMode=(camMode+1)%3;
 if(camMode>0){const c=D.cams[camMode-1];yaw=Math.atan2(-c.axis[0],c.axis[1]);pitch=0.15}
 e.target.textContent='View: '+['free','cam A','cam B'][camMode];draw()};
let drag=null;cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};
cv.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*0.01;pitch=Math.max(-0.2,Math.min(1.5,pitch+(e.clientY-drag[1])*0.01));drag=[e.clientX,e.clientY];draw()};
cv.onpointerup=()=>drag=null;cv.onwheel=e=>{e.preventDefault();zoom*=Math.exp(-e.deltaY*0.001);draw()};
const S=D.summary,st=document.getElementById('stats');
const m=(a)=>a?a[1]:'–';
[[`${m(S.stance_width_m)} m`,'stance width'],[`${m(S.com_height_m)} m`,'centre of mass height'],
 [`${S.weight_on_lead_pct??'–'} %`,'weight on lead foot'],[`${S.com_over_base!=null?Math.round(S.com_over_base*100):'–'} %`,'CoM over base'],
 [`${S.head_height_range_m??'–'} m`,'head up/down range'],[`${S.punches}`,'punches (3D)'],
 [`${Math.round(S.calibration.angle_between_cameras_deg)}°`,'angle between cameras'],[`${S.calibration.reproj_median_px.toFixed(1)} px`,'reprojection error']]
 .forEach(([v,l])=>{st.insertAdjacentHTML('beforeend',`<div><b>${v}</b><span>${l}</span></div>`)});
const tb=document.querySelector('#pt tbody');
D.punches.forEach(p=>{const tr=document.createElement('tr');tr.className='p';
 tr.innerHTML=`<td>${p.t.toFixed(1)}</td><td>${p.type} (${p.hand})</td><td>${p.speed_ms}</td><td>${Math.round(p.extension*100)}%</td><td>${p.hip_rot_deg??'–'}°</td><td>${p.guard_dropped?'dropped':'ok'}</td>`;
 tr.onclick=()=>setFrame(p.t*fps-fps*0.4);tb.appendChild(tr)});
setFrame(0);
</script></body></html>
"""


def write_viewer(path, P, pf, punches, cams_w, fps, summary, video_a=None, video_b=None):
    q = np.round(P * 1000)
    flat = [None if not np.isfinite(v) else int(v) for v in q.ravel()]
    com = [None if not np.isfinite(c).all() else [int(round(x * 1000)) for x in c] for c in pf["com"]]
    center = nanmedian(nanmedian(P, 0), 0)
    center = [float(center[0]), float(center[1]), 0.9]
    data = dict(T=len(P), fps=fps, P=flat, com=com, edges=EDGES, punches=punches, cams=cams_w,
                summary=summary, center=center, video_a=video_a, video_b=video_b)
    path.write_text(VIEWER.replace("__DATA__", json.dumps(_clean(data), separators=(",", ":"), default=float)))


def snapshot(path, P, cams_w, fps, n=4):
    """Static check image: n evenly spaced frames, each seen from the front and from above."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = np.where(np.isfinite(P[:, J_CAL, 0]).sum(1) >= 12)[0]
    if not len(ok):
        return
    frames = ok[np.linspace(0, len(ok) - 1, n + 2).astype(int)[1:-1]]
    fig = plt.figure(figsize=(4 * n, 8))
    for k, f in enumerate(frames):
        for r, (elev, azim, lab) in enumerate(((10, -60, "3/4 view"), (89, -90, "from above"))):
            ax = fig.add_subplot(2, n, r * n + k + 1, projection="3d")
            for a, b in EDGES:
                c = "tab:orange" if (a % 2 and b % 2 and a > 4) else "tab:blue" if (a % 2 == 0 and b % 2 == 0 and a > 4) else "k"
                ax.plot(*P[f, [a, b]].T, c=c, lw=2)
            for i, cw in enumerate(cams_w):
                ax.scatter(*cw["center"], c="gray", marker="^")
                ax.text(*cw["center"], "AB"[i], color="gray")
            ctr = nanmedian(P[f], 0)
            ax.set_xlim(ctr[0] - 1.2, ctr[0] + 1.2)
            ax.set_ylim(ctr[1] - 1.2, ctr[1] + 1.2)
            ax.set_zlim(0, 2.2)
            ax.set_box_aspect((1, 1, 2.2 / 2.4))
            ax.view_init(elev, azim)
            ax.set_title(f"t={f / fps:.1f}s {lab}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)
