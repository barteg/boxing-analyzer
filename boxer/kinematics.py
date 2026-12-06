"""Stage 3: smoothing, body scale, centre of mass, balance, stance, guard, angles.

All geometry is in the 2D image plane. "H" = the person's standing height in pixels, estimated
per frame from limb lengths, so values like 0.25 H are camera-distance independent.
"""
import numpy as np
import pandas as pd
from .skeleton import *  # noqa: F401,F403
from .signals import (odd, interp_gaps, savgol_nan, roll, fill, nanmedian, nanmean, angle, norm)

CONF = 0.3
GUARD_TOL = 0.12   # wrist may sit this far (x height) below the chin: the glove extends ~0.15 H above the wrist


def _mid(P, a, b):
    return (P[:, a] + P[:, b]) / 2


def center_of_mass(P):
    """Segmental CoM (de Leva). Returns (T,2) com and (T,) fraction of body mass visible."""
    ears = nanmean(np.stack([P[:, LEAR], P[:, REAR]]), 0)
    head = np.where(np.isnan(ears), P[:, NOSE], ears)
    sho, hip = _mid(P, LSHO, RSHO), _mid(P, LHIP, RHIP)
    segs = [(head, MASS["head"]), (sho + COM_POS["trunk"] * (hip - sho), MASS["trunk"])]
    for X in "LR":
        s = SIDE[X]
        S_, E_, W_ = P[:, s["sho"]], P[:, s["elb"]], P[:, s["wri"]]
        Hp, K_, A_ = P[:, s["hip"]], P[:, s["kne"]], P[:, s["ank"]]
        segs += [(S_ + COM_POS["uarm"] * (E_ - S_), MASS["uarm"]),
                 (E_ + COM_POS["farm"] * (W_ - E_), MASS["farm"]),
                 (W_ + COM_POS["hand"] * (W_ - E_), MASS["hand"]),
                 (Hp + COM_POS["thigh"] * (K_ - Hp), MASS["thigh"]),
                 (K_ + COM_POS["shank"] * (A_ - K_), MASS["shank"]),
                 (A_, MASS["foot"])]
    pts = np.stack([s[0] for s in segs])            # (S,T,2)
    m = np.array([s[1] for s in segs])
    valid = ~np.isnan(pts).any(-1)
    w = m[:, None] * valid
    com = np.nansum(np.nan_to_num(pts) * w[..., None], 0) / np.maximum(w.sum(0), 1e-9)[:, None]
    q = w.sum(0) / m.sum()
    com[q < 0.8] = np.nan
    return com, q


LIMB_PAIRS = [([LELB, LWRI], [RELB, RWRI]), ([LKNE, LANK], [RKNE, RANK])]


def fix_lr_swaps(xy, fps, max_run_s=0.7):
    """Pose models often flip left/right limbs for a frame or two (esp. the occluded far arm in
    side-on views). Re-label each limb pair by temporal continuity (constant-velocity prediction);
    long 'swapped' runs are reverted since the raw label is right most of the time."""
    xy = xy.copy()
    T = len(xy)
    reset_gap = int(0.5 * fps)
    for A, B in LIMB_PAIRS:
        idx = A + B
        state = np.zeros(T, bool)          # True = labels swapped relative to raw
        prev = prev2 = None
        last_t = -10 ** 9
        for t in range(T):
            cur = xy[t, idx]
            if np.isnan(cur).all():
                continue
            if prev is None or t - last_t > reset_gap:
                prev, prev2, last_t = cur.copy(), None, t
                continue
            pred = prev if prev2 is None else prev + 0.5 * (prev - prev2)
            pred = np.where(np.isnan(pred), prev, pred)
            sw = np.concatenate([cur[2:], cur[:2]])
            ck = nanmean(norm(cur - pred))
            cs = nanmean(norm(sw - pred))
            if not np.isnan(ck) and not np.isnan(cs) and cs < 0.6 * ck:
                state[t] = True
                cur = sw
            filled = np.where(np.isnan(cur), prev, cur)
            prev2, prev, last_t = prev, filled, t
        for s, e in _runs(state):
            if e - s > max_run_s * fps:
                state[s:e] = False
        sw_t = np.where(state)[0]
        if len(sw_t):
            tmp = xy[sw_t][:, A].copy()
            xy[sw_t[:, None], A] = xy[sw_t][:, B]
            xy[sw_t[:, None], B] = tmp
    return xy


def _runs(mask):
    from .signals import runs
    return runs(mask)


def body_jumps(K, max_jump=0.35):
    """Frames where this person's whole skeleton teleports (identity swap in a clinch, missed cut).
    Torso centre moving more than max_jump body heights between neighbouring detections."""
    ok = K[..., 2] >= CONF
    tor = np.where(ok[:, [LSHO, RSHO, LHIP, RHIP], None], K[:, [LSHO, RSHO, LHIP, RHIP], :2], np.nan)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        ctr = np.nanmean(tor, 1)
        sho, hip = np.nanmean(tor[:, :2], 1), np.nanmean(tor[:, 2:], 1)
    Hest = pd.Series(np.linalg.norm(sho - hip, axis=1) / 0.30).rolling(61, center=True, min_periods=5).median().values
    jump = np.zeros(len(K), bool)
    last = None
    for i in range(len(K)):
        if np.isnan(ctr[i]).any() or np.isnan(Hest[i]):
            continue
        if last is not None and i - last <= 3 and np.linalg.norm(ctr[i] - ctr[last]) > max_jump * Hest[i] * (i - last):
            jump[i] = True
        last = i
    return jump


def prep(K, fps, cuts=None):
    """Clean keypoints of one person: (T,17,3) with NaN when absent.
    With camera cuts, every shot is processed on its own: no smoothing, velocity or body scale across a cut."""
    T = len(K)
    cuts = (np.zeros(T, bool) if cuts is None else np.asarray(cuts, bool)) | body_jumps(K)
    if not np.any(cuts):
        out = _prep_shot(K, fps)
        out["cut"] = np.zeros(T, bool)
        return out
    from .scenes import segments
    parts = [_prep_shot(K[a:z], fps) for a, z in segments(cuts)]
    out = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    out["cut"] = np.asarray(cuts, bool)
    return out


def _prep_shot(K, fps):
    """prep() for one continuous camera shot."""
    xy = K[..., :2].astype(float).copy()
    xy[~(K[..., 2] >= CONF)] = np.nan
    xy = fix_lr_swaps(xy, fps)
    maxgap = max(2, int(0.4 * fps))
    wp, wv = odd(fps * 0.13), odd(fps * 0.2)
    P = np.full_like(xy, np.nan)
    V = np.full_like(xy, np.nan)
    for j in range(17):
        for d in range(2):
            xi = interp_gaps(xy[:, j, d], maxgap)
            P[:, j, d] = savgol_nan(xi, wp, 2)
            V[:, j, d] = savgol_nan(xi, wv, 2, deriv=1, delta=1 / fps)
    win = int(2 * fps)
    ests = [roll(norm(P[:, a] - P[:, b]), win, "q90") / r for a, b, r in SEG_RATIOS]
    Hs = fill(roll(nanmedian(np.vstack(ests), 0), win, "median"))
    present = (~np.isnan(P[..., 0])).sum(1) >= 9
    com, comq = center_of_mass(P)
    com[~present] = np.nan
    vcom = np.stack([savgol_nan(com[:, d], wv, 2, deriv=1, delta=1 / fps) for d in range(2)], 1)
    return dict(P=P, V=V, H=Hs, com=com, vcom=vcom, present=present)


def features(me, opp, t, fps, height_m, lead_hand="L"):
    P, V, H, com = me["P"], me["V"], me["H"], me["com"]
    T = len(P)
    mpp = height_m / H
    sho, hip = _mid(P, LSHO, RSHO), _mid(P, LHIP, RHIP)
    vhip = _mid(V, LHIP, RHIP)

    # facing direction (+1 = facing image-right)
    s = np.full(T, np.nan)
    if opp is not None:
        dx = opp["com"][:, 0] - com[:, 0]
        s = np.where(np.abs(dx) > 0.05 * H, np.sign(dx), np.nan)
    nd = P[:, NOSE, 0] - sho[:, 0]
    s = np.where(np.isnan(s), np.where(np.abs(nd) > 0.03 * H, np.sign(nd), np.nan), s)
    s = pd.Series(roll(s, odd(fps * 0.5), "median")).ffill().bfill().fillna(1).values
    s = np.where(s >= 0, 1.0, -1.0)

    # feet: label-free -- whichever ankle is further towards the facing direction is "front"
    d = (P[:, LANK, 0] - P[:, RANK, 0]) * s
    Lfront = d >= 0
    la = np.where(Lfront[:, None], P[:, LANK], P[:, RANK])
    ra = np.where(Lfront[:, None], P[:, RANK], P[:, LANK])
    floor = np.fmax(P[:, LANK, 1], P[:, RANK, 1]) + 0.039 * H
    spread = (la[:, 0] - ra[:, 0]) * s
    front_load = np.where(spread > 0.08 * H, (com[:, 0] - ra[:, 0]) * s / spread, np.nan)
    lead_edge = la[:, 0] + s * 0.11 * H
    rear_edge = ra[:, 0] - s * 0.04 * H
    margin = np.fmin((lead_edge - com[:, 0]) * s, (com[:, 0] - rear_edge) * s) / H
    # lead hand is a per-person setting (left/right ordering in the image is unreliable in 3/4 views)
    leadL = np.full(T, lead_hand == "L")

    ears = nanmean(np.stack([P[:, LEAR], P[:, REAR]]), 0)
    head = np.where(np.isnan(ears), P[:, NOSE], ears)
    vt = sho - hip
    chin_y = P[:, NOSE, 1] + 0.4 * (sho[:, 1] - P[:, NOSE, 1])

    f = pd.DataFrame(dict(t=t, present=me["present"]))
    f["H_px"] = H
    f["m_per_px"] = mpp
    f["com_x"], f["com_y"] = com[:, 0], com[:, 1]
    f["floor_y"] = floor
    f["com_height"] = (floor - com[:, 1]) / H                # ~0.56 upright, lower = sitting down
    f["face"] = s
    f["lead_side"] = np.where(leadL, "L", "R")
    f["stance"] = np.where(leadL, "orthodox", "southpaw")
    f["front_foot"] = np.where(np.isnan(d), None, np.where(Lfront, "L", "R"))  # raw label, noisy
    f["front_foot_margin"] = np.abs(d) / H
    f["stance_len"] = spread / H
    f["feet_dist"] = norm(P[:, LANK] - P[:, RANK]) / H
    f["front_load"] = np.clip(front_load, -0.5, 1.5)        # 0 = over rear foot, 1 = over lead foot
    f["bos_margin"] = margin                                # <0 => CoM outside the feet
    f["side_view"] = np.abs(P[:, LSHO, 0] - P[:, RSHO, 0]) / H
    f["hip_width"] = np.abs(P[:, LHIP, 0] - P[:, RHIP, 0]) / H
    f["trunk_lean"] = np.degrees(np.arctan2(vt[:, 0] * s, -vt[:, 1]))  # + = leaning forward
    f["head_fwd"] = (head[:, 0] - (la[:, 0] + ra[:, 0]) / 2) * s / H
    f["head_over_lead"] = (head[:, 0] - la[:, 0]) * s / H     # >0 = head past lead foot
    for X in "LR":
        S = SIDE[X]
        f[f"elbow_{X}"] = angle(P[:, S["sho"]], P[:, S["elb"]], P[:, S["wri"]])
        f[f"knee_{X}"] = angle(P[:, S["hip"]], P[:, S["kne"]], P[:, S["ank"]])
        f[f"wrist_speed_{X}"] = norm(V[:, S["wri"]]) * mpp                 # m/s (image plane)
        f[f"wrist_rel_{X}"] = norm(V[:, S["wri"]] - vhip) / H              # H/s, relative to hips
        f[f"reach_{X}"] = norm(P[:, S["wri"]] - P[:, S["sho"]]) / H
        g = (P[:, S["wri"], 1] <= chin_y + GUARD_TOL * H).astype(float)  # glove still covers the chin
        g[np.isnan(P[:, S["wri"], 1]) | np.isnan(chin_y)] = np.nan
        f[f"guard_{X}"] = g
        f[f"wrist_h_{X}"] = (chin_y - P[:, S["wri"], 1]) / H                # + = above chin
    f["knee_lead"] = np.where(Lfront, f.knee_L, f.knee_R)   # knee of the front leg
    f["knee_rear"] = np.where(Lfront, f.knee_R, f.knee_L)
    f["guard_lead"] = np.where(leadL, f.guard_L, f.guard_R)
    f["guard_rear"] = np.where(leadL, f.guard_R, f.guard_L)
    f["head_rel_speed"] = norm(V[:, NOSE] - vhip) / H
    f["com_vx"] = me["vcom"][:, 0] * s * mpp                  # m/s, + = moving towards facing dir
    f["com_speed_x"] = np.abs(me["vcom"][:, 0]) * mpp
    if opp is not None:
        f["opp_dist"] = np.abs(opp["com"][:, 0] - com[:, 0]) / H
        f["opp_dist_m"] = f.opp_dist * height_m
    num = f.select_dtypes("number").columns
    f.loc[~f.present, [c for c in num if c != "t"]] = np.nan
    return f
