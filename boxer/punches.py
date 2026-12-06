"""Stage 4: punch detection, classification and per-punch technique metrics."""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from .skeleton import *  # noqa: F401,F403
from .signals import angle, norm, nanmean

TARGET_KP = [NOSE, LEAR, REAR, LSHO, RSHO, LELB, RELB, LWRI, RWRI, LHIP, RHIP]


def _peak_time(sig, lo, hi, fps):
    seg = sig[lo:hi + 1]
    if len(seg) == 0 or np.isnan(seg).all():
        return np.nan
    return (lo + int(np.nanargmax(seg))) / fps


MAX_SREL = 9.0   # H/s; about 16 m/s for a 1.75 m boxer, well above elite fist speeds
MAX_EXT = 1.6    # arm lengths; real punches reach at most about 1.3-1.55 (shoulder travel included)


def detect(me, f, opp, fps, height_m, thr=1.2, range_flags=True):
    P, V, H = me["P"], me["V"], me["H"]
    T = len(P)
    s = f["face"].values
    leadL = f["lead_side"].values == "L"
    pel = (P[:, LHIP] + P[:, RHIP]) / 2
    vpel = (V[:, LHIP] + V[:, RHIP]) / 2
    sho_mid = (P[:, LSHO] + P[:, RSHO]) / 2
    mpp = height_m / H
    out = []
    for X in "LR":
        S, O = SIDE[X], OTHER[X]
        w, vw = P[:, S["wri"]], V[:, S["wri"]]
        srel = norm(vw - vpel) / H
        r = norm(w - P[:, S["sho"]]) / H
        el = angle(P[:, S["sho"]], P[:, S["elb"]], w)
        # punches = fast arm extensions: local maxima of reach preceded by a quick rise
        maxima, _ = find_peaks(np.nan_to_num(r, nan=0.0), prominence=0.07, distance=max(1, int(0.15 * fps)))
        for e in maxima:
            lo = max(0, e - int(0.4 * fps))
            seg = r[lo:e + 1]
            if np.isnan(seg).any() or np.isnan(s[e]):
                continue
            o = lo + int(np.argmin(seg))
            # skip leading flat part: onset = last frame before e where reach is still near the minimum
            while o + 1 < e and r[o + 1] - r[o] < 0.008:
                o += 1
            if e - o < 1:
                continue
            if np.isnan(srel[o:e + 1]).all():
                continue
            p = o + int(np.nanargmax(srel[o:e + 1]))
            # onset = last frame before the speed peak where wrist speed was < 30% of peak
            while o < p - 1 and srel[o + 1] < 0.3 * srel[p]:
                o += 1
            cut = me.get("cut")
            if cut is not None and cut[max(0, o - int(0.1 * fps)):e + int(0.3 * fps) + 1].any():
                continue                                  # spans a camera cut: not a real movement
            dR = r[e] - r[o]
            disp = w[e] - w[o]
            dx, dy = disp[0] * s[e] / H[e], -disp[1] / H[e]
            dn = np.hypot(dx, dy)
            if dR < 0.08 or dn < 0.1 or srel[p] < thr:
                continue
            if srel[p] > MAX_SREL or r[e] > MAX_EXT * ARM_LEN:
                continue                                  # faster / longer than humanly possible: keypoint glitch
            fwd_ext = (w[e, 0] - P[e, S["sho"], 0]) * s[e] / H[e]
            if fwd_ext < -0.05 and f.side_view.values[e] < 0.12:
                continue                                     # arm swinging backwards
            # return to guard
            target_r = r[o] + 0.35 * dR
            rr, ret_hi = e, min(T - 1, e + int(0.7 * fps))
            while rr + 1 <= ret_hi and not (r[rr] <= target_r):
                rr += 1
            returned = bool(r[rr] <= target_r)

            elbow_ext = float(np.nanmax(el[o:e + 1])) if not np.isnan(el[o:e + 1]).all() else np.nan
            up, fwd = dy / dn, dx / dn
            if up > 0.6 and elbow_ext < 140:
                kind = "uppercut"
            elif elbow_ext >= 145 or (elbow_ext >= 125 and fwd > 0.8):
                kind = "straight"
            else:
                kind = "hook"
            lead = bool((X == "L") == leadL[e])
            ptype = ("jab" if lead else "cross") if kind == "straight" else kind
            name = ptype if kind == "straight" else f"{'lead' if lead else 'rear'} {kind}"
            target = "body" if w[e, 1] > sho_mid[e, 1] + 0.12 * H[e] else "head"

            g_other = f[f"guard_{O}"].values[o:rr + 1]
            g_own = f[f"guard_{X}"].values[rr:min(T, rr + int(0.25 * fps)) + 1]
            # wind-up before onset (hand pulled back / dropped relative to hips)
            ks = max(0, o - int(0.2 * fps))
            q = w[ks:o + 1] - pel[ks:o + 1]
            ok_q = len(q) > 1 and not np.isnan(q).any()
            back = float(np.max((q[0, 0] - q[:, 0]) * s[o]) / H[o]) if ok_q else 0.0
            drop = float(np.max(q[:, 1] - q[0, 1]) / H[o]) if ok_q else 0.0
            # kinetic chain: peak speed timing of hips -> shoulder -> elbow -> wrist
            clo = max(0, o - int(0.15 * fps))
            t_w = _peak_time(norm(vw), clo, e, fps)
            chain = {k: (_peak_time(sig, clo, e, fps) - t_w) * 1000 for k, sig in [
                ("hip", np.abs(vpel[:, 0])), ("shoulder", norm(V[:, S["sho"]])),
                ("elbow", norm(V[:, S["elb"]]))]}
            order_ok = chain["hip"] <= chain["shoulder"] + 1e3 / fps and \
                chain["shoulder"] <= chain["elbow"] + 1e3 / fps and chain["elbow"] <= 1e3 / fps
            contact = np.nan
            if opp is not None and range_flags:
                fist = w[e] + 0.25 * (w[e] - P[e, S["elb"]])
                tp = opp["P"][e, TARGET_KP]
                if not np.isnan(tp).all():
                    contact = float(np.nanmin(norm(tp - fist))) / H[e]

            fl = f.front_load.values
            row = dict(
                person=None, t=f.t.values[p], t_onset=f.t.values[o], t_ext=f.t.values[e],
                t_end=f.t.values[rr], i_onset=o, i_peak=p, i_ext=e, i_end=rr,
                hand=X, lead=lead, type=ptype, name=name, target=target,
                speed=float(np.nanmax(norm(vw[o:e + 1]) * mpp[o:e + 1])),
                speed_rel=float(srel[p] * height_m),
                out_time=(e - o) / fps, return_time=(rr - e) / fps if returned else np.nan,
                extension=float(r[e] / ARM_LEN), reach_gain=float(dR / ARM_LEN), elbow_ext=elbow_ext,
                dir_up=up, dir_fwd=fwd,
                other_guard=float(nanmean(g_other)), returned_to_guard=float(np.nanmax(g_own))
                if len(g_own) and not np.isnan(g_own).all() else np.nan,
                windup_back=float(back), windup_drop=float(drop),
                load_onset=fl[o], load_ext=fl[e], load_shift=fl[e] - fl[o],
                margin_ext=f.bos_margin.values[e], head_over_lead=f.head_over_lead.values[e],
                trunk_lean_ext=f.trunk_lean.values[e],
                shoulder_turn=abs(f.side_view.values[e] - f.side_view.values[o]),
                hip_turn=abs(f.hip_width.values[e] - f.hip_width.values[o]),
                knee_rear_ext=f.knee_rear.values[e], knee_lead_ext=f.knee_lead.values[e],
                chain_hip_ms=chain["hip"], chain_shoulder_ms=chain["shoulder"],
                chain_elbow_ms=chain["elbow"], chain_ok=bool(order_ok),
                dist_opp=f.opp_dist.values[e] if "opp_dist" in f else np.nan,
                contact_dist=contact, side_view=f.side_view.values[e],
            )
            out.append(row)
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame(out).sort_values("t").reset_index(drop=True)
    # drop near-duplicates (same hand within 0.15 s)
    keep = np.ones(len(df), bool)
    for h in "LR":
        idx = df.index[df.hand == h].values
        for a, b in zip(idx[:-1], idx[1:]):
            if df.t[b] - df.t[a] < 0.15:
                keep[b] = False
    df = df[keep].reset_index(drop=True)
    # both hands "extending" at the same instant = pose ambiguity: keep the bigger extension
    keep = np.ones(len(df), bool)
    for a in range(len(df) - 1):
        b = a + 1
        if df.hand[a] != df.hand[b] and abs(df.t_ext[b] - df.t_ext[a]) < 0.1:
            keep[a if df.reach_gain[a] < df.reach_gain[b] else b] = False
    df = df[keep].reset_index(drop=True)
    prev_end = {"L": -9.0, "R": -9.0}
    after = []
    for _, q in df.iterrows():
        after.append(q.t_onset - prev_end[q.hand] < 0.3)
        prev_end[q.hand] = q.t_end
    df["after_same_hand"] = after
    # combinations
    gap = df.t_onset.diff().fillna(99).values
    df["combo"] = np.cumsum(gap > 0.7)
    df["combo_size"] = df.groupby("combo").t.transform("size")
    df["flags"] = df.apply(_flags, axis=1)
    return df


def _flags(p):
    fl = []
    if p.other_guard < 0.5:
        fl.append("other_hand_dropped")
    if p.returned_to_guard == 0:
        fl.append("no_return_to_guard")
    if not np.isnan(p.return_time) and p.return_time > max(0.25, 1.6 * p.out_time):
        fl.append("slow_return")
    if np.isnan(p.return_time):
        fl.append("hand_left_out")
    if (p.windup_back > 0.07 or p.windup_drop > 0.08) and not p.after_same_hand:
        fl.append("telegraph")
    if (p.margin_ext < 0 and p.side_view < 0.15) or p.head_over_lead > 0.12:
        fl.append("overreach")
    if not p.chain_ok and p.type in ("cross", "hook", "uppercut"):
        fl.append("chain_order")
    if p["name"] in ("cross", "rear hook") and abs(np.nan_to_num(p.load_shift)) < 0.05 \
            and p.shoulder_turn < 0.03:
        fl.append("arm_only")
    if not np.isnan(p.contact_dist) and p.contact_dist > 0.2:
        fl.append("out_of_range")
    return ",".join(fl)


FLAG_TEXT = {
    "other_hand_dropped": "non-punching hand left the guard during the punch",
    "no_return_to_guard": "punching hand did not come back to chin height",
    "slow_return": "retraction much slower than extension",
    "hand_left_out": "hand stayed extended (no retraction within 0.7 s)",
    "telegraph": "wind-up: hand pulled back or dropped before launching",
    "overreach": "centre of mass / head past the lead foot at extension",
    "chain_order": "hips/shoulder did not lead the arm (kinetic chain out of order)",
    "arm_only": "little weight shift or shoulder turn on a power punch",
    "out_of_range": "fist ended far from any target on the partner (short / out of range)",
}
