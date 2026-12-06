"""Footwork, coordination and order-of-movement analysis.

Everything here is built on signals that survive a single 2D camera:
- hip-centre motion along the facing direction (body steps in/out; arms excluded, unlike the CoM)
- ankle motion, used only when the two legs are clearly separated in the image
- hip/shoulder rotation proxies and their timing relative to the hand
- head motion relative to the hips (slips/rolls)
Foot-placement measures are reported together with the share of frames where they could be measured.
"""
import numpy as np
import pandas as pd

from .skeleton import LHIP, RHIP, LANK, RANK, LKNE, RKNE, NOSE
from .signals import runs, nanmedian

MOVE_V = 0.30      # H/s hip speed along the facing axis that counts as "moving"
STEP_V = 0.90      # H/s ankle speed that counts as the foot travelling
STEP_DX = 0.05     # H forward travel of the front foot that counts as a step with the punch
HEAD_DX = 0.06     # H head displacement relative to the hips that counts as a head movement
AFTER_S = 1.2      # s window after a combination for "did you move afterwards"


def _r(x, k=2):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), k)


def _pct(mask):
    mask = np.asarray(mask, bool)
    return _r(100 * mask.mean(), 1) if mask.size else None


def _first(cond):
    i = np.flatnonzero(cond)
    return int(i[0]) if len(i) else None


def analyze(me, f, pu, fps):
    """me: kinematics.prep() dict, f: features() frame table, pu: this person's punches."""
    P, V, H = me["P"], me["V"], me["H"]
    T = len(P)
    t = f.t.values
    s = np.nan_to_num(f.face.values.astype(float), nan=1.0)
    pres = f.present.values.astype(bool)
    hip = (P[:, LHIP] + P[:, RHIP]) / 2
    vhip = (V[:, LHIP] + V[:, RHIP]) / 2
    vf = vhip[:, 0] * s / H                               # + = moving towards the partner / facing side
    fwd = hip[:, 0] * s / H                               # forward position in body heights
    head_rel = (P[:, NOSE] - hip) / H[:, None]
    ank_sep = np.abs(P[:, LANK, 0] - P[:, RANK, 0]) / H
    kne_sep = np.abs(P[:, LKNE, 0] - P[:, RKNE, 0]) / H
    legs_ok = (ank_sep > 0.08) & (kne_sep > 0.04)
    front_ank = np.where(((P[:, LANK, 0] - P[:, RANK, 0]) * s >= 0)[:, None], P[:, LANK], P[:, RANK])
    vank = np.maximum(np.linalg.norm(V[:, LANK], axis=1), np.linalg.norm(V[:, RANK], axis=1)) / H

    active = np.zeros(T, bool)
    for _, p in pu.iterrows():
        active |= (t >= p.t_onset - 2.5) & (t <= p.t_end + 2.5)
    if not active.any():
        active[:] = True
    act = active & pres
    act_min = act.sum() / fps / 60
    cut = me.get("cut")
    moving_cam = cut is not None and int(np.sum(cut)) >= 2
    M = dict(data=dict(
        moving_camera=bool(moving_cam),
        legs_separated_pct=_pct(legs_ok[act]),
        note="Foot-placement metrics use only frames where both legs are clearly separated in the image."))
    if act.sum() < fps * 5 or not len(pu):
        return M

    # ---------------- footwork ----------------
    mv = np.abs(vf) > MOVE_V
    steps = sum(1 for a, b in runs(act & (vank > STEP_V) & legs_ok) if b - a >= max(2, int(0.06 * fps)))
    win = int(fps)
    bob = pd.Series(hip[:, 1] / H).where(act).rolling(win, center=True, min_periods=win // 2).std()
    fw = dict(
        moving_pct=_pct(mv[act]),
        forward_pct_of_moving=_pct((vf[act & mv] > 0)),
        steps_per_min=_r(steps / max(act_min, 1e-6), 1),
        vertical_bounce_H=_r(nanmedian(bob.values), 3),
    )

    # ---------------- per punch: body, feet, rotation, head ----------------
    rows = []
    pre = int(0.3 * fps)
    for _, p in pu.iterrows():
        o, e, rr = int(p.i_onset), int(p.i_ext), int(p.i_end)
        a = max(0, o - pre)
        body_dx = fwd[e] - fwd[a] if np.isfinite(fwd[e]) and np.isfinite(fwd[a]) else np.nan
        seg = vf[a:e + 1]
        involved = bool(np.nanmax(seg) > 0.25) if np.isfinite(seg).any() else False
        # step with the punch (front foot travels forward) and when it lands vs the hand
        ok_legs = legs_ok[a:min(T, e + int(0.15 * fps)) + 1].mean() > 0.6
        step_dx, land_ms = np.nan, np.nan
        if ok_legs:
            b = min(T - 1, e + int(0.25 * fps))
            fx = front_ank[a:b + 1, 0] * s[a:b + 1] / H[a:b + 1]
            if np.isfinite(fx).sum() > 3:
                step_dx = np.nanmax(fx) - fx[np.isfinite(fx)][0]
                if step_dx > STEP_DX:
                    moving = vank[a:b + 1] > STEP_V * 0.6
                    last = np.flatnonzero(moving)
                    if len(last):
                        land_ms = (a + last[-1] - e) * 1000 / fps   # >0: foot lands after the hand
        # leg drive: rear knee straightening from onset to extension (rear-hand punches)
        drive = np.nan
        if not p.lead and legs_ok[o] and legs_ok[e]:
            drive = f.knee_rear.values[e] - f.knee_rear.values[o]
        # head off the line after the punch (relative to hips)
        b = min(T - 1, e + int(0.6 * fps))
        hr = head_rel[e:b + 1]
        head_mv = np.nanmax(np.linalg.norm(hr - hr[0], axis=1)) if np.isfinite(hr).all(1).sum() > 2 else np.nan
        rows.append(dict(type=p.type, lead=bool(p.lead), combo=p.combo, t_onset=p.t_onset, t_end=p.t_end,
                         body_dx=body_dx, body_involved=involved, step_dx=step_dx,
                         land_ms=land_ms, leg_drive_deg=drive, head_after=head_mv,
                         hip_lead_ms=-p.chain_hip_ms, sho_lead_ms=-p.chain_shoulder_ms,
                         hip_turn=p.hip_turn, shoulder_turn=p.shoulder_turn))
    R = pd.DataFrame(rows)
    stepped = R.step_dx > STEP_DX
    measurable = R.step_dx.notna()
    fw.update(
        punches_from_static_base_pct=_pct((R.body_dx.abs() < 0.02) & ~stepped),
        # legs separate mostly *while* stepping, so with few measurable punches this is biased upwards
        punches_with_step_pct=_r(100 * stepped[measurable].mean(), 1) if measurable.mean() >= 0.5 else None,
        step_measurable_pct=_pct(measurable),
    )
    lm = R.land_ms.dropna()
    if len(lm) >= 5:
        fw["step_timing"] = dict(
            n=int(len(lm)), median_ms=_r(lm.median(), 0),
            foot_first_pct=_pct(lm < -100), together_pct=_pct((lm >= -100) & (lm <= 70)), hand_first_pct=_pct(lm > 70),
            note="foot landing relative to full extension; hand and front foot should land together (within ~0.1 s)")
    # after combinations: did the body or the head move?
    ends = R.groupby("combo").agg(t_end=("t_end", "max"), n=("type", "size"))
    starts = R.groupby("combo").t_onset.min()
    moved, head_moved = [], []
    for cid, row in ends.iterrows():
        nxt = starts[starts > row.t_end]
        stop = min(row.t_end + AFTER_S, nxt.iloc[0] if len(nxt) else np.inf)
        idx = np.flatnonzero((t >= row.t_end) & (t <= stop) & pres)
        if len(idx) < fps * 0.3:
            continue
        x = fwd[idx]
        moved.append(np.nanmax(x) - np.nanmin(x) > 0.08 if np.isfinite(x).any() else False)
        h = head_rel[idx]
        hv = np.isfinite(h).all(1)
        head_moved.append(np.nanmax(np.linalg.norm(h[hv] - h[hv][0], axis=1)) > HEAD_DX if hv.sum() > 2 else False)
    fw["move_after_combo_pct"] = _pct(moved)
    fw["head_move_after_combo_pct"] = _pct(head_moved)
    M["footwork"] = fw

    # ---------------- coordination / order of movements, per punch type ----------------
    seq = {}
    for ty, g in R.groupby("type"):
        if len(g) < 3:
            continue
        seq[ty] = dict(
            n=int(len(g)),
            hip_leads_hand_ms=_r(g.hip_lead_ms.median(), 0),
            hip_leads_pct=_pct(g.hip_lead_ms >= 1000 / fps - 1),
            shoulder_leads_hand_ms=_r(g.sho_lead_ms.median(), 0),
            body_involved_pct=_pct(g.body_involved),
            body_travel_H=_r(g.body_dx.median(), 3),
            hip_turn=_r(g.hip_turn.median(), 3), shoulder_turn=_r(g.shoulder_turn.median(), 3),
            rear_leg_drive_deg=_r(g.leg_drive_deg.median(), 1) if g.leg_drive_deg.notna().sum() >= 3 else None,
            head_moves_after_pct=_pct(g.head_after > HEAD_DX),
        )
    M["sequencing"] = seq
    M["sequencing_note"] = (f"Timing from peak segment speeds at {fps:.0f} fps (1 frame = {1000 / fps:.0f} ms); "
                            "medians over many punches are meaningful, single punches are not. "
                            "Positive *_leads_hand_ms = that body part moves first (good on power punches).")

    # ---------------- rhythm ----------------
    gaps = []
    for _, g in R.groupby("combo"):
        if len(g) > 1:
            gaps += list(np.diff(np.sort(g.t_onset.values)) * 1000)
    gaps = np.array(gaps)
    cs = R.groupby("combo").size()
    between = np.diff(np.sort(starts.values))
    M["rhythm"] = dict(
        in_combo_gap_ms=_r(np.median(gaps), 0) if len(gaps) else None,
        in_combo_gap_cv=_r(np.std(gaps) / np.mean(gaps), 2) if len(gaps) > 3 else None,
        single_punch_pct=_pct(cs.values == 1),
        between_combos_s=_r(np.median(between), 1) if len(between) else None,
    )
    return M


# ---------------------------------------------------------------- coaching
def _item(area, sev, text, cue, drill):
    return dict(area=area, severity=sev, text=text, cue=cue, drill=drill)


def notes(M):
    """Prioritised coaching items for footwork, coordination and movement order, plus strengths."""
    items, good = [], []
    fw, seq, rh = M.get("footwork", {}), M.get("sequencing", {}), M.get("rhythm", {})
    legs = (M.get("data") or {}).get("legs_separated_pct")
    moving_cam = (M.get("data") or {}).get("moving_camera")
    if moving_cam:
        # body travel and foot speed are measured in the image: a panning/zooming camera adds fake motion
        fw = {}
    cross, hook, jab = seq.get("cross", {}), seq.get("hook", {}), seq.get("jab", {})

    # static base / stepping
    st, ws = fw.get("punches_from_static_base_pct"), fw.get("punches_with_step_pct")
    if st is not None and st > 55:
        items.append(_item("Footwork", 3,
            f"{st:.0f}% of punches are thrown from a planted, motionless base"
            + (f"; only {ws:.0f}% come with a step" if ws is not None else "") +
            ". Standing still while punching makes you easy to time, and it makes power come from the arms.",
            "Hand and front foot land together.",
            "Step-jab and step-jab-cross on pads: 3 × 2 min, the pad holder moves back one step after every combination."))
    elif ws is not None and ws > 35:
        good.append(f"You use your feet when punching ({ws:.0f}% of measurable punches come with a step).")

    # hand–foot timing
    tm = fw.get("step_timing")
    if tm and tm["n"] >= 5:
        if tm["hand_first_pct"] > 45:
            items.append(_item("Coordination", 3,
                f"On step-punches the front foot lands after the hand {tm['hand_first_pct']:.0f}% of the time "
                f"(median {tm['median_ms']:+.0f} ms). The punch lands before the body arrives: you reach and fall in.",
                "Foot and fist hit the floor and the target at the same time.",
                "Slow step-jabs to a 'tap-tap' rhythm, then speed up: 3 × 1 min. Film side-on and check that the foot lands with the glove."))
        elif tm["foot_first_pct"] > 45:
            items.append(_item("Coordination", 2,
                f"On step-punches the foot lands well before the hand {tm['foot_first_pct']:.0f}% of the time. "
                "The step announces the punch, and the push from the rear leg is spent before the hand arrives.",
                "Push off the back foot as the hand goes. Don't step first and punch second.",
                "Jab from a step where the hand starts first: 3 × 2 min shadowboxing, then pads."))
        elif tm["together_pct"] < 40:
            items.append(_item("Coordination", 2,
                f"Hand-foot timing on step-punches is inconsistent: the foot lands first {tm['foot_first_pct']:.0f}%, "
                f"together {tm['together_pct']:.0f}%, after the hand {tm['hand_first_pct']:.0f}% of the time ({tm['n']} steps). "
                "Without one timing, the body weight arrives at random and power and balance vary from punch to punch.",
                "One beat: the front foot and the glove land together.",
                "Step-jab to a metronome or clap (about 60 bpm, then faster): 3 × 1 min, then pads, 2 × 2 min."))
        elif tm["together_pct"] > 50:
            good.append(f"Hand and foot land together on step-punches ({tm['together_pct']:.0f}%).")

    # movement after combos
    ma, hm = fw.get("move_after_combo_pct"), fw.get("head_move_after_combo_pct")
    if ma is not None and ma < 40:
        items.append(_item("Footwork", 3,
            f"After {100 - ma:.0f}% of attacks (single punches and combinations) you stay where you finished. That's where the counter lands.",
            "Every combination ends with a step: out, or off at an angle.",
            "Pads: the holder fires a jab back after each combination, and you must be gone (pivot or step out). 4 × 2 min."))
    elif ma is not None and ma > 65:
        good.append(f"You move after {ma:.0f}% of attacks.")
    if hm is not None and hm < 35:
        items.append(_item("Defence", 2,
            f"The head moves off the line after only {hm:.0f}% of attacks.",
            "Last punch, then slip or roll, then out.",
            "Add a slip or roll to every pad combination (1-2-slip, 1-2-3-roll): 3 × 2 min."))

    # sequencing: hooks
    if hook.get("n", 0) >= 5 and cross.get("n", 0) >= 5:
        ht, ct = hook.get("hip_turn") or 0, cross.get("hip_turn") or 0
        hl = hook.get("hip_leads_hand_ms")
        late = hl is not None and hl <= 0
        small = ct > 0 and ht < 0.6 * ct
        if late and small:
            items.append(_item("Order of movement", 3,
                f"Hooks start with the arm: the hips move with the hand and turn only {ht / ct * 100:.0f}% as much as on your cross. "
                "Arm hooks are weak and open the shoulder.",
                "Lead foot and hip turn first, and the arm is dragged along at 90°.",
                "Hooks with the hands on your chest (body only): 2 × 1 min, then add the arm. Pads: slow hooks, 3 × 2 min."))
        elif small:
            items.append(_item("Order of movement", 2,
                f"Hooks have little hip rotation: {ht / ct * 100:.0f}% of your cross's hip turn"
                + (f", although the hips do start {hl:.0f} ms before the hand." if hl is not None else "."),
                "Turn the lead foot and hip through the punch.",
                "Hooks with the hands on your chest (body only): 2 × 1 min, then add the arm."))
        elif late:
            items.append(_item("Order of movement", 2,
                "Hooks rotate well, but the hips start at the same moment as the hand rather than before it.",
                "Hip first, the arm follows.",
                "Slow hooks where the hip moves first, 3 × 10 each side, then speed up."))
    # sequencing: cross
    if cross.get("n", 0) >= 5:
        hl = cross.get("hip_leads_hand_ms")
        drv = cross.get("rear_leg_drive_deg")
        if hl is not None and hl >= 1000 / 30 * 1.5:
            good.append(f"Crosses start from the hips (hips lead the hand by about {hl:.0f} ms).")
        elif hl is not None:
            items.append(_item("Order of movement", 2,
                f"On the cross the hips don't clearly start before the hand (median {hl:.0f} ms).",
                "Back heel turns, then hip, then shoulder, then hand.",
                "Slow-motion crosses holding the extension for 1 s, 3 × 10 each side, then full speed on the bag."))
        if drv is not None and drv < 3 and (legs or 0) > 30:
            items.append(_item("Order of movement", 1,
                f"The rear leg doesn't seem to straighten on the cross (median {drv:+.0f}° knee change), so the power may not be "
                "coming from the floor. Low confidence: needs a 45° camera to confirm.",
                "Push the floor away with the back foot.",
                "Cross from a deep stance with a deliberate rear-leg push: 3 × 10, then pads."))
    # rhythm
    g, cv, sp = rh.get("in_combo_gap_ms"), rh.get("in_combo_gap_cv"), rh.get("single_punch_pct")
    if g is not None and g > 380:
        items.append(_item("Coordination", 2,
            f"Combinations are slow to chain ({g:.0f} ms between punches). Each punch should start as the previous one returns.",
            "Rhythm 'ta-ta', not 'ta…ta'.",
            "1-2s against a timer, aiming for 2 punches in under 0.6 s: 5 × 30 s."))
    if cv is not None and cv < 0.15 and g is not None:
        items.append(_item("Coordination", 1,
            "Every combination has the same metronome rhythm, which is easy to read.",
            "Break the rhythm: fast-fast-pause, or a pause and then a burst.",
            "Shadowboxing with deliberate rhythm changes: 2 rounds."))
    if sp is not None and sp > 60:
        items.append(_item("Coordination", 1,
            f"{sp:.0f}% of attacks are single punches.",
            "Two or more punches every time you go in.",
            "Pads: the holder calls only 2-, 3- and 4-punch combinations for a round."))
    # flat feet
    b = fw.get("vertical_bounce_H")
    if b is not None and b < 0.004 and (fw.get("moving_pct") or 100) < 25:
        items.append(_item("Footwork", 1,
            f"Very little rhythm in the legs: the body is still {100 - fw['moving_pct']:.0f}% of the time, with almost no bounce.",
            "Light on the balls of your feet. Small, constant movement.",
            "Skipping 3 × 3 min, plus footwork-only rounds (in-out, angles) with no punches."))
    if moving_cam:
        items.append(_item("Data", 0,
            "Moving, multi-camera footage: footwork (steps, movement after attacks, hand-foot timing) can't be measured "
            "reliably because camera pans and zooms add motion that isn't the boxer's. Order-of-movement and guard results still apply.",
            "", ""))
    if legs is not None and legs < 50:
        items.append(_item("Data", 0,
            f"Foot placement could be judged in only {legs:.0f}% of frames (legs overlap or are hidden in this camera angle). "
            "Stance width, foot direction and pivots need a camera at 45° to your stance, with the feet fully in frame.",
            "", ""))
    items.sort(key=lambda d: -d["severity"])
    return items, good
