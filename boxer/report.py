"""Stage 5: per-person summary statistics, coaching notes, report.md and report.html."""
import json
import numpy as np
import pandas as pd
from .punches import FLAG_TEXT
from .signals import nanmedian, nanmean


def ts(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def _r(x, n=2):
    try:
        return None if x is None or np.isnan(x) else round(float(x), n)
    except TypeError:
        return x


def summarize(name, f, pu, fps, has_opp, mech=None):
    pres = f.present.values.astype(bool)
    dur = pres.sum() / fps
    S = dict(name=name, seconds_visible=_r(dur, 1))
    if dur < 1:
        return S
    fp = f[pres]
    # mask punch windows for guard/stance stats
    inpunch = np.zeros(len(f), bool)
    for _, p in pu.iterrows():
        inpunch[int(p.i_onset):int(p.i_end) + 1] = True
    # "active boxing" = within 2.5 s of a punch; rest/talking periods are excluded from guard stats
    active = np.zeros(len(f), bool)
    tt = f.t.values
    for _, p in pu.iterrows():
        active |= (tt >= p.t_onset - 2.5) & (tt <= p.t_end + 2.5)
    if not active.any():
        active[:] = True
    idle = f[pres & ~inpunch & active]
    S["active_boxing_seconds"] = _r((pres & active).sum() / fps, 1)
    S["guard"] = dict(
        note="measured between punches during active boxing (within 2.5 s of a punch)",
        lead_hand_up_pct=_r(100 * nanmean(idle.guard_lead), 1),
        rear_hand_up_pct=_r(100 * nanmean(idle.guard_rear), 1),
        both_up_pct=_r(100 * nanmean((idle.guard_lead * idle.guard_rear)), 1),
        lead_wrist_height_vs_chin=_r(nanmedian(np.where(idle.lead_side == "L", idle.wrist_h_L, idle.wrist_h_R))),
        rear_wrist_height_vs_chin=_r(nanmedian(np.where(idle.lead_side == "L", idle.wrist_h_R, idle.wrist_h_L))),
    )
    ff = fp.front_foot.where(fp.front_foot_margin > 0.08).ffill().values
    ff = ff[pd.notna(ff)]
    switches = int((ff[1:] != ff[:-1]).sum()) if len(ff) > 1 else 0
    side = fp[fp.side_view < 0.15]
    S["stance"] = dict(
        feet_order_changes=switches, feet_order_changes_per_min=_r(switches / (dur / 60), 1),
        stance_length_H=_r(nanmedian(fp.stance_len)),
        knee_lead_deg=_r(nanmedian(fp.knee_lead), 0), knee_rear_deg=_r(nanmedian(fp.knee_rear), 0),
        trunk_lean_deg=_r(nanmedian(fp.trunk_lean), 1),
        side_on_view_pct=_r(100 * (fp.side_view < 0.15).mean(), 1),
    )
    S["center_of_mass"] = dict(
        height_ratio_median=_r(nanmedian(fp.com_height), 3),
        height_ratio_p10=_r(np.nanpercentile(fp.com_height, 10), 3) if fp.com_height.notna().any() else None,
        height_ratio_p90=_r(np.nanpercentile(fp.com_height, 90), 3) if fp.com_height.notna().any() else None,
        front_load_median=_r(nanmedian(side.front_load)),
        outside_base_pct=_r(100 * (side.bos_margin < 0).mean(), 1) if len(side) else None,
        note="height_ratio: CoM height / body height (≈0.56 standing tall, lower = more bent). "
             "front_load: 0 = CoM over rear foot, 1 = over lead foot (side-on frames only).",
    )
    d = fp.com_vx.values / fps
    S["footwork"] = dict(
        distance_m=_r(np.nansum(np.abs(d)), 1),
        moving_pct=_r(100 * (fp.com_speed_x > 0.3).mean(), 1),
        forward_pct=_r(100 * (fp.com_vx > 0.3).mean(), 1),
        backward_pct=_r(100 * (fp.com_vx < -0.3).mean(), 1),
        head_movement_median_Hps=_r(nanmedian(fp.head_rel_speed)),
        head_active_pct=_r(100 * (fp.head_rel_speed > 0.5).mean(), 1),
    )
    if has_opp and "opp_dist" in fp:
        S["range"] = dict(distance_to_partner_m_median=_r(nanmedian(fp.opp_dist_m)),
                          distance_to_partner_H_median=_r(nanmedian(fp.opp_dist)))
    if len(pu):
        P = dict(total=len(pu), per_min=_r(len(pu) / (dur / 60), 1),
                 by_name=pu.name.value_counts().to_dict(),
                 lead_pct=_r(100 * pu.lead.mean(), 1), body_pct=_r(100 * (pu.target == "body").mean(), 1),
                 combos=int((pu.groupby("combo").size() > 1).sum()),
                 mean_combo_size=_r(pu.groupby("combo").size().mean()),
                 longest_combo=int(pu.combo_size.max()))
        per = {}
        for nm, g in pu.groupby("name"):
            per[nm] = dict(n=len(g), speed_med=_r(g.speed.median()), speed_p90=_r(g.speed.quantile(.9)),
                           out_time_ms=_r(1000 * g.out_time.median(), 0),
                           return_time_ms=_r(1000 * g.return_time.median(), 0),
                           extension=_r(g.extension.median()), elbow_ext_deg=_r(g.elbow_ext.median(), 0),
                           other_hand_guard_pct=_r(100 * g.other_guard.mean(), 1),
                           load_shift=_r(g.load_shift.median()), chain_ok_pct=_r(100 * g.chain_ok.mean(), 1))
        P["by_type"] = per
        fl = pu["flags"].str.split(",").explode()
        fl = fl[fl != ""]
        P["flags_pct"] = {k: _r(100 * v / len(pu), 1) for k, v in fl.value_counts().items()}
        # fatigue: thirds of the session
        thirds = np.array_split(np.arange(len(pu)), 3) if len(pu) >= 9 else []
        if len(thirds):
            sp = [pu.speed.iloc[i].median() for i in thirds]
            P["speed_by_third"] = [_r(x) for x in sp]
            P["speed_change_pct_first_to_last"] = _r(100 * (sp[2] - sp[0]) / sp[0], 1)
        mins = (pu.t // 60).astype(int)
        P["per_minute"] = {int(k): dict(n=len(g), speed_med=_r(g.speed.median()))
                           for k, g in pu.groupby(mins)}
        S["punches"] = P
    if mech:
        S["mechanics"] = mech
    S["coaching"], S["strengths"] = coaching(S)
    S["coaching_notes"] = notes(S)
    return S


def _it(area, sev, text, cue="", drill=""):
    return dict(area=area, severity=sev, text=text, cue=cue, drill=drill)


def coaching(S):
    """All coaching items (footwork/coordination from mechanics + guard/technique), ordered by priority."""
    from . import mechanics
    M = S.get("mechanics") or {}
    mech, good = mechanics.notes(M) if M else ([], [])
    n = []
    g, st, cm = S.get("guard", {}), S.get("stance", {}), S.get("center_of_mass", {})
    P = S.get("punches", {})
    fp = P.get("flags_pct", {})
    r = g.get("rear_hand_up_pct")
    if r is not None and r < 70:
        n.append(_it("Guard", 3 if r < 55 else 2, f"Rear hand is at chin height only {r}% of the time between punches.",
                     "Rear glove glued to the cheek, especially while jabbing.", "Jabs with the rear glove touching the face, 3 × 2 min."))
    l = g.get("lead_hand_up_pct")
    if l is not None and l < 60:
        n.append(_it("Guard", 2, f"Lead hand is up only {l}% of idle time, which leaves you open to the jab and right hand.",
                     "Lead glove at eye level, elbow in.", ""))
    if fp.get("other_hand_dropped", 0) > 30:
        n.append(_it("Guard", 2, f"{fp['other_hand_dropped']}% of punches drop the other hand.",
                     "One hand works, the other guards.", "Slow-motion jabs with the rear glove on the chin, 3 × 1 min."))
    if fp.get("telegraph", 0) > 25:
        n.append(_it("Technique", 2, f"{fp['telegraph']}% of punches start with a wind-up (the hand pulls back or dips first).",
                     "Punch straight from the guard.", "Mirror work: punch from the guard with no movement before, 2 × 2 min."))
    if fp.get("slow_return", 0) + fp.get("hand_left_out", 0) > 30:
        n.append(_it("Technique", 2, "Hands come back slowly after many punches.",
                     "Return along the same line, as fast as it went out.", "Partner or pad holder taps the open side after each punch; shadowboxing: freeze in guard after every punch."))
    if fp.get("overreach", 0) > 20:
        n.append(_it("Balance", 2, f"{fp['overreach']}% of punches carry the head or CoM past the lead foot (overreaching).",
                     "Step in rather than lean.", ""))
    if fp.get("arm_only", 0) > 30 and not any(x["area"] == "Order of movement" for x in mech):
        n.append(_it("Order of movement", 2, "Many crosses or rear hooks show little weight transfer or shoulder turn (arm punches).",
                     "Drive from the rear foot and rotate the hips.", ""))
    if fp.get("chain_order", 0) > 40 and not M.get("sequencing"):
        n.append(_it("Order of movement", 2, "On power punches the hips and shoulder often don't move before the hand.",
                     "Start the rotation from the ground.", ""))
    if fp.get("out_of_range", 0) > 30:
        n.append(_it("Range", 1, f"{fp['out_of_range']}% of punches end far from the partner.", "Step in, or wait.", ""))
    ch = cm.get("height_ratio_median")
    if ch is not None and ch > 0.55:
        n.append(_it("Stance", 2, f"The centre of mass sits high (median {ch} of body height); knees "
                     f"{st.get('knee_lead_deg')}°/{st.get('knee_rear_deg')}°.",
                     "Sit into the stance: knees soft, about 140–155°.", "Stance holds plus level-change shadowboxing, 3 rounds."))
    elif st.get("knee_lead_deg") and st["knee_lead_deg"] > 170:
        n.append(_it("Stance", 1, "The lead leg is nearly straight.", "Soften the knee.", ""))
    sc = P.get("speed_change_pct_first_to_last")
    if sc is not None and sc < -10:
        n.append(_it("Conditioning", 2, f"Punch speed fell {abs(sc)}% from the first third of the session to the last (fatigue).",
                     "Same snap in the last round as in the first.", "Pace the rounds and add interval conditioning."))
    fw = S.get("footwork", {})
    if not M and fw.get("head_active_pct") is not None and fw["head_active_pct"] < 10:
        n.append(_it("Defence", 2, "The head is very static relative to the body.", "Slip or roll after punching.", ""))
    items = sorted(mech + n, key=lambda d: -d["severity"])
    return items, good


def notes(S):
    items = S.get("coaching") or coaching(S)[0]
    out = []
    for x in items:
        t = f"{x['area']}: {x['text']}"
        if x.get("cue"):
            t += f" Cue: \"{x['cue']}\""
        if x.get("drill"):
            t += f" Drill: {x['drill']}"
        out.append(t)
    return out or ["No major red flags under the default thresholds. Check the per-punch table for details."]


def write_markdown(path, meta, summaries, punches, people_img, sheets):
    L = [f"# Boxing analysis: {meta['video']}", "",
         f"- Analysed: {ts(meta['start'])} to {ts(meta['end'])} at {meta['fps']:.1f} analysis fps, "
         f"frame {meta['W']}x{meta['H']}",
         f"- People: " + ", ".join(f"**{s['name']}** ({s['seconds_visible']} s visible)" for s in summaries),
         f"- Identification thumbnails: `{people_img}`", "",
         "> All measurements come from 2D pose estimates on a single camera. Distances and speeds use the "
         "assumed body heights and are most reliable when the motion is side-on to the camera. "
         "Punch speed is measured in the image plane, so punches towards the camera read slower.", ""]
    for s in summaries:
        L += [f"## {s['name']}", ""]
        if "guard" not in s:
            L += ["(not enough data)", ""]
            continue
        L += ["### Coaching notes (highest priority first)", ""] + [f"- {x}" for x in s["coaching_notes"]] + [""]
        if s.get("strengths"):
            L += ["### What's working", ""] + [f"- {x}" for x in s["strengths"]] + [""]
        P = s.get("punches")
        if P:
            L += ["### Punches", "",
                  f"{P['total']} punches ({P['per_min']}/min), {P['lead_pct']}% with the lead hand, "
                  f"{P['body_pct']}% to the body; {P['combos']} combinations "
                  f"(longest: {P['longest_combo']}).", "",
                  "| punch | n | speed med (m/s) | p90 | out (ms) | back (ms) | extension | elbow° | other hand up | weight shift | chain ok |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for nm, d in sorted(P["by_type"].items(), key=lambda kv: -kv[1]["n"]):
                L.append(f"| {nm} | {d['n']} | {d['speed_med']} | {d['speed_p90']} | {d['out_time_ms']} | "
                         f"{d['return_time_ms']} | {d['extension']} | {d['elbow_ext_deg']} | "
                         f"{d['other_hand_guard_pct']}% | {d['load_shift']} | {d['chain_ok_pct']}% |")
            L += ["", "Technique flags (share of all punches):", ""]
            for k, v in P["flags_pct"].items():
                L.append(f"- {k}: {v}%. {FLAG_TEXT.get(k, '')}")
            if "speed_by_third" in P:
                L += ["", f"Median speed by session third: {P['speed_by_third']} m/s "
                          f"({P['speed_change_pct_first_to_last']:+}% first to last)."]
            L.append("")
        L += ["### Stance, balance, guard", "", "```json",
              json.dumps({k: s[k] for k in ("guard", "stance", "center_of_mass", "footwork", "range")
                          if k in s}, indent=1, ensure_ascii=False), "```", ""]
        pu = punches[punches.person == s["name"]] if len(punches) else punches
        if len(pu):
            L += ["### Moments to review", ""]
            fastest = pu.nlargest(5, "speed")
            L.append("Fastest: " + ", ".join(f"{ts(r.t)} {r['name']} {r.speed:.1f} m/s" for _, r in fastest.iterrows()))
            bad = pu[pu["flags"].str.count(",") >= 1].head(15)
            if len(bad):
                L += ["", "Multiple flags:", ""]
                L += [f"- {ts(r.t)} {r['name']}: {r['flags']}" for _, r in bad.iterrows()]
            L.append("")
        if s["name"] in sheets:
            L += ["Punch snapshot sheets: " + ", ".join(f"`{x}`" for x in sheets[s["name"]]), ""]
    L += ["## Files", "",
          "- `frames.csv.gz`: every analysed frame and person (CoM, balance, angles, guard, speeds)",
          "- `frames_10hz.csv`: the same at 10 Hz, easier to read",
          "- `punches.csv`: one row per detected punch with all metrics and flags",
          "- `summary.json`: the numbers above", "- `annotated.mp4`: overlay video",
          "- `report.html`: interactive charts", ""]
    path.write_text("\n".join(L))


def write_html(path, meta, frames, punches, summaries):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    cols = {"jab": "#f2b134", "cross": "#e5484d", "lead hook": "#3e7bfa", "rear hook": "#1f4fbf",
            "lead uppercut": "#b65fd6", "rear uppercut": "#7d3aa8"}
    parts, first = [], True
    for s in summaries:
        nm = s["name"]
        f = frames[frames.person == nm]
        pu = punches[punches.person == nm] if len(punches) else punches
        fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                            subplot_titles=["Wrist speed relative to hips (body heights/s) + detected punches",
                                            "Centre of mass height (/body height) and front-foot load (0 = rear foot, 1 = lead foot)",
                                            "Guard: hands at chin height (2 s rolling %)",
                                            "Head movement relative to hips (H/s)",
                                            "Distance to partner (m)"])
        fig.add_trace(go.Scattergl(x=f.t, y=f.wrist_rel_L, name="left wrist", line=dict(width=1)), 1, 1)
        fig.add_trace(go.Scattergl(x=f.t, y=f.wrist_rel_R, name="right wrist", line=dict(width=1)), 1, 1)
        for k, g in (pu.groupby("name") if len(pu) else []):
            fig.add_trace(go.Scatter(x=g.t, y=g.speed_rel / meta["heights"][nm], mode="markers", name=k,
                                     marker=dict(size=8, color=cols.get(k, "#888")),
                                     text=[f"{ts(t)} {k} {v:.1f} m/s<br>{fl}" for t, v, fl in zip(g.t, g.speed, g["flags"])],
                                     hoverinfo="text"), 1, 1)
        fig.add_trace(go.Scattergl(x=f.t, y=f.com_height, name="CoM height", line=dict(width=1)), 2, 1)
        fig.add_trace(go.Scattergl(x=f.t, y=f.front_load.rolling(9, center=True, min_periods=1).median(),
                                   name="front load", line=dict(width=1)), 2, 1)
        w = int(2 * meta["fps"])
        fig.add_trace(go.Scattergl(x=f.t, y=100 * f.guard_lead.rolling(w, min_periods=1).mean(), name="lead hand up %"), 3, 1)
        fig.add_trace(go.Scattergl(x=f.t, y=100 * f.guard_rear.rolling(w, min_periods=1).mean(), name="rear hand up %"), 3, 1)
        fig.add_trace(go.Scattergl(x=f.t, y=f.head_rel_speed.rolling(5, min_periods=1).mean(), name="head", line=dict(width=1)), 4, 1)
        if "opp_dist_m" in f:
            fig.add_trace(go.Scattergl(x=f.t, y=f.opp_dist_m, name="partner distance", line=dict(width=1)), 5, 1)
        fig.update_layout(height=1300, title=f"{nm}: timeline (seconds)", template="plotly_white",
                          legend=dict(orientation="h"))
        parts.append(fig.to_html(full_html=False, include_plotlyjs=first))
        first = False
        if len(pu):
            per = pu.assign(minute=(pu.t // 60).astype(int)).groupby("minute").agg(n=("t", "size"), speed=("speed", "median"))
            fig2 = make_subplots(rows=1, cols=2, subplot_titles=["Punches per minute / median speed (m/s)", "Punch mix"],
                                 specs=[[{"secondary_y": True}, {"type": "domain"}]])
            fig2.add_trace(go.Bar(x=per.index, y=per.n, name="punches/min"), 1, 1)
            fig2.add_trace(go.Scatter(x=per.index, y=per.speed, name="median speed", mode="lines+markers"), 1, 1, secondary_y=True)
            vc = pu.name.value_counts()
            fig2.add_trace(go.Pie(labels=vc.index, values=vc.values, marker=dict(colors=[cols.get(k, "#888") for k in vc.index])), 1, 2)
            fig2.update_layout(height=420, template="plotly_white")
            parts.append(fig2.to_html(full_html=False, include_plotlyjs=False))
        notes_html = "".join(f"<li>{x}</li>" for x in s.get("coaching_notes", []))
        parts.insert(len(parts) - (2 if len(pu) else 1), f"<h2>{nm}</h2><ul>{notes_html}</ul>")
    html = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Boxing analysis</title>"
            f"<style>body{{font-family:system-ui,sans-serif;max-width:1200px;margin:auto;padding:1em}}</style>"
            f"</head><body><h1>Boxing analysis: {meta['video']}</h1>"
            f"<p>Single-camera 2D pose estimate. See report.md for definitions.</p>{''.join(parts)}</body></html>")
    path.write_text(html)
