"""Stage 8: build a self-contained, publishable page folder from one or more analysed runs.

  python -m boxer page runs/padwork="Pad session" runs/shadowboxing="Shadowboxing" --out share/all
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

PART_MB = 24          # max size of one overlay video part (artifact upload limit is 32 MB/file)
V_KBPS, A_KBPS = 340, 48


def _dur(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def encode_overlay(src, dst_dir, t_offset):
    """Phone-sized copy of annotated.mp4, split into parts small enough to upload."""
    dur = _dur(src)
    seg = int(PART_MB * 8 * 1e6 / ((V_KBPS + A_KBPS) * 1000) * 0.9)
    n = max(1, int(-(-dur // seg)))
    parts = []
    for k in range(n):
        out = dst_dir / f"overlay_{k + 1}.mp4"
        start = k * seg
        if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(seg), "-i", str(src),
                            "-vf", "scale='if(gt(iw,ih),-2,540)':'if(gt(iw,ih),540,-2)'",
                            "-c:v", "libx264", "-preset", "medium", "-b:v", f"{V_KBPS}k",
                            "-maxrate", f"{int(V_KBPS * 1.4)}k", "-bufsize", f"{V_KBPS * 2}k",
                            "-c:a", "aac", "-b:a", f"{A_KBPS}k", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(out)], check=True)
        parts.append(dict(file=f"{dst_dir.name}/{out.name}", start=round(t_offset + start, 2),
                          end=round(t_offset + min(dur, start + seg), 2)))
    return parts


def build(runs, out_dir, page_title="Boxing analysis", sheets_on=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions = []
    for spec in runs:
        rd, _, title = str(spec).partition("=")
        rd = Path(rd)
        S = json.loads((rd / "summary.json").read_text())
        sid = rd.name
        sd = out_dir / sid
        sd.mkdir(exist_ok=True)
        parts = encode_overlay(rd / "annotated.mp4", sd, S["meta"]["start"]) if (rd / "annotated.mp4").exists() else []
        clips = []
        cj = rd / "clips" / "clips.json"
        if cj.exists():
            C = json.loads(cj.read_text())
            (sd / "clips").mkdir(exist_ok=True)
            for c in C["clips"]:
                for key in ("file", "poster", "compare", "compare_poster"):
                    if c.get(key):
                        shutil.copy2(rd / c[key], sd / c[key])
                        c[key] = f"{sid}/{c[key]}"
                clips.append(c)
        sheets = []
        for img in (sorted(rd.glob("punches_*.jpg")) if sheets_on else []):
            dst = sd / img.name
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(img), "-q:v", "5", str(dst)], check=True)
            sheets.append(dict(file=f"{sid}/{img.name}", label=img.stem))
        names = {p["name"] for p in S["people"]}
        labels = {}
        for sh in sheets:  # punches_A_1 -> person label A; map via order in summary
            lab = sh["label"].split("_")[1]
            idx = ord(lab) - 65
            sh["person"] = S["people"][idx]["name"] if idx < len(S["people"]) else lab
        sessions.append(dict(id=sid, title=title or sid, meta=S["meta"], people=S["people"],
                             parts=parts, clips=clips, sheets=sheets))
    data = json.dumps(dict(title=page_title, sessions=sessions), ensure_ascii=False).replace("</", "<\\/")
    (out_dir / "index.html").write_text(TEMPLATE.replace("__TITLE__", page_title).replace("__DATA__", data))
    return out_dir


def main(argv):
    ap = argparse.ArgumentParser(prog="boxer page")
    ap.add_argument("runs", nargs="+", help="run folders, optionally run=Title")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Boxing analysis")
    ap.add_argument("--sheets", action="store_true", help="include punch snapshot sheets (off by default)")
    a = ap.parse_args(argv)
    print(build(a.runs, a.out, a.title, a.sheets))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Oswald:wght@500;600&family=Inter:wght@400;600&display=swap">
<style>
/* VOICE: a corner-man's notes after a session: direct and specific
   IDEA: the ring: each session is a round card; clips are the replays the corner shows you
   PICTURE: the overlay video with jump chips, then a wall of cropped replay clips
   COLOUR and TYPE: ring-canvas blue band, white, red-corner accent, green for corrections; Oswald + Inter
   LAYOUT: session tabs, blue hero (title, numbers, video), notes + table, clip wall, sheets, key */
:root{color-scheme:light dark;--bg:light-dark(#fff,#0d1420);--ink:light-dark(#121a26,#e9eef5);--soft:light-dark(#5a6677,#9aa7b8);
--ring:#123a73;--ring2:#0b2750;--red:#e0353b;--green:light-dark(#178a3a,#6be08f);--line:light-dark(#e3e8ef,#223047);--card:light-dark(#f4f7fb,#141e2e)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
.band{padding:clamp(22px,4vw,52px) max(5vw,16px)}.wrap{max-width:1240px;margin:auto}
h1,h2,h3{font-family:Oswald,Impact,sans-serif;font-weight:600;line-height:1.05;text-wrap:balance;margin:0 0 .45em}
h1{font-size:clamp(30px,5vw,48px)}h2{font-size:clamp(24px,3vw,32px)}h3{font-size:19px;font-weight:500}
nav{display:flex;gap:8px;overflow-x:auto;padding:10px max(5vw,16px);background:var(--ring2)}
nav a,.pill{flex:none;font:600 15px Inter,sans-serif;min-height:44px;display:inline-flex;align-items:center;padding:0 16px;border-radius:22px;
 color:#fff;text-decoration:none;border:1px solid #ffffff38;background:transparent;cursor:pointer}
nav a[aria-current=true]{background:#fff;color:var(--ring2)}
.top{background:linear-gradient(160deg,var(--ring),var(--ring2));color:#fff}
.hero{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:clamp(20px,4vw,44px);align-items:start}
.sub{color:#cfdcf0;margin:0 0 14px}
.people{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px}.pill[aria-pressed=true]{background:#fff;color:var(--ring2)}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}
.fig{background:#ffffff12;border-radius:10px;padding:12px 14px}
.fig .n{font:600 clamp(24px,3.4vw,32px)/1 Oswald,sans-serif;white-space:nowrap}.fig .n.bad{color:#ff8f93}
.fig .d{font-size:13px;color:#cfdcf0;margin-top:5px}
video{width:100%;background:#000;border-radius:10px;display:block}
.top video{max-height:76vh;box-shadow:0 18px 40px #0007}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
.chips button{font:600 14px Inter,sans-serif;min-height:44px;padding:0 13px;border-radius:22px;border:1px solid #ffffff40;background:#ffffff14;color:#fff;cursor:pointer}
.chips button:hover,.chips button:focus-visible,button:focus-visible,a:focus-visible{outline:2px solid #fff;outline-offset:2px}
.parts{font-size:13px;color:#cfdcf0;margin-top:8px}
.two{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:clamp(20px,4vw,44px)}
ol.notes{padding-left:1.3em;max-width:70ch}ol.notes li{margin:.5em 0}.tag{display:inline-block;font-size:.75em;font-weight:600;text-transform:uppercase;letter-spacing:.04em;padding:.05em .45em;border-radius:4px;background:#e8eefc;color:#1d3f8f;margin-right:.3em}ul.good{padding-left:1.3em;max-width:70ch}ul.good li{margin:.35em 0}p.dq{font-size:.85em;opacity:.75;max-width:70ch}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{padding:8px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{font-weight:600;color:var(--soft);font-size:13px}
.scroll{overflow-x:auto}
.filters{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 16px}
.filters button{font:600 14px Inter,sans-serif;min-height:44px;padding:0 14px;border-radius:22px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
.filters button[aria-pressed=true]{background:var(--ring);color:#fff;border-color:var(--ring)}
.wall{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:18px}
.clip{background:var(--card);border-radius:12px;overflow:hidden;display:flex;flex-direction:column}
.clip video{border-radius:0;aspect-ratio:3/4;object-fit:contain}
.clip .b{padding:12px 14px;display:grid;gap:6px}
.clip .k{font-size:12px;font-weight:600;color:var(--soft)}.clip .k.m{color:var(--red)}
.clip .cue{color:var(--green);font-weight:600;font-size:15px}
.clip .ex{font-size:14px;color:var(--soft)}
.clip button{justify-self:start;font:600 14px Inter,sans-serif;min-height:40px;padding:0 12px;border-radius:20px;border:1px solid var(--line);background:transparent;color:var(--ink);cursor:pointer}
.empty{color:var(--soft)}
details{border-top:1px solid var(--line);padding:12px 0}summary{cursor:pointer;font-weight:600;min-height:32px}
.sheets img{width:100%;border-radius:8px;border:1px solid var(--line);margin:10px 0}
dl.key{display:grid;grid-template-columns:minmax(0,14em) minmax(0,1fr);gap:8px 16px;margin:12px 0}dl.key dt{font-weight:600}dl.key dd{margin:0;color:var(--soft)}
.note{font-size:14px;color:var(--soft);max-width:78ch}
@media(max-width:760px){.hero,.two{grid-template-columns:minmax(0,1fr)}dl.key{grid-template-columns:minmax(0,1fr)}dl.key dd{margin-bottom:6px}}
@media(max-width:600px){table{font-size:13px}}
</style>
</head>
<body>
<nav id="tabs" aria-label="Sessions"></nav>
<header class="band top"><div class="wrap hero">
  <div>
    <h1 id="h"></h1>
    <p class="sub" id="sub"></p>
    <div class="people" id="people" role="group" aria-label="Person"></div>
    <div class="figs" id="figs"></div>
  </div>
  <div>
    <video id="v" controls playsinline preload="metadata"></video>
    <div class="parts" id="parts"></div>
    <div class="chips" id="jumps"></div>
  </div>
</div></header>
<main>
<section class="band"><div class="wrap two">
  <div><h2>What to work on</h2><ol class="notes" id="notes"></ol></div>
  <div><h2>Every punch type</h2><div class="scroll"><table><thead><tr><th>Punch</th><th>n</th><th>Speed m/s</th><th>Out ms</th><th>Back ms</th><th>Elbow°</th><th>Other hand up</th><th>Weight shift</th></tr></thead><tbody id="ptab"></tbody></table></div>
  <p class="note">Median values. Speed is the fist's top speed in the camera's view. Elbow° is measured at full extension (180° = straight arm). Weight shift is the change in front-foot load during the punch.</p></div>
</div></section>
<section class="band" style="padding-top:0"><div class="wrap">
  <h2>Replays</h2>
  <p class="note" id="clipnote"></p>
  <div class="filters" id="filters" role="group" aria-label="Clip filter"></div>
  <div class="wall" id="wall"></div>
</div></section>
<section class="band" style="padding-top:0"><div class="wrap">
  <details class="sheets" id="sheetbox"><summary>Punch snapshot sheets (onset, peak speed, extension, return)</summary><div id="sheets"></div></details>
  <details><summary>What everything on the video means</summary>
  <dl class="key">
   <dt>Stick figure</dt><dd>One colour per person. White dots are the detected joints. The small lines on the face (nose, eyes, ears) show which way the head is turned.</dd>
   <dt>Yellow dot + white line</dt><dd>Centre of mass: where your body weight balances, from a standard body-segment model (gloves included). The line drops straight down to show where it falls between your feet.</dd>
   <dt>Bar under the feet</dt><dd>Base of support, from behind the back heel to the front toes. Green: your weight is over your feet. Red: it has moved past them (off balance, usually overreaching).</dd>
   <dt>load %</dt><dd>Where your weight sits between your feet: 0% = over the back foot, 50% = centred, 100% = over the front foot, over 100% = past the front foot. It's calculated from body positions, not measured, and shown only when the feet are far enough apart in the image. Most accurate side-on.</dd>
   <dt>Wrist rings</dt><dd>Green: the glove covers the chin. Red: the hand is down.</dd>
   <dt>Punch label</dt><dd>Punch type and the fist's top speed (m/s) in the camera's view. Punches towards the camera read slower than they are.</dd>
   <dt>Small text under it</dt><dd>Technique flags. Each mistake clip below explains its flag.</dd>
   <dt>Green ghost (corrections)</dt><dd>Only in clips made with corrections switched on. It shows where the hand, head or hips should be, with a coaching cue and a side-by-side comparison with your own best clean rep.</dd>
  </dl></details>
  <details><summary>How far to trust this</summary><p class="note">The numbers come from a 2D pose model and one camera. Movement towards the camera is foreshortened, and 30 fps is coarse for punches (a jab lasts 5–8 frames). Compare sessions with each other rather than with published figures. The flags point to moments worth rewatching; they're not verdicts. Best footage: side-on, whole body in frame, fixed camera, 60 fps or more.</p></details>
</div></section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
{
const D=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=t=>`${Math.floor(t/60)}:${(t%60).toFixed(1).padStart(4,'0')}`;
const v=$('v');let S=null,P=null,filter='all',curPart=-1;
const KIND={fastest:'Fastest',combo:'Combos',mistake:'Mistakes'};
function load(part,t){if(!S.parts.length)return;if(part!==curPart){curPart=part;v.src=S.parts[part].file;}
  const go=()=>{v.currentTime=Math.max(0,t-S.parts[part].start);v.play().catch(()=>{});};
  if(t==null)return; if(v.readyState>=1&&v.src.endsWith(S.parts[part].file))go();else v.addEventListener('loadedmetadata',go,{once:true});}
function jump(t){const i=Math.max(0,S.parts.findIndex(p=>t>=p.start&&t<p.end));load(i,Math.max(S.parts[i].start,t-1.5));v.scrollIntoView({behavior:'smooth',block:'center'});}
function figs(p){const g=p.guard||{},st=p.stance||{},cm=p.center_of_mass||{},fw=p.footwork||{},pu=p.punches||{};const bt=pu.by_type||{};
  const jab=(bt.jab||{}).speed_med;const sc=pu.speed_change_pct_first_to_last;
  return [[pu.total??0,`punches${pu.per_min?`, ${pu.per_min}/min`:''}`,''],
   [g.both_up_pct!=null?g.both_up_pct+'%':'n/a','both hands up between punches',g.both_up_pct<60?'bad':''],
   [g.rear_hand_up_pct!=null?`${g.rear_hand_up_pct}% / ${g.lead_hand_up_pct}%`:'n/a','rear / lead hand up',''],
   [st.knee_lead_deg!=null?`${st.knee_lead_deg}° / ${st.knee_rear_deg}°`:'n/a','front / back knee',st.knee_lead_deg>160?'bad':''],
   [cm.height_ratio_median??'n/a','centre-of-mass height ÷ body height',cm.height_ratio_median>0.55?'bad':''],
   ...(()=>{const mf=(p.mechanics||{}).footwork||{};return mf.move_after_combo_pct!=null?[[mf.move_after_combo_pct+'%','of attacks followed by a step out or angle',mf.move_after_combo_pct<40?'bad':'']]:[[fw.head_active_pct!=null?fw.head_active_pct+'%':'n/a','of the time the head moves',fw.head_active_pct<10?'bad':'']]})(),
   [jab?jab+' m/s':'n/a',`median jab speed${sc!=null?` (${sc>0?'+':''}${sc}% first to last third)`:''}`,sc<-10?'bad':''],
   [pu.combos??0,`combinations${pu.longest_combo?`, longest ${pu.longest_combo}`:''}`,'']];}
function renderPerson(){const p=S.people.find(x=>x.name===P);
  document.querySelectorAll('#people .pill').forEach(b=>b.setAttribute('aria-pressed',b.dataset.p===P));
  $('figs').innerHTML=figs(p).map(([n,d,c])=>`<div class="fig"><div class="n ${c}">${esc(n)}</div><div class="d">${esc(d)}</div></div>`).join('');
  $('notes').innerHTML=(p.coaching&&p.coaching.length?p.coaching.filter(x=>x.severity>0).map(x=>`<li><span class="tag">${esc(x.area)}</span> ${esc(x.text)}${x.cue?`<br><b>Cue:</b> ${esc(x.cue)}`:''}${x.drill?`<br><b>Drill:</b> ${esc(x.drill)}`:''}</li>`)
    :(p.coaching_notes||[]).map(x=>`<li>${esc(x)}</li>`)).join('')
    +((p.strengths||[]).length?`</ol><h3>What's working</h3><ul class="good">${p.strengths.map(x=>`<li>${esc(x)}</li>`).join('')}</ul><ol class="notes">`:'')
    +(p.coaching||[]).filter(x=>x.severity===0).map(x=>`</ol><p class="dq">${esc(x.text)}</p><ol class="notes">`).join('');
  const bt=(p.punches||{}).by_type||{};
  $('ptab').innerHTML=Object.entries(bt).sort((a,b)=>b[1].n-a[1].n).map(([k,d])=>`<tr><td>${esc(k)}</td><td>${d.n}</td><td>${d.speed_med??''}</td><td>${d.out_time_ms??''}</td><td>${d.return_time_ms??''}</td><td>${d.elbow_ext_deg??''}</td><td>${d.other_hand_guard_pct??''}%</td><td>${d.load_shift??''}</td></tr>`).join('')||'<tr><td colspan="8">No punches detected</td></tr>';
  const mine=S.clips.filter(c=>c.person===P);
  $('jumps').innerHTML=mine.filter(c=>c.kind!=='mistake').concat(mine.filter(c=>c.kind==='mistake').slice(0,4))
    .map(c=>`<button type="button" data-t="${c.t}">${fmt(c.t)} ${esc(c.kind==='mistake'?c.flag.replace(/_/g,' '):c.title.split(':')[0])}</button>`).join('');
  const kinds=['all',...new Set(mine.map(c=>c.kind))];const hasCmp=mine.some(c=>c.compare);
  if(hasCmp)kinds.push('corrections');
  if(!kinds.includes(filter))filter='all';
  $('filters').innerHTML=kinds.map(k=>`<button type="button" data-f="${k}" aria-pressed="${k===filter}">${k==='all'?'All':k==='corrections'?'Correct way':KIND[k]||k}</button>`).join('');
  $('clipnote').textContent=mine.length?`${mine.length} cropped clips. Each plays at normal speed, then repeats in slow motion.${hasCmp?' Mistake clips show the correction as a green ghost.':' The "correct way" comparisons are opt-in: run the analysis with --corrections.'}`:'No clips for this person.';
  renderWall(mine);
  const sh=S.sheets.filter(s=>s.person===P);$('sheetbox').hidden=!sh.length;
  $('sheets').innerHTML=sh.map(s=>`<img src="${esc(s.file)}" alt="Punch snapshot sheet" loading="lazy">`).join('');}
function card(c,cmp){const vid=cmp?c.compare:c.file,po=cmp?c.compare_poster:c.poster;
  const p0=c.punches[0]||{};
  return `<article class="clip"><video src="${esc(vid)}" poster="${esc(po)}" controls playsinline preload="none" loop></video><div class="b">
  <div class="k ${c.kind==='mistake'?'m':''}">${esc(cmp?'Correct way: your best clean rep beside this one':(KIND[c.kind]||c.kind))} · ${fmt(c.t)}</div>
  <h3>${esc(c.title)}</h3>
  ${c.explain&&!cmp?`<div class="ex">${esc(c.explain)}</div>`:''}
  ${c.cue?`<div class="cue">${esc(c.cue)}</div>`:''}
  ${c.punches.length>1?`<div class="ex">${c.punches.map(p=>esc(p.name)+' '+p.speed+' m/s').join(' · ')}</div>`:`<div class="ex">${esc(p0.name)} ${p0.speed} m/s${p0.flags?' · '+esc(p0.flags.replace(/,/g,', ').replace(/_/g,' ')):''}</div>`}
  <button type="button" data-t="${c.t}">Show in full video</button></div></article>`;}
function renderWall(mine){let list;
  if(filter==='corrections')list=mine.filter(c=>c.compare).map(c=>card(c,true));
  else list=mine.filter(c=>filter==='all'||c.kind===filter).map(c=>card(c,false));
  $('wall').innerHTML=list.join('')||'<p class="empty">Nothing in this category.</p>';}
function renderSession(id){S=D.sessions.find(s=>s.id===id)||D.sessions[0];curPart=-1;
  document.querySelectorAll('#tabs a').forEach(a=>a.setAttribute('aria-current',a.dataset.id===S.id));
  $('h').textContent=S.title;
  const m=S.meta;$('sub').textContent=`${m.video} · ${fmt(m.start)}–${fmt(m.end)} · ${S.people.map(p=>`${p.name} ${p.seconds_visible}s visible`).join(', ')}`;
  $('people').innerHTML=S.people.map(p=>`<button type="button" class="pill" data-p="${esc(p.name)}">${esc(p.name)}</button>`).join('');
  if(!S.people.some(p=>p.name===P))P=(S.people.slice().sort((a,b)=>((b.punches||{}).total||0)-((a.punches||{}).total||0))[0]||{}).name;
  $('parts').innerHTML=S.parts.length>1?'Part: '+S.parts.map((p,i)=>`<button type="button" class="pill" data-part="${i}" style="min-height:36px;padding:0 10px">${fmt(p.start)}</button>`).join(' '):'';
  load(0,null);renderPerson();}
$('tabs').innerHTML=D.sessions.map(s=>`<a href="#${esc(s.id)}" data-id="${esc(s.id)}">${esc(s.title)}</a>`).join('');
document.addEventListener('click',e=>{const t=e.target.closest('[data-t]');if(t){jump(+t.dataset.t);return;}
  const p=e.target.closest('[data-p]');if(p){P=p.dataset.p;renderPerson();return;}
  const f=e.target.closest('[data-f]');if(f){filter=f.dataset.f;renderPerson();return;}
  const pt=e.target.closest('[data-part]');if(pt){load(+pt.dataset.part,S.parts[+pt.dataset.part].start);}});
const route=()=>renderSession(location.hash.slice(1));window.addEventListener('hashchange',route);route();
}
</script>
</body>
</html>
"""
