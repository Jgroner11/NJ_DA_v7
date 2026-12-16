"""figures/viewer.html: one page to browse every figure and flip between sessions.

It copies nothing. It holds a list of the files under figures/ and shows them
in place by relative path: HTML figures in a frame (still interactive), PNGs
as images, MP4s in a player. Rebuild it after making figures (the CLI does this
at the end of every command that writes them; `python -m maze_umap viewer`
does it on its own), since a page opened from disk cannot list folders itself.

The same figure in different sessions is the same path below figures/<session>/.
Names that hold a time window, trial range or frame time (videos and frames)
are matched with those parts blanked out, so jump_review_full_0s_5014s_100ms.mp4
in session 26 and jump_review_full_0s_3260s_100ms.mp4 in session 27 count as one
figure; when a session has several (e.g. two frames), a dropdown picks one.
"""

import json
import re
from datetime import datetime
from pathlib import Path

from ..config import FIGURES, sessions

SHOW = {'.html': 'html', '.png': 'image', '.jpg': 'image', '.jpeg': 'image', '.svg': 'image', '.mp4': 'video'}
DATA = {'.csv', '.npz'}                         # not shown, but linked from the figure of the same name
VIEWER = 'viewer.html'
LINKS = 'links'
ALL = 'all'          # figures/all/<same path>: a figure averaged over sessions, a session of its own here                                 # figures/links/: small pages that open the viewer on one figure

# parts of a name that differ between sessions for the same kind of figure
VARYING = [(re.compile(r'(?<![\d.])\d+s_\d+s(?=_)'), '<window>'),     # video time window: 0s_5014s
           (re.compile(r'trials_\d+-\d+'), 'trials_<range>'),
           (re.compile(r'frame_[\d.]+s'), 'frame_<time>')]


def family(stem):
    for pat, rep in VARYING:
        stem = pat.sub(rep, stem)
    return stem


def scan(root=FIGURES):
    """One dict per viewable file below root: path (relative, '/'), session (or ''),
    folder (below the session), name, stem, family, kind, data (sibling data files), mtime."""
    known = [str(s.session) for s in sessions()] + [ALL]
    files = [p for p in root.rglob('*') if p.is_file() and p.name != VIEWER
             and p.relative_to(root).parts[0] != LINKS]
    data = {}
    for p in files:
        if p.suffix.lower() in DATA:
            data.setdefault((p.parent, p.stem), []).append(p.relative_to(root).as_posix())
    out = []
    for p in files:
        kind = SHOW.get(p.suffix.lower())
        if not kind:
            continue
        rel = p.relative_to(root)
        session = rel.parts[0] if len(rel.parts) > 1 and rel.parts[0] in known else ''
        folder = '/'.join(rel.parts[1 if session else 0:-1])
        out.append(dict(path=rel.as_posix(), session=session, folder=folder, name=p.name, stem=p.stem,
                        family=f'{folder}/{family(p.stem)}{p.suffix.lower()}'.lstrip('/'), kind=kind,
                        data=sorted(data.get((p.parent, p.stem), [])),
                        mtime=datetime.fromtimestamp(p.stat().st_mtime).strftime('%Y-%m-%d %H:%M')))
    return sorted(out, key=lambda f: (f['family'], f['session'], f['name']))


def build(root=FIGURES, log=print):
    """Write root/viewer.html and return its path."""
    files = scan(root)
    order = [dict(id=str(s.session), label=str(s.session), title=f'session {s.session} · {s.date} · subject {s.subject_id}')
             for s in sessions()]
    if len({s.subject_id for s in sessions()}) > 1:          # several mice: say whose session it is
        for o, s in zip(order, sessions()):
            o['label'] = f'{s.subject_id}/{s.session}'
    if any(f['session'] == ALL for f in files):              # figures/all/: the mean over sessions, after them
        order.append(dict(id=ALL, label='all', title='the mean over all sessions'))
    if any(not f['session'] for f in files):
        order.append(dict(id='', label='other', title='figures not inside a session folder'))
    path = root / VIEWER
    path.write_text(PAGE.replace('/*DATA*/', json.dumps(dict(files=files, sessions=order,
                                                              built=datetime.now().strftime('%Y-%m-%d %H:%M')))),
                    encoding='utf-8')
    log(f'  viewer: {len(files)} figures -> {path}')
    return path


def link(figure, root=FIGURES, log=print):
    """Write root/links/<figure with / as _>.html: a page that opens the viewer on this
    figure (a path below root, e.g. 26/jumps/full/raster_10ms.html). It exists because a
    link from PowerPoint or Teams can't carry the viewer's #figure@session part reliably;
    the page holds it instead. Returns its path."""
    from urllib.parse import quote
    figure = Path(figure).as_posix().strip('/')
    p = root / figure
    if not p.is_file():
        raise SystemExit(f'no figure {figure} in {root}')
    f = next((f for f in scan(root) if f['path'] == figure), None)
    if f is None:
        raise SystemExit(f'{figure} is not a figure the viewer shows')
    target = f'../{VIEWER}#{quote(f["family"], safe="")}@{f["session"]}@{quote(f["name"], safe="")}'
    out = root / LINKS / (figure.replace('/', '_'))
    out.parent.mkdir(exist_ok=True)
    out.write_text(f'<!doctype html><meta charset="utf-8"><title>{figure}</title>'
                   f'<meta http-equiv="refresh" content="0; url={target}">'
                   f'<a href="{target}">open {figure} in the figure viewer</a>', encoding='utf-8')
    log(f'  link: {out}')
    return out


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>figures</title>
<style>
  html, body { height: 100%; margin: 0; }
  body { font-family: Arial, sans-serif; font-size: 14px; color: #222; display: flex; }
  #side { flex: 0 0 300px; display: flex; flex-direction: column; border-right: 1px solid #ddd; background: #fafafa; }
  #side input { margin: 8px; padding: 5px 8px; border: 1px solid #bbb; border-radius: 4px; font-size: 14px; }
  #list { flex: 1; overflow-y: auto; padding-bottom: 12px; }
  .folder { font-weight: bold; color: #555; padding: 8px 10px 2px; font-size: 12px; text-transform: none; }
  .item { padding: 3px 10px 3px 18px; cursor: pointer; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .item:hover { background: #eee; }
  .item.on { background: #dde8f7; }
  .item .n { color: #999; font-size: 11px; float: right; }
  #main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  #bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 6px 10px; border-bottom: 1px solid #ddd; }
  #sessions button { font-size: 14px; padding: 3px 10px; margin-right: 2px; border: 1px solid #bbb; border-radius: 4px;
                     background: #fff; cursor: pointer; }
  #sessions button.on { background: #2b6cb0; border-color: #2b6cb0; color: #fff; }
  #sessions button:disabled { color: #bbb; border-color: #e3e3e3; cursor: default; }
  #variant { font-size: 13px; max-width: 360px; }
  #info { color: #666; font-size: 12px; margin-left: auto; }
  #info a { color: #2b6cb0; }
  #view { flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; background: #fff; }
  #view iframe { width: 100%; height: 100%; border: 0; }
  #view img, #view video { max-width: 100%; max-height: 100%; }
  #view .empty { color: #999; }
  .keys { color: #999; font-size: 11px; padding: 0 10px 6px; }
</style></head>
<body>
<div id="side"><input id="q" placeholder="filter (e.g. raster, 10ms, videos)" autocomplete="off">
  <div id="list"></div>
  <div class="keys">&larr; &rarr; session · &uarr; &darr; figure · keys work when the page outside the figure has focus<br><span id="built"></span></div></div>
<div id="main"><div id="bar"><span id="sessions"></span><select id="variant" style="display: none"></select><span id="info"></span></div>
  <div id="view"><div class="empty">pick a figure on the left</div></div></div>
<script>
const D = /*DATA*/;
const $ = id => document.getElementById(id);
const fams = new Map();                                   // family -> its files
for (const f of D.files) { if (!fams.has(f.family)) fams.set(f.family, []); fams.get(f.family).push(f); }
const famList = [...fams.keys()];
let fam = null, sess = null, file = null, shown = [];
const thrBy = {};                                         // figure -> the threshold last set on its slider
addEventListener("message", e => {                        // a figure page reports its threshold slider
  const f = $("view").querySelector("iframe");
  if (f && e.source === f.contentWindow && e.data && e.data.maze_umap === "threshold" && fam) thrBy[fam] = e.data.value;
});
$("built").textContent = "list made " + D.built + " (rerun a command or `python -m maze_umap viewer` to refresh)";

function label(family) { return family.split("/").pop(); }
function folderOf(family) { const p = family.split("/"); p.pop(); return p.join("/") || "(top)"; }

function renderList() {
  const q = $("q").value.toLowerCase().split(/\s+/).filter(Boolean);
  shown = famList.filter(k => q.every(w => k.toLowerCase().includes(w) ||
                                           fams.get(k).some(f => f.name.toLowerCase().includes(w))));
  const L = $("list"); L.replaceChildren();
  let last = null;
  for (const k of shown) {
    const fo = folderOf(k);
    if (fo !== last) { const h = document.createElement("div"); h.className = "folder"; h.textContent = fo; L.appendChild(h); last = fo; }
    const d = document.createElement("div"); d.className = "item" + (k === fam ? " on" : ""); d.title = k;
    const ss = new Set(fams.get(k).map(f => f.session));
    d.innerHTML = '<span class="n"></span>'; d.firstChild.textContent = [...ss].map(s => s || "other").join(" ");
    d.appendChild(document.createTextNode(label(k)));
    d.onclick = () => choose(k, sess);
    L.appendChild(d);
  }
}

function choose(k, wantSession, wantName) {
  const fs = fams.get(k);
  if (!fs) return;
  const have = D.sessions.map(s => s.id).filter(id => fs.some(f => f.session === id));
  const s = have.includes(wantSession) ? wantSession : have[0];
  const opts = fs.filter(f => f.session === s);
  // same file name if this session has it, else the variant at the same position, else the first
  let pick = opts.find(f => f.name === wantName);
  if (!pick && file && fam === k) { const i = fams.get(k).filter(f => f.session === sess).indexOf(file); pick = opts[i]; }
  pick = pick || opts[0];
  const keepTime = file && file.kind === "video" && pick.kind === "video" ? $("view").querySelector("video")?.currentTime : null;
  fam = k; sess = s; file = pick;
  location.hash = encodeURIComponent(k) + "@" + s + "@" + encodeURIComponent(pick.name);
  // session buttons
  const B = $("sessions"); B.replaceChildren();
  for (const o of D.sessions) {
    const b = document.createElement("button"); b.textContent = o.label; b.title = o.title;
    b.disabled = !have.includes(o.id); if (o.id === s) b.className = "on";
    b.onclick = () => choose(k, o.id, file.name);
    B.appendChild(b);
  }
  // variants within the session
  const V = $("variant"); V.replaceChildren(); V.style.display = opts.length > 1 ? "" : "none";
  opts.forEach((f, i) => { const o = document.createElement("option"); o.value = i; o.textContent = f.name; V.appendChild(o); });
  V.value = opts.indexOf(pick);
  V.onchange = () => choose(k, s, opts[+V.value].name);
  // the figure itself
  const W = $("view"); W.replaceChildren();
  let el;
  if (pick.kind === "html") { el = document.createElement("iframe"); el.src = pick.path + (k in thrBy ? "#thr=" + thrBy[k] : ""); }
  else if (pick.kind === "image") { el = document.createElement("img"); el.src = pick.path; }
  else { el = document.createElement("video"); el.src = pick.path; el.controls = true; el.preload = "metadata";
         if (keepTime) el.addEventListener("loadedmetadata", () => { el.currentTime = Math.min(keepTime, el.duration || keepTime); }, {once: true}); }
  W.appendChild(el);
  const I = $("info"); I.replaceChildren();
  const a = document.createElement("a"); a.href = pick.path; a.target = "_blank"; a.textContent = pick.path; I.appendChild(a);
  I.appendChild(document.createTextNode("  ·  " + pick.mtime));
  for (const p of pick.data) { I.appendChild(document.createTextNode("  ·  ")); const c = document.createElement("a"); c.href = p; c.textContent = p.split("/").pop(); I.appendChild(c); }
  renderList();
  document.querySelector(".item.on")?.scrollIntoView({block: "nearest"});
}

function stepSession(d) {
  if (!fam) return;
  const have = D.sessions.map(s => s.id).filter(id => fams.get(fam).some(f => f.session === id));
  const i = have.indexOf(sess);
  if (have.length > 1) choose(fam, have[(i + d + have.length) % have.length], file.name);
}
function stepFigure(d) {
  if (!shown.length) return;
  const i = shown.indexOf(fam);
  choose(shown[i < 0 ? 0 : Math.min(Math.max(i + d, 0), shown.length - 1)], sess, null);
}
addEventListener("keydown", e => {
  if (e.target === $("q") || e.target.tagName === "SELECT") { if (e.key === "Escape") e.target.blur(); return; }
  if (e.target.tagName === "VIDEO" && (e.key === "ArrowLeft" || e.key === "ArrowRight")) return;
  const act = {ArrowLeft: () => stepSession(-1), ArrowRight: () => stepSession(1),
               ArrowUp: () => stepFigure(-1), ArrowDown: () => stepFigure(1)}[e.key];
  if (act) { e.preventDefault(); act(); }
});
$("q").addEventListener("input", renderList);
renderList();
const [h, hs, hn] = location.hash.slice(1).split("@");
if (h && fams.has(decodeURIComponent(h))) choose(decodeURIComponent(h), hs, decodeURIComponent(hn || ""));
</script></body></html>
"""
