"""Figures for the analyses: they read the analyses' tables and never compute anything heavy."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..registry import get
from .common import category_style
from .umap import _scene, traces


def maze_background(session, fig, row=None, col=None):
    """The session's maze image under a pixel-coordinate plot."""
    img = session.maze_image
    kw = dict(row=row, col=col) if row else {}
    fig.add_trace(go.Image(z=img, hoverinfo='skip'), **kw)
    fig.update_yaxes(autorange='reversed', scaleanchor='x', showticklabels=False, **kw)
    fig.update_xaxes(showticklabels=False, **kw)
    return fig


# ── jumps ──
def jump_histogram(steps, threshold, title):
    d = steps.distance.to_numpy()
    fig = go.Figure(go.Histogram(x=d, nbinsx=200, marker_color='#555'))
    fig.add_vline(x=threshold, line_color='#D62728', annotation_text=f'threshold {threshold}')
    fig.update_layout(title=f'{title} · {(d >= threshold).sum()} of {len(d)} steps at or above {threshold}',
                      xaxis_title='UMAP distance to the next bin', yaxis_type='log', yaxis_title='steps')
    return fig


def jump_map(session, steps, threshold, title):
    j = steps[(steps.distance >= threshold) & steps.head_x.notna()].sort_values('distance')
    fig = maze_background(session, go.Figure())
    fig.add_trace(go.Scatter(x=j.head_x, y=j.head_y, mode='markers',
                             marker=dict(size=5, color=j.distance, colorscale='Inferno', showscale=True,
                                         colorbar=dict(title='distance')),
                             text=[f'trial {t}, {d:.2f}' for t, d in zip(j.trial, j.distance)], hoverinfo='text'))
    fig.update_layout(title=f'{title} · {len(j)} jumps at head position', width=900, height=800)
    return fig


SESSION_SYMBOLS = ['circle', 'diamond', 'square', 'triangle-up', 'x', 'star']

# Sent to the viewer when a page's threshold slider moves; the viewer passes the value
# back (#thr=...) to the next page of the same figure, e.g. another session's.
THRESHOLD_JS = """
  function initialThreshold() {
    const m = /[#&]thr=([0-9.eE+-]+)/.exec(location.hash);
    return m ? +m[1] : null;
  }
  function reportThreshold(t) {
    if (window.parent !== window) window.parent.postMessage({maze_umap: "threshold", value: t}, "*");
  }
"""


def jump_bars_page(by_session, current, label, threshold, title):
    """One HTML page of jumps by label value, with a threshold slider: three bar charts,
    jumps, jumps per trial and jumps per second.

    by_session: {session: (floor, groups)} from jumps.group_distances, for every session
    available. current: the session the page shows, or None for the mean over all of
    them, where each session is also a marker on every chart (a label value missing from
    a session is left out of its mean, and every session counts equally). The slider is
    logarithmic, from the highest floor of any session (so a threshold is valid in all of
    them) to the largest distance, and starts at threshold, or at #thr=... in the page's
    address (the viewer sets it, to carry a threshold across sessions).
    """
    import json
    from plotly.offline import get_plotlyjs_version

    codes = sorted({v for _, g in by_session.values() for v in g})
    names, colours = category_style(label, np.array(codes))
    types = [dict(code=str(v), name=names.get(v, str(v)), colour=colours.get(v, '#777')) for v in codes]
    lo = max(f for f, _ in by_session.values())
    hi = max(float(g['distances'][0]) for _, gs in by_session.values() for g in gs.values() if len(g['distances']))
    shown = list(by_session) if current is None else [current]
    order = [str(k) for k in shown]
    sessions = {str(k): {str(v): dict(n=g['trials'], s=g['seconds'], d=np.round(g['distances'][g['distances'] >= lo], 4).tolist())
                         for v, g in by_session[k][1].items()} for k in shown}
    data = dict(types=types, sessions=sessions, order=order, mean=current is None, lo=lo, hi=hi,
                start=min(max(threshold, lo), hi))
    x = [t['name'] for t in types]
    c = [t['colour'] for t in types]
    who = f'mean of sessions {", ".join(order)}' if current is None else f'session {current}'
    metrics = ['jumps', 'jumps per trial', 'jumps per second']
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07, subplot_titles=metrics)
    for i, m in enumerate(metrics):                    # traces 0-2: the bars
        if current is None:
            fig.add_trace(go.Bar(x=x, y=[0] * len(x), marker_color=c, opacity=0.6, showlegend=False,
                                 hovertemplate=f'%{{x}}<br>mean {m}: %{{y:.3f}}<extra></extra>'), row=1, col=i + 1)
        else:
            fig.add_trace(go.Bar(x=x, y=[0] * len(x), marker_color=c, showlegend=False, customdata=[[0, 0, 0]] * len(x),
                                 hovertemplate='%{x}<br>%{y:.3f}<br>%{customdata[0]} jumps · %{customdata[1]} trials · '
                                               '%{customdata[2]:.0f} s<extra></extra>'), row=1, col=i + 1)
    if current is None:                                # traces 3...: one marker trace per session and chart
        for i, m in enumerate(metrics):
            for k, sname in enumerate(order):
                fig.add_trace(go.Scatter(x=x, y=[None] * len(x), mode='markers', name=f'session {sname}',
                                         legendgroup=sname, showlegend=i == 0,
                                         marker=dict(symbol=SESSION_SYMBOLS[k % len(SESSION_SYMBOLS)], size=9,
                                                     color='#222', line=dict(width=1, color='white')),
                                         hovertemplate=f'session {sname}<br>%{{x}}: %{{y:.3f}} {m}<extra></extra>'),
                              row=1, col=i + 1)
    fig.update_xaxes(tickangle=-40)
    fig.update_yaxes(rangemode='tozero', gridcolor='#EEE')
    fig.update_layout(title=f'{title} · jumps by {label}', height=620, plot_bgcolor='white', bargap=0.25,
                      legend=dict(orientation='h', x=1, xanchor='right', y=1.12), margin=dict(t=110, b=160))
    div = 'bars'
    note = ('Bars: the mean over sessions, each session counting equally; markers: each session. '
            if current is None else '')
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{title} · jumps by {label}</title>
<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script>
<style>
  body {{ font-family: Arial, sans-serif; color: #222; margin: 0; }}
  .ctl {{ display: flex; gap: 10px; align-items: flex-end; font-size: 14px; margin: 10px 60px 0 16px; }}
  .ctl label {{ flex: none; padding-bottom: 2px; }}
  .slider {{ flex: 1; position: relative; padding-top: 18px; }}
  .slider input {{ width: 100%; margin: 0; }}
  .bubble {{ position: absolute; top: 0; white-space: nowrap; font-size: 12px; transform: translateX(-50%); }}
  .note {{ color: #666; font-size: 12px; margin: 4px 16px; }}
</style></head><body>
<div class="ctl"><label>threshold</label><div class="slider"><span class="bubble" id="l"></span>
  <input type="range" id="s" min="0" max="400" step="1"></div></div>
<div class="note">{note}A jump is an in-trial step at or above the threshold. The slider runs from {lo:.3f} to {hi:.3f}
  (logarithmic); the same value is used for every session, and the viewer keeps it when you switch session.</div>
{fig.to_html(full_html=False, include_plotlyjs=False, div_id=div)}
<script>
(function () {{
  const D = {json.dumps(data)}, id = "{div}";
  {THRESHOLD_JS}
  const s = document.getElementById("s"), l = document.getElementById("l");
  const thr = v => D.lo * Math.pow(D.hi / D.lo, v / 400);
  const pos = t => Math.round(400 * Math.log(t / D.lo) / Math.log(D.hi / D.lo));
  function count(d, t) {{                                  // d is largest first: how many are >= t
    let a = 0, b = d.length;
    while (a < b) {{ const m = (a + b) >> 1; if (d[m] >= t) a = m + 1; else b = m; }}
    return a;
  }}
  function values(sname, t) {{                             // per type: [jumps, per trial, per second, trials, seconds] or null
    const S = D.sessions[sname];
    return D.types.map(T => {{ const g = S[T.code]; if (!g) return null; const j = count(g.d, t); return [j, j / g.n, j / g.s, g.n, g.s]; }});
  }}
  const mean = v => {{ v = v.filter(x => x !== null); return v.length ? v.reduce((a, b) => a + b) / v.length : null; }};
  function draw(t) {{
    const per = D.order.map(sn => values(sn, t));        // [session][type]
    let total = 0;
    if (D.mean) {{
      const bars = [0, 1, 2].map(m => D.types.map((_, i) => mean(per.map(p => p[i] ? p[i][m] : null))));
      Plotly.restyle(id, {{y: bars}}, [0, 1, 2]);
      const ys = [], idx = [];
      [0, 1, 2].forEach(m => per.forEach((p, k) => {{ ys.push(p.map(v => v ? v[m] : null)); idx.push(3 + m * D.order.length + k); }}));
      Plotly.restyle(id, {{y: ys}}, idx);
      total = per.reduce((a, p) => a + p.reduce((b, v) => b + (v ? v[0] : 0), 0), 0) / per.length;
      l.textContent = "distance >= " + t.toFixed(3) + "  ·  " + total.toFixed(1) + " jumps per session on average";
    }} else {{
      const r = per[0], cd = r.map(v => v ? [v[0], v[3], v[4]] : [0, 0, 0]);
      Plotly.restyle(id, {{y: [0, 1, 2].map(m => r.map(v => v ? v[m] : null)), customdata: [cd, cd, cd]}}, [0, 1, 2]);
      total = r.reduce((a, v) => a + (v ? v[0] : 0), 0);
      l.textContent = "distance >= " + t.toFixed(3) + "  ·  " + total + " jumps in session " + D.order[0];
    }}
    const W = s.clientWidth, f = +s.value / 400, half = l.offsetWidth / 2, x = 8 + f * (W - 16);
    l.style.left = Math.min(Math.max(x, half), W - half) + "px";
  }}
  s.addEventListener("input", () => {{ const t = thr(+s.value); draw(t); reportThreshold(t); }});
  const t0 = initialThreshold();
  const start = Math.min(Math.max(t0 !== null ? t0 : D.start, D.lo), D.hi);
  s.value = pos(start);
  draw(start);
  addEventListener("resize", () => draw(thr(+s.value)));
}})();
</script></body></html>"""


def jump_speed_page(by_session, threshold, title):
    """HTML page: mean head speed around jumps, with a threshold slider and a dashed line at
    the mean in-trial speed.

    by_session: {session: r} from speed.around_jumps (all on speed.THRESHOLDS). One session:
    its mean over jumps ± SEM over trials. Several: the mean over sessions (each counting equally) in
    red ± SEM over sessions, and the dashed line at the mean of their mean speeds;
    the slider then only offers thresholds every session has enough jumps at. The slider
    starts nearest threshold, or #thr=... from the viewer. The y axis stays put as it moves.
    """
    import json
    from plotly.offline import get_plotlyjs_version

    names = [str(k) for k in by_session]
    rs = list(by_session.values())
    o = np.round(rs[0]['offsets'], 4).tolist()
    valid = np.all([np.isfinite(r['mean']).any(axis=1) for r in rs], axis=0)
    rows = np.flatnonzero(valid)
    if not len(rows):
        raise ValueError('no threshold has enough jumps in every session')
    th = rs[0]['thresholds'][rows]
    rnd = lambda a: [[None if not np.isfinite(x) else round(float(x), 2) for x in row] for row in a]
    single = len(rs) == 1
    if single:
        r = rs[0]
        mean, sem = r['mean'][rows], r['sem'][rows]
        steady = r['n'][rows] >= 30                                         # y axis: thresholds with 30+ jumps, so a few noisy
        top = np.nanmax((mean + sem)[steady] if steady.any() else mean + sem)  # high ones don't squash the rest
        data = dict(th=np.round(th, 4).tolist(), n=[[int(x)] for x in r['n'][rows]], mean=rnd(mean), sem=rnd(sem),
                    nt=[int(x) for x in r['n_trials'][rows]])
    else:
        per = np.array([r['mean'][rows] for r in rs])                     # session x threshold x offset
        mean = np.nanmean(per, axis=0)
        sem = np.nanstd(per, axis=0, ddof=1) / np.sqrt(np.isfinite(per).sum(axis=0))    # over sessions, not jumps
        steady = np.min([r['n'][rows] for r in rs], axis=0) >= 30
        top = np.nanmax((mean + sem)[steady] if steady.any() else mean + sem)
        data = dict(th=np.round(th, 4).tolist(), n=[[int(r['n'][i]) for r in rs] for i in rows], mean=rnd(mean), sem=rnd(sem))
    speed = float(np.mean([r['mean_speed'] for r in rs]))
    top = max(top, speed) * 1.1
    start = int(np.argmin(np.abs(np.log(th / threshold))))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=o + o[::-1], y=[0] * (2 * len(o)), mode='lines', fill='toself', fillcolor='rgba(203,24,29,0.2)',
                             line=dict(width=0), hoverinfo='skip',
                             name='± SEM over trials' if single else f'± SEM over sessions (n = {len(rs)})'))  # 0: SEM band
    if single:
        fig.add_trace(go.Scatter(x=o, y=[0] * len(o), line=dict(color='#cb181d', width=2.5), name='mean over jumps',
                                 hovertemplate='%{x:.2f} s<br>%{y:.1f} px/s<extra>jumps</extra>'))  # 1: mean
    else:
        fig.add_trace(go.Scatter(x=o, y=[0] * len(o), line=dict(color='#cb181d', width=3),
                                 name=f'mean of sessions {", ".join(names)}',
                                 hovertemplate='%{x:.2f} s<br>%{y:.1f} px/s<extra>mean</extra>'))  # 1: mean
    fig.add_hline(y=speed, line=dict(color='#555', dash='dash', width=1.5),
                  annotation_text=f'mean in-trial speed {speed:.0f} px/s', annotation_position='top left')
    fig.add_vline(x=0, line=dict(color='#222', dash='dot', width=1))
    fig.update_xaxes(title='time from jump (s)', zeroline=False, gridcolor='#EEE')
    fig.update_yaxes(title='head speed (pixels/s)', range=[0, top], gridcolor='#EEE')
    fig.update_layout(title=f'{title} · head speed around jumps', height=560, plot_bgcolor='white',
                      legend=dict(x=0.99, xanchor='right', y=0.01, yanchor='bottom'), margin=dict(t=70))
    what = ('Red: mean headstage speed (± SEM over trials) around every in-trial jump at or above the threshold'
            if single else
            f'Red: the mean (± SEM over sessions, n = {len(rs)}) of sessions {", ".join(names)}, each counting equally, of their mean headstage speed around '
            'in-trial jumps at or above the threshold. The slider only offers thresholds every '
            'session has at least 10 jumps at')
    dashed = 'the mean speed over all in-trial time' if single else 'the mean of the sessions\' mean in-trial speeds'
    div = 'speed'
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{title} · head speed around jumps</title>
<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script>
<style>
  body {{ font-family: Arial, sans-serif; color: #222; margin: 0; }}
  .ctl {{ display: flex; gap: 10px; align-items: flex-end; font-size: 14px; margin: 10px 60px 0 16px; }}
  .ctl label {{ flex: none; padding-bottom: 2px; }}
  .slider {{ flex: 1; position: relative; padding-top: 18px; }}
  .slider input {{ width: 100%; margin: 0; }}
  .bubble {{ position: absolute; top: 0; white-space: nowrap; font-size: 12px; transform: translateX(-50%); }}
  .note {{ color: #666; font-size: 12px; margin: 4px 16px; }}
</style></head><body>
<div class="ctl"><label>threshold</label><div class="slider"><span class="bubble" id="l"></span>
  <input type="range" id="s" min="0" max="{len(th) - 1}" step="1"></div></div>
<div class="note">{what}. Time 0 is the boundary between the jump's two bins. Dashed: {dashed}. Speed from the 40 fps
  tracking, smoothed with a 100 ms Gaussian. The viewer keeps the threshold when you switch session.</div>
{fig.to_html(full_html=False, include_plotlyjs=False, div_id=div)}
<script>
(function () {{
  const D = {json.dumps(data)}, o = {json.dumps(o)}, names = {json.dumps(names)}, id = "{div}";
  {THRESHOLD_JS}
  const s = document.getElementById("s"), l = document.getElementById("l");
  function draw(i) {{
    const m = D.mean[i], e = D.sem[i];
    const up = m.map((v, j) => v === null ? null : v + e[j]), dn = m.map((v, j) => v === null ? null : v - e[j]);
    Plotly.restyle(id, {{y: [up.concat(dn.slice().reverse()), m]}}, [0, 1]);
    l.textContent = "distance >= " + D.th[i].toFixed(3) + "  ·  " + (names.length === 1 ? D.n[i][0] + " jumps in " + D.nt[i] + " trials"
      : "jumps: " + names.map((nm, k) => nm + " " + D.n[i][k]).join(", "));
    const W = s.clientWidth, f = D.th.length > 1 ? i / (D.th.length - 1) : 0, half = l.offsetWidth / 2, x = 8 + f * (W - 16);
    l.style.left = Math.min(Math.max(x, half), W - half) + "px";
  }}
  const nearest = t => {{ let b = 0; D.th.forEach((v, i) => {{ if (Math.abs(Math.log(v / t)) < Math.abs(Math.log(D.th[b] / t))) b = i; }}); return b; }};
  s.addEventListener("input", () => {{ draw(+s.value); reportThreshold(D.th[+s.value]); }});
  const t0 = initialThreshold();
  s.value = t0 !== null ? nearest(t0) : {start};
  draw(+s.value);
  addEventListener("resize", () => draw(+s.value));
}})();
</script></body></html>"""


def onset_umap_speed_figure(by_session, title):
    """Mean UMAP speed around movement onsets. by_session: {session: r} from onset.umap_speed_around.
    One session: mean over onsets ± SEM over trials. Several: the mean of the sessions' curves (each
    counting equally) ± SEM over sessions. Dashed: the mean in-trial UMAP speed (mean over sessions)."""
    names = [str(k) for k in by_session]
    rs = list(by_session.values())
    o = rs[0]['offsets']
    if len(rs) == 1:
        mean, sem = rs[0]['mean'], rs[0]['sem']
        band, line = '± SEM over trials', f'mean over {int(rs[0]["n"])} onsets in {int(rs[0]["n_trials"])} trials'
    else:
        per = np.array([r['mean'] for r in rs])
        mean = np.nanmean(per, axis=0)
        sem = np.nanstd(per, axis=0, ddof=1) / np.sqrt(np.isfinite(per).sum(axis=0))
        band = f'± SEM over sessions (n = {len(rs)})'
        line = 'mean of sessions ' + ', '.join(f'{k} ({int(r["n"])} onsets)' for k, r in zip(names, rs))
    level = float(np.mean([r['mean_speed'] for r in rs]))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[o, o[::-1]], y=np.r_[mean + sem, (mean - sem)[::-1]], mode='lines', fill='toself',
                             fillcolor='rgba(33,102,172,0.2)', line=dict(width=0), hoverinfo='skip', name=band))
    fig.add_trace(go.Scatter(x=o, y=mean, line=dict(color='#2166AC', width=2.5), name=line,
                             hovertemplate='%{x:.2f} s<br>%{y:.2f} /s<extra></extra>'))
    fig.add_hline(y=level, line=dict(color='#555', dash='dash', width=1.5),
                  annotation_text=f'mean in-trial UMAP speed {level:.2f} /s', annotation_position='top left')
    fig.add_vline(x=0, line=dict(color='#222', dash='dot', width=1))
    fig.update_xaxes(title='time from movement onset (s)', zeroline=False, gridcolor='#EEE')
    fig.update_yaxes(title='UMAP trajectory speed (embedding distance / s)', rangemode='tozero', gridcolor='#EEE')
    fig.update_layout(title=f'{title} · UMAP speed around movement onsets', height=560, plot_bgcolor='white',
                      legend=dict(x=0.99, xanchor='right', y=0.01, yanchor='bottom'), margin=dict(t=70))
    return fig


def umap_by_head_speed_figure(by_session, title):
    """Mean UMAP speed in each head-speed bin. by_session: {session: r} from speed.umap_by_head_speed.
    One session: mean over steps ± SEM over trials. Several: the mean of the sessions' means ± SEM over
    sessions, only in bins every session has."""
    names = [str(k) for k in by_session]
    rs = list(by_session.values())
    x = rs[0]['centres']
    if len(rs) == 1:
        mean, sem = rs[0]['mean'], rs[0]['sem']
        band, line = '± SEM over trials', f'mean over steps, session {names[0]}'
        hover = [f'{int(a)} steps, {int(b)} trials' for a, b in zip(rs[0]['n'], rs[0]['n_trials'])]
    else:
        per = np.array([r['mean'] for r in rs])
        every = np.isfinite(per).all(axis=0)
        mean = np.where(every, per.mean(axis=0), np.nan)
        sem = np.where(every, per.std(axis=0, ddof=1) / np.sqrt(len(rs)), np.nan)
        band, line = f'± SEM over sessions (n = {len(rs)})', f'mean of sessions {", ".join(names)}'
        hover = [', '.join(f'{k}: {int(r["n"][i])}' for k, r in zip(names, rs)) + ' steps' for i in range(len(x))]
    ok = np.isfinite(mean)
    xs, m, e = x[ok], mean[ok], sem[ok]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[xs, xs[::-1]], y=np.r_[m + e, (m - e)[::-1]], mode='lines', fill='toself',
                             fillcolor='rgba(33,102,172,0.2)', line=dict(width=0), hoverinfo='skip', name=band))
    fig.add_trace(go.Scatter(x=xs, y=m, mode='lines+markers', line=dict(color='#2166AC', width=2.5), marker=dict(size=6),
                             name=line, text=np.array(hover)[ok],
                             hovertemplate='%{x:.0f} px/s<br>%{y:.2f} /s<br>%{text}<extra></extra>'))
    w = float(np.diff(rs[0]['edges'])[0])
    fig.update_xaxes(title=f'head speed (pixels/s, {w:g} px/s bins)', gridcolor='#EEE', rangemode='tozero')
    fig.update_yaxes(title='UMAP trajectory speed (embedding distance / s)', rangemode='tozero', gridcolor='#EEE')
    fig.update_layout(title=f'{title} · UMAP speed by head speed', height=560, plot_bgcolor='white',
                      legend=dict(x=0.99, xanchor='right', y=0.01, yanchor='bottom'), margin=dict(t=70))
    return fig


def graph_jump_map(session, summary, title):
    """Jumps per NaviGraph location, drawn at each location's median head position."""
    b = session.bins[(session.bins.graph_location != '') & session.bins.head_x.notna()]
    pos = b.groupby('graph_location')[['head_x', 'head_y']].median()
    s = summary.set_index('graph_location').join(pos, how='inner')
    s = s[s.index != '']
    fig = make_subplots(rows=1, cols=2, subplot_titles=['jumps', 'jumps per second'])
    for i, col in enumerate(['jumps', 'jumps_per_second'], start=1):
        maze_background(session, fig, row=1, col=i)
        fig.add_trace(go.Scatter(x=s.head_x, y=s.head_y, mode='markers',
                                 marker=dict(size=9, color=s[col], colorscale='Inferno', showscale=(i == 2),
                                             line=dict(width=0.5, color='white')),
                                 text=[f'{n}: {v:.3g}' for n, v in zip(s.index, s[col])], hoverinfo='text',
                                 showlegend=False), row=1, col=i)
    fig.update_layout(title=f'{title} · jumps per graph node/edge', width=1600, height=750)
    return fig


def step_histograms(cells, title):
    """One line per sweep cell: the distribution of UMAP step distances, log-spaced bins."""
    all_d = np.concatenate([d for _, d in cells])
    edges = np.logspace(np.log10(max(np.percentile(all_d, 0.1), 1e-4)), np.log10(all_d.max()), 80)
    centres = np.sqrt(edges[:-1] * edges[1:])
    fig = go.Figure()
    for name, d in cells:
        counts, _ = np.histogram(d, edges)
        fig.add_trace(go.Scatter(x=centres, y=counts / len(d), mode='lines', name=name))
    fig.update_layout(title=f'{title} · UMAP distance from each bin to the next', xaxis_type='log', yaxis_type='log',
                      xaxis_title='step distance', yaxis_title='fraction of steps')
    return fig


# ── pairs ──
PAIR_LABEL_MIN = 0.025         # a group narrower than this share of the trials gets no axis label (its colour is in the legend)


def pair_heatmap(session, trials, D, label, title):
    """Pairwise trial distances, trials sorted by label. Each group of trials gets a colour
    strip along the top and left edges, its name on both axes (when wide enough to fit) and
    a legend entry; white lines separate the groups."""
    values = session.trials.set_index('trial')[label].reindex(trials).to_numpy()
    order = np.lexsort((trials, values))
    names, colours = category_style(label, values)
    ticks = [f'{t} · {names.get(v, v)}' for t, v in zip(trials[order], values[order])]
    n = len(order)
    fig = go.Figure(go.Heatmap(z=D[np.ix_(order, order)], x=ticks, y=ticks, colorscale='Viridis',
                               colorbar=dict(title='distance'), showlegend=False))
    sorted_v = values[order]
    edges = np.r_[0, np.flatnonzero(np.diff(sorted_v) != 0) + 1, n]          # group k spans rows edges[k]..edges[k+1]-1
    for bd in edges[1:-1] - 0.5:
        fig.add_shape(type='line', x0=bd, x1=bd, y0=-0.5, y1=n - 0.5, line=dict(color='white', width=1), xref='x', yref='y')
        fig.add_shape(type='line', y0=bd, y1=bd, x0=-0.5, x1=n - 0.5, line=dict(color='white', width=1), xref='x', yref='y')
    tickvals, ticktext = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        v = sorted_v[a]
        name, colour = names.get(v, str(v)), colours.get(v, '#999')
        # colour strips just outside the top and left edges of the matrix
        fig.add_shape(type='rect', x0=a - 0.5, x1=b - 0.5, y0=1.005, y1=1.03, xref='x', yref='paper',
                      fillcolor=colour, line_width=0)
        fig.add_shape(type='rect', y0=a - 0.5, y1=b - 0.5, x0=-0.03, x1=-0.005, yref='y', xref='paper',
                      fillcolor=colour, line_width=0)
        if (b - a) / n >= PAIR_LABEL_MIN:
            tickvals.append(ticks[(a + b - 1) // 2])
            ticktext.append(f'{name} ({b - a})')
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=f'{name} ({b - a})',
                                 marker=dict(symbol='square', size=12, color=colour)))
    axis = dict(tickmode='array', tickvals=tickvals, ticktext=ticktext, ticks='', showgrid=False, zeroline=False)
    fig.update_traces(colorbar=dict(title='distance', x=1.01, xanchor='left', len=0.6, y=0, yanchor='bottom'),
                      selector=dict(type='heatmap'))
    fig.update_layout(title=dict(text=f'{title} · sorted by {label}', y=0.985, yref='container'),
                      width=1250, height=1050, plot_bgcolor='white',
                      xaxis=dict(**axis, side='top', tickangle=-35, ticklabelstandoff=22),
                      yaxis=dict(**axis, autorange='reversed', ticklabelstandoff=26),
                      legend=dict(title=label, x=1.01, y=1, xanchor='left', yanchor='top'),
                      margin=dict(t=230, l=230, r=260))
    return fig


def pair_scatter(D_a, D_b, name_a, name_b, title):
    iu = np.triu_indices(len(D_a), 1)
    a, b = D_a[iu], D_b[iu]
    keep = np.random.default_rng(0).choice(len(a), min(len(a), 30000), replace=False)
    from scipy.stats import spearmanr
    rho = spearmanr(a, b).statistic
    fig = go.Figure(go.Scattergl(x=b[keep], y=a[keep], mode='markers', marker=dict(size=3, opacity=0.3, color='#333')))
    fig.update_layout(title=f'{title} · Spearman rho = {rho:.3f} over {len(a)} pairs',
                      xaxis_title=f'{name_b} distance', yaxis_title=f'{name_a} distance', width=800, height=750)
    return fig, rho


def pair_categories_box(pairs_df, categories, title, ylabel='trajectory distance'):
    """One box per category of trial pair (analyses.pairs.port_categories), the
    pair count under each, no outlier points (there are tens of thousands)."""
    fig = go.Figure()
    for c in categories:
        d = pairs_df.distance[pairs_df.category == c].to_numpy()
        fig.add_trace(go.Box(y=d, name=f'{c}<br>{len(d):,} pairs', boxpoints=False, marker_color='#555',
                             line_width=1.5, fillcolor='rgba(85,85,85,0.15)', showlegend=False))
    fig.update_layout(title=title, yaxis_title=ylabel, width=800, height=600, plot_bgcolor='white',
                      yaxis=dict(rangemode='tozero', gridcolor='#EEE'))
    return fig


# ── warp ──
def warp_figure(emb, means, label, pre_bins, title):
    fig = go.Figure(traces(emb, 'session_time', legend=False))
    for tr in fig.data:
        tr.marker.color = '#DDDDDD'
        tr.marker.opacity = 0.15
        tr.marker.showscale = False
    names, colours = category_style(label, np.array(list(means)))
    for code, (m, n) in means.items():
        fig.add_trace(go.Scatter3d(x=m[:, 0], y=m[:, 1], z=m[:, 2], mode='lines', name=f'{names.get(code, code)} ({n})',
                                   line=dict(width=6, color=colours.get(code, '#000'))))
        fig.add_trace(go.Scatter3d(x=[m[pre_bins, 0]], y=[m[pre_bins, 1]], z=[m[pre_bins, 2]], mode='markers',
                                   marker=dict(size=5, color=colours.get(code, '#000'), symbol='diamond'),
                                   showlegend=False, hoverinfo='skip'))
    fig.update_layout(title=f'{title} · mean warped trajectory by {label} (diamond = reward)',
                      scene=_scene(emb.name), margin=dict(l=0, r=0, t=50, b=0))
    return fig


# ── jump raster ──
# Inferno without its palest end (which vanishes on white), reversed: the bigger the jump, the darker
DOT_SCALE = [[0.0, '#F0C020'], [0.2, '#FE9F6D'], [0.4, '#DE4968'], [0.6, '#8C2981'], [0.8, '#3B0F70'], [1.0, '#000004']]
HIST_BINS = 20                 # histogram bins across the warped trial (few: the jumps are sparse)
BLOCK_WASH = 0.75              # how far each block's patch colour is washed towards white behind the dots
VIDEO_LEAD_S = 3.0             # the "play from ... before" button replays this many seconds of lead-in


def _frame_px(j):
    """Flat list, 8 per jump: e0x e0y e1x e1y m0x m0y m1x m1y rounded to whole pixels, -1
    where a point isn't drawn (or [] when the jumps carry no frame positions)."""
    cols = ['e0x', 'e0y', 'e1x', 'e1y', 'm0x', 'm0y', 'm1x', 'm1y']
    if not all(c in j for c in cols):
        return []
    a = j[cols].to_numpy(float)
    return np.where(np.isfinite(a), np.round(a), -1).astype(int).ravel().tolist()


def jump_raster_page(panel, title):
    """One HTML page for one bin size: a raster of jumps (x: two-part warped time in trial,
    y: trial), a dotted line where every trial's reward lands (r_bar), a histogram of the
    jumps over warped time underneath (right axis), and two sliders that work in the browser:

        sigma      discrete: which smoothing's embedding the jumps come from
        threshold  logarithmic: the smallest step distance that counts as a jump

    Switching sigma keeps the number of jumps shown (the threshold moves to the distance
    that gives the same count), since distances are on a different scale at each sigma.
    The histogram has HIST_BINS bins, split between before and after the reward in
    proportion, so none straddles r_bar.

    panel: dict with name, r_bar, n_trials, trial_range (first, last), start (index of the
    sigma shown first), blocks (optional: block_bands' dicts; each block's rows get a
    background band in its rewarded patch's colour, and a horizontal line just above its
    first exploration trial when it has one), video (optional: src (path relative to the page),
    name, start / length (s), fps, bin_s, size (frame px), sigma; or missing: the command that
    makes it) and sigmas: a list of dicts with label, jumps (trial, x, distance, time, and with
    a video e0x e0y e1x e1y / m0x m0y m1x m1y: where the jump's two bins land in a frame, in the
    embedding and maze panels; already >= lo), lo / hi (threshold slider range), default
    (starting threshold), note.

    The page fills the window: the raster on the left, the video, sliders and notes on the
    right, with a draggable divider. Clicking a jump rings it, seeks the video to the first
    frame that shows both of its bins and pauses there, and marks the two bins (before: open
    circle, after: filled, joined by a line) over the video. "play from VIDEO_LEAD_S before"
    replays the lead-in; playing clears the marks. Two icon buttons (and the arrow keys) skip
    the video 5 s back / forward. trial_types (optional: names {code: name}, of {trial: code})
    adds a dropdown of checkboxes above the raster that keeps only the jumps in trials of the
    ticked types.
    """
    import json
    from plotly.offline import get_plotlyjs_version

    r_bar, div = panel['r_bar'], 'raster'
    n_pre = min(max(1, round(HIST_BINS * r_bar)), HIST_BINS - 1)
    edges = np.r_[np.linspace(0, r_bar, n_pre + 1), np.linspace(r_bar, 1, HIST_BINS - n_pre + 1)[1:]]
    sig = []
    for v in panel['sigmas']:
        j = v['jumps']
        sig.append(dict(label=v['label'], note=v['note'], lo=v['lo'], hi=v['hi'], default=v['default'],
                        cmax=float(np.percentile(j.distance, 99.5)) if len(j) else v['hi'],
                        x=j.x.round(4).tolist(), y=j.trial.tolist(), d=j.distance.round(3).tolist(),
                        t=j.time.round(3).tolist(), g=_frame_px(j)))
    start = sig[panel['start']]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=(edges[:-1] + edges[1:]) / 2, y=np.zeros(len(edges) - 1), width=np.diff(edges), yaxis='y2',
        name='jumps per bin', marker=dict(color='rgba(120,120,120,0.28)', line=dict(width=0)),
        customdata=np.c_[edges[:-1], edges[1:]],
        hovertemplate='%{customdata[0]:.3f}-%{customdata[1]:.3f}: %{y} jumps<extra></extra>'))
    fig.add_trace(go.Scattergl(
        x=[], y=[], mode='markers', name='jump',
        marker=dict(size=6, color=[], colorscale=DOT_SCALE, cmin=start['lo'], cmax=start['cmax'],
                    colorbar=dict(title='distance', thickness=12, x=1.07)),
        hovertemplate='trial %{y}<br>warped time %{x:.3f}<br>distance %{marker.color:.3f}'
                      '<br>session time %{customdata:.2f} s<extra></extra>'))
    fig.add_trace(go.Scatter(                              # the clicked / playing jumps, drawn again much bigger
        x=[], y=[], mode='markers', name='highlighted', showlegend=False, hoverinfo='skip',
        marker=dict(size=18, color=[], colorscale=DOT_SCALE, cmin=start['lo'], cmax=start['cmax'],
                    showscale=False, line=dict(width=0))))
    fig.add_vline(x=r_bar, line_dash='dot', line_width=2, line_color='#1F9E89',
                  annotation_text=f'reward ({r_bar:.3f})', annotation_position='top')
    from ..labels import PATCH_COLOURS, _tint
    for b in panel.get('blocks', []):                     # each block's rows washed in its rewarded patch's colour
        fig.add_hrect(y0=b['y0'], y1=b['y1'], layer='below', line_width=0,
                      fillcolor=_tint(PATCH_COLOURS[b['patch'] - 1], BLOCK_WASH))
        if b.get('explore') is not None:                  # just above the first exploration after the first rewarded correct trial
            fig.add_hline(y=b['explore'] - 0.5, line_width=1.5, line_color='#52514e',
                          annotation_text=f"first exploration (trial {b['explore']})",
                          annotation_position='top right', annotation_font_size=11)
    fig.update_xaxes(title=f'warped time in trial (0 = start, {r_bar:.3f} = reward, 1 = end)',
                     range=[-0.01, 1.01], showgrid=True, gridcolor='#EEE')
    first, last = panel['trial_range']                     # fixed, so filtering never rescales it
    fig.update_yaxes(title='trial', range=[last + 2, first - 2], autorange=False, showgrid=False)
    fig.update_layout(title=panel['name'], margin=dict(t=50, r=20, b=50), bargap=0,
                      legend=dict(orientation='h', y=1.02, x=0.6), plot_bgcolor='white',
                      yaxis2=dict(title='jumps per bin (grey bars)', overlaying='y', side='right',
                                  rangemode='tozero', showgrid=False))
    video = panel.get('video') or {}
    tt = panel.get('trial_types') or {}
    data = dict(sigmas=sig, start=panel['start'], n=panel['n_trials'], edges=edges.round(6).tolist(),
                video=video, lead=VIDEO_LEAD_S, ttype=tt.get('of', {}))
    ticks = ''.join(f'<option value="{k}"></option>' for k in range(len(sig)))
    types = ''.join(f'<label><input type="checkbox" value="{k}" checked> {name}</label>'
                    for k, name in (tt.get('names') or {}).items())
    filt = (f'<div class="ctl"><label>trial types</label><details class="dd" id="{div}_tt"><summary id="{div}_ts">all</summary>'
            f'<div class="menu"><div class="mbar"><button data-all="1">all</button><button data-all="0">none</button></div>'
            f'{types}</div></details></div>') if types else ''
    # YouTube-style circular-arrow skip icons with the 5 inside
    def skip_icon(back):
        arc = 'M12 5V1L7 6l5 5V7a6 6 0 1 1-6 6H4a8 8 0 1 0 8-8z'
        flip = '' if back else ' transform="matrix(-1 0 0 1 24 0)"'
        return (f'<svg viewBox="0 0 24 24" width="22" height="22"><path d="{arc}"{flip}/>'
                f'<text x="12" y="16.2" text-anchor="middle" font-size="7.5" font-weight="bold">5</text></svg>')
    if video.get('src'):
        media = (f'<div class="player"><video id="{div}_v" controls preload="metadata" src="{video["src"]}"></video>'
                 f'<svg id="{div}_o" viewBox="0 0 {video["size"][0]} {video["size"][1]}" preserveAspectRatio="none"></svg></div>'
                 f'<div class="vbar"><button class="skip" id="{div}_back" title="back 5 s (left arrow)">{skip_icon(True)}</button>'
                 f'<button class="skip" id="{div}_fwd" title="forward 5 s (right arrow)">{skip_icon(False)}</button>'
                 f'<button id="{div}_lead" disabled>play from {VIDEO_LEAD_S:g} s before</button>'
                 f'<span class="vinfo" id="{div}_vi">Click a jump to stop the video on it, or play: every jump is marked as '
                 f'the video reaches it (UMAP: triangle before, circle after; maze: circle after).</span></div>')
        about = ''
    elif video.get('missing'):
        media = ''
        about = (f'<p class="note">No session video for this page yet, so clicks play nothing. Make it with:</p>'
                 f'<pre>{video["missing"]}</pre><p class="note">then run jump-raster again.</p>')
    else:
        media = about = ''

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script>
<style>
  html, body {{ height: 100%; margin: 0; }}
  body {{ font-family: Arial, sans-serif; color: #222; background: #fff; display: flex; flex-direction: column; }}
  h2 {{ font-size: 18px; margin: 10px 16px 4px; }}
  .wrap {{ flex: 1; display: flex; min-height: 0; padding: 0 8px 8px 8px; }}
  .main {{ flex: 0 0 55%; min-width: 200px; display: flex; flex-direction: column; }}
  .plotbox {{ flex: 1; min-height: 0; }}
  .plotbox > div, .plotbox .plotly-graph-div {{ height: 100% !important; }}
  .divider {{ flex: 0 0 8px; cursor: col-resize; background: linear-gradient(90deg, #fff 3px, #ccc 3px, #ccc 5px, #fff 5px); }}
  .side {{ flex: 1; min-width: 200px; overflow: hidden; padding-left: 8px; }}
  .side {{ display: flex; flex-direction: column; }}
  .player {{ position: relative; align-self: center; flex: none; }}
  .player video {{ display: block; width: 100%; height: 100%; background: #000; }}
  .player svg {{ position: absolute; left: 0; top: 0; width: 100%; height: 100%; pointer-events: none; }}
  .vbar {{ display: flex; gap: 10px; align-items: center; margin: 6px 0; font-size: 14px; }}
  .vbar button {{ white-space: nowrap; }}
  .ctl {{ display: flex; gap: 10px; align-items: flex-end; font-size: 14px; margin: 4px 60px 0 16px; }}
  .ctl label {{ width: 70px; flex: none; padding-bottom: 2px; }}
  .ctl span {{ flex: 0 1 auto; }}
  .slider {{ flex: 1; min-width: 120px; position: relative; padding-top: 18px; }}
  .slider input {{ width: 100%; margin: 0; }}
  .bubble {{ position: absolute; top: 0; white-space: nowrap; font-size: 12px; color: #333; transform: translateX(-50%); }}
  .note {{ color: #666; font-size: 13px; margin: 6px 0 0; }}
  pre {{ white-space: pre-wrap; font-size: 12px; background: #f4f4f4; padding: 6px; }}
  .skip {{ border: none; background: none; padding: 2px; cursor: pointer; border-radius: 50%; line-height: 0; }}
  .skip:hover {{ background: #eee; }}
  .skip svg {{ fill: #222; }}
  .dd {{ position: relative; font-size: 14px; }}
  .dd summary {{ cursor: pointer; border: 1px solid #bbb; border-radius: 4px; padding: 2px 8px; min-width: 220px; list-style: none; }}
  .dd summary::after {{ content: " \\25BE"; float: right; color: #666; }}
  .dd .menu {{ position: absolute; z-index: 10; background: #fff; border: 1px solid #bbb; border-radius: 4px; padding: 6px 10px;
              box-shadow: 0 2px 8px rgba(0,0,0,0.15); white-space: nowrap; }}
  .dd .menu label {{ display: block; width: auto; padding: 2px 0; cursor: pointer; }}
  .dd .mbar {{ display: flex; gap: 6px; margin-bottom: 4px; }}
</style></head>
<body><h2>{title}</h2>
<div class="wrap"><div class="main" id="{div}_main">
<div class="ctl"{"" if len(sig) > 1 else ' style="display: none"'}><label>sigma</label><div class="slider"><input type="range" id="{div}_k" min="0" max="{len(sig) - 1}" step="1" list="{div}_ticks"></div>
  <datalist id="{div}_ticks">{ticks}</datalist><span id="{div}_kl"></span></div>
<div class="ctl"><label>threshold</label><div class="slider"><span class="bubble" id="{div}_l"></span><input type="range" id="{div}_s" min="0" max="400" step="1"></div></div>
{filt}
<div class="plotbox">
{fig.to_html(full_html=False, include_plotlyjs=False, div_id=div, default_height='100%', config=dict(responsive=True))}
</div></div><div class="divider" id="{div}_div" title="drag to resize"></div><div class="side">
{media}
{about}
</div></div>
<script>
(function () {{
  const D = {json.dumps(data)}, id = "{div}";
  const ks = document.getElementById(id + "_k"), kl = document.getElementById(id + "_kl");
  const s = document.getElementById(id + "_s"), l = document.getElementById(id + "_l");
  const desc = D.sigmas.map(S => Float64Array.from(S.d).sort().reverse());   // distances, largest first
  let k = D.start, shown = 0, cur = {{x: [], y: [], d: [], t: [], i: []}}, shownKey = null;
  const S = () => D.sigmas[k];
  const thr = v => S().lo * Math.pow(S().hi / S().lo, v / 400);
  const pos = t => Math.round(400 * Math.log(t / S().lo) / Math.log(S().hi / S().lo));
  {THRESHOLD_JS}

  // ── the trial-type filter: only jumps in trials of the ticked types are drawn ──
  const ttBox = document.getElementById(id + "_tt"), ttSum = document.getElementById(id + "_ts");
  const ttInputs = ttBox ? [...ttBox.querySelectorAll("input")] : [];
  let types = null;                                      // null: every type
  function readTypes() {{
    const on = ttInputs.filter(c => c.checked);
    types = on.length === ttInputs.length ? null : new Set(on.map(c => +c.value));
    if (ttSum) ttSum.textContent = !types ? "all" : !on.length ? "none" :
      on.length <= 2 ? on.map(c => c.parentElement.textContent.trim()).join(", ") : on.length + " of " + ttInputs.length + " types";
  }}
  const keep = trial => !types || types.has(D.ttype[trial]);
  if (ttBox) {{
    ttBox.addEventListener("change", () => {{ readTypes(); draw(thr(+s.value)); }});
    ttBox.querySelectorAll("button").forEach(b => b.addEventListener("click", e => {{
      e.preventDefault(); ttInputs.forEach(c => c.checked = b.dataset.all === "1"); readTypes(); draw(thr(+s.value));
    }}));
    document.addEventListener("click", e => {{ if (!ttBox.contains(e.target)) ttBox.open = false; }});
  }}

  function draw(t) {{
    const P = S(), x = [], y = [], d = [], tt = [], ii = [];
    for (let i = 0; i < P.d.length; i++) if (P.d[i] >= t && keep(P.y[i])) {{ x.push(P.x[i]); y.push(P.y[i]); d.push(P.d[i]); tt.push(P.t[i]); ii.push(i); }}
    cur = {{x, y, d, t: tt, i: ii}};
    shownKey = null; highlight([]);                        // the highlight belonged to the old set of dots
    const counts = new Array(D.edges.length - 1).fill(0);
    for (const v of x) {{
      let a = 0, b = D.edges.length - 1;                 // last edge <= v
      while (b - a > 1) {{ const m = (a + b) >> 1; if (D.edges[m] <= v) a = m; else b = m; }}
      counts[a]++;
    }}
    Plotly.restyle(id, {{y: [counts]}}, [0]);
    Plotly.restyle(id, {{x: [x], y: [y], customdata: [tt], "marker.color": [d], "marker.cmin": P.lo, "marker.cmax": P.cmax}}, [1]);
    shown = x.length;
    const nTrials = types ? Object.values(D.ttype).filter(c => types.has(c)).length : D.n;
    l.textContent = "distance >= " + t.toFixed(3) + "  ·  " + x.length + " jumps  ·  " +
                    (nTrials ? (x.length / nTrials).toFixed(2) : "-") + " per trial";
    place();
  }}
  function place() {{                                    // the readout rides above the thumb, kept inside the slider
    const W = s.clientWidth, f = (+s.value - +s.min) / (+s.max - +s.min), thumb = 16;
    const half = l.offsetWidth / 2, x = thumb / 2 + f * (W - thumb);
    l.style.left = Math.min(Math.max(x, half), W - half) + "px";
  }}
  addEventListener("resize", place);
  function setSigma(newK, keepCount) {{
    k = newK; ks.value = k;
    kl.textContent = S().label;
    let t = S().default;
    if (keepCount && shown > 0) t = desc[k][Math.min(shown, desc[k].length) - 1];
    t = Math.min(Math.max(t, S().lo), S().hi);
    s.value = pos(t);
    draw(t);
  }}

  // ── the video ──
  // A click stops the video on the first frame that shows the jump and marks it; playing (or
  // scrubbing) marks every jump on screen, i.e. whose second bin the current frame shows and is
  // still within the UMAP trail (D.video.hold s). Marked jumps are drawn bigger on the raster too.
  const v = document.getElementById(id + "_v"), o = document.getElementById(id + "_o"),
        vi = document.getElementById(id + "_vi"), lead = document.getElementById(id + "_lead");
  const NS = "http://www.w3.org/2000/svg", r = 10.5;
  const clock = s => Math.floor(s / 60) + ":" + (s % 60).toFixed(1).padStart(4, "0");
  let leadFrom = 0, pinned = false, ourSeek = false, raf = 0;
  function highlight(ns) {{
    Plotly.restyle(id, {{x: [ns.map(n => cur.x[n])], y: [ns.map(n => cur.y[n])], "marker.color": [ns.map(n => cur.d[n])],
                         "marker.cmin": S().lo, "marker.cmax": S().cmax}}, [2]);
  }}
  function el(tag, attrs) {{ const e = document.createElementNS(NS, tag); for (const a in attrs) e.setAttribute(a, attrs[a]); o.appendChild(e); }}
  function inRect(x, y, R) {{ return x >= R[0] && x <= R[2] && y >= R[1] && y <= R[3]; }}
  function clampTo(x, y, R) {{ const m = r + 3; return [Math.min(Math.max(x, R[0] + m), R[2] - m), Math.min(Math.max(y, R[1] + m), R[3] - m)]; }}
  function ring(x, y, outline) {{                          // black open circle; outline: a white edge (maze only)
    if (outline) el("circle", {{cx: x, cy: y, r: r, fill: "none", stroke: "#fff", "stroke-width": 6}});
    el("circle", {{cx: x, cy: y, r: r, fill: "none", stroke: "#000", "stroke-width": 3}});
  }}
  function triangle(x, y, tx, ty) {{                       // open black equilateral triangle, a corner pointing at (tx, ty)
    const ang = Math.atan2(ty - y, tx - x), q = 1.6 * r;
    const pts = [0, 2 * Math.PI / 3, -2 * Math.PI / 3].map(a => [x + q * Math.cos(ang + a), y + q * Math.sin(ang + a)].join(",")).join(" ");
    el("polygon", {{points: pts, fill: "none", stroke: "#000", "stroke-width": 3, "stroke-linejoin": "round"}});
  }}
  function markJump(n) {{                                  // returns true if a point lies outside its panel
    const g = S().g.slice(8 * cur.i[n], 8 * cur.i[n] + 8), R = D.video.rects;
    if (!g.length) return false;
    let off = false;
    const [e0x, e0y, e1x, e1y, , , m1x, m1y] = g;
    if (R.embedding && e0x >= 0 && e1x >= 0) {{
      const [ax, ay] = clampTo(e0x, e0y, R.embedding), [bx, by] = clampTo(e1x, e1y, R.embedding);
      triangle(ax, ay, bx, by);
      ring(bx, by, false);
      off = off || !inRect(e0x, e0y, R.embedding) || !inRect(e1x, e1y, R.embedding);
    }}
    if (R.maze && m1x >= 0) {{
      const [bx, by] = clampTo(m1x, m1y, R.maze);
      ring(bx, by, true);
      off = off || !inRect(m1x, m1y, R.maze);
    }}
    return off;
  }}
  function describe(ns, off) {{
    if (!ns.length) return "";
    const one = n => "trial " + cur.y[n] + " at " + clock(cur.t[n]) + " (distance " + cur.d[n].toFixed(2) + ")";
    return (ns.length === 1 ? "jump: " + one(ns[0]) : ns.length + " jumps: " + ns.map(one).join(", ")) +
           (off ? "  ·  a marked point lies outside its panel and isn't drawn in the video; its mark sits at the panel edge" : "");
  }}
  function show(ns) {{                                      // mark these jumps on the video and the raster
    const key = ns.join(",");
    if (key === shownKey) return;
    shownKey = key;
    if (o) o.replaceChildren();
    let off = false;
    for (const n of ns) off = markJump(n) || off;
    highlight(ns);
    vi.textContent = describe(ns, off) || " ";
  }}
  function onScreen() {{                                    // the jumps whose second bin this frame shows, within the trail
    const V = D.video, ft = V.start + Math.floor(v.currentTime * V.fps + 1e-6) / V.fps;
    const hi = ft - V.bin_s, lo = hi - V.hold;            // jump time t: t + bin_s in (ft - hold, ft]
    let a = 0, b = cur.t.length;                          // first t > lo
    while (a < b) {{ const m = (a + b) >> 1; if (cur.t[m] > lo) b = m; else a = m + 1; }}
    const ns = [];
    for (let n = a; n < cur.t.length && cur.t[n] <= hi + 1e-9; n++) ns.push(n);
    return ns;
  }}
  function live() {{ if (!pinned) show(onScreen()); }}
  function loop() {{ live(); raf = v.paused ? 0 : requestAnimationFrame(loop); }}
  // ── fit the video (tall: three rows) into the side column ──
  const side = document.querySelector(".side"), player = document.querySelector(".player"), vbar = document.querySelector(".vbar");
  function fit() {{
    if (!player) return;
    const [vw, vh] = v && v.videoWidth ? [v.videoWidth, v.videoHeight] : D.video.size;
    const W = side.clientWidth - 8, H = side.clientHeight - (vbar ? vbar.offsetHeight + 12 : 0);
    const k = Math.max(0.05, Math.min(W / vw, H / vh));
    player.style.width = vw * k + "px"; player.style.height = vh * k + "px";
  }}
  addEventListener("resize", fit);
  if (v) {{
    v.addEventListener("loadedmetadata", fit);
    v.addEventListener("play", () => {{ pinned = false; if (!raf) loop(); }});
    v.addEventListener("pause", live);
    v.addEventListener("seeked", () => {{ if (!ourSeek) {{ pinned = false; live(); }} }});
    lead.addEventListener("click", () => {{ pinned = false; v.currentTime = leadFrom; v.play(); }});
    const skip = dt => {{ pinned = false; v.currentTime = Math.min(Math.max(0, v.currentTime + dt), v.duration || 1e9); }};
    document.getElementById(id + "_back").addEventListener("click", () => skip(-5));
    document.getElementById(id + "_fwd").addEventListener("click", () => skip(5));
    addEventListener("keydown", e => {{                    // arrow keys skip too, unless a control has the focus
      if (/^(INPUT|SELECT|TEXTAREA|VIDEO)$/.test(document.activeElement.tagName)) return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {{ e.preventDefault(); skip(e.key === "ArrowLeft" ? -5 : 5); }}
    }});
  }}
  fit();
  document.getElementById(id).on("plotly_click", ev => {{
    const p = ev.points.find(q => q.curveNumber === 1);
    if (!p) return;
    const n = p.pointIndex, t = cur.t[n];
    if (!v) {{ highlight([n]); return; }}
    // the first frame that shows the jump's second bin (t + one bin), then the middle of that frame
    const V = D.video, f = Math.ceil((t + V.bin_s - V.start) * V.fps - 1e-6);
    const at = Math.max(0, (f + 0.5) / V.fps);
    pinned = true;
    v.pause();
    const end = isFinite(v.duration) ? v.duration : V.length;
    if (t < V.start || at > end) {{                       // a short video doesn't hold every jump
      shownKey = null; if (o) o.replaceChildren(); highlight([n]);
      lead.disabled = true;
      vi.textContent = "trial " + cur.y[n] + "  ·  jump at " + clock(t) + " is outside this video, " +
                       "which covers session " + clock(V.start) + "-" + clock(V.start + end) + " only";
      return;
    }}
    leadFrom = Math.max(0, t - V.start - D.lead);
    lead.disabled = false;
    ourSeek = true;
    v.addEventListener("seeked", () => {{ ourSeek = false; shownKey = null; show([n]); }}, {{once: true}});
    v.currentTime = at;
  }});

  // ── the divider between raster and video ──
  const main = document.getElementById(id + "_main"), dv = document.getElementById(id + "_div");
  dv.addEventListener("mousedown", e0 => {{
    e0.preventDefault();
    const W = main.parentElement.getBoundingClientRect();
    const move = e => {{ main.style.flexBasis = Math.min(85, Math.max(20, 100 * (e.clientX - W.left) / W.width)) + "%"; }};
    const up = () => {{ removeEventListener("mousemove", move); removeEventListener("mouseup", up); Plotly.Plots.resize(id); place(); fit(); }};
    addEventListener("mousemove", move); addEventListener("mouseup", up);
  }});

  ks.addEventListener("input", () => {{ setSigma(+ks.value, true); reportThreshold(thr(+s.value)); }});
  s.addEventListener("input", () => {{ const t = thr(+s.value); draw(t); reportThreshold(t); }});
  setSigma(D.start, false);
  const t0 = initialThreshold();                         // a threshold carried over by the viewer from another session
  if (t0 !== null) {{ const t = Math.min(Math.max(t0, S().lo), S().hi); s.value = pos(t); draw(t); }}
  Plotly.Plots.resize(id);                                // fit the column it ended up in
}})();
</script>
</body></html>"""
