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


def jump_bars(summary, label, threshold, title):
    lab = get(label)
    names, colours = category_style(label, summary[label].to_numpy()) if lab.kind in ('category', 'bool', 'text') else ({}, {})
    x = [names.get(v, str(v)) for v in summary[label]]
    c = [colours.get(v, '#777') for v in summary[label]]
    fig = make_subplots(rows=1, cols=3, subplot_titles=['jumps', 'jumps per trial', 'jumps per second'])
    for i, col in enumerate(['jumps', 'jumps_per_trial', 'jumps_per_second'], start=1):
        fig.add_trace(go.Bar(x=x, y=summary[col], marker_color=c, showlegend=False), row=1, col=i)
    fig.update_layout(title=f'{title} · jumps (distance >= {threshold}) by {label}', height=600)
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
def pair_heatmap(session, trials, D, label, title):
    values = session.trials.set_index('trial')[label].reindex(trials).to_numpy()
    order = np.lexsort((trials, values))
    names, _ = category_style(label, values)
    ticks = [f'{t} · {names.get(v, v)}' for t, v in zip(trials[order], values[order])]
    fig = go.Figure(go.Heatmap(z=D[np.ix_(order, order)], x=ticks, y=ticks, colorscale='Viridis',
                               colorbar=dict(title='distance')))
    bounds = np.flatnonzero(np.diff(values[order]) != 0) + 0.5
    for bd in bounds:
        fig.add_shape(type='line', x0=bd, x1=bd, y0=-0.5, y1=len(order) - 0.5, line=dict(color='white', width=1), xref='x', yref='y')
        fig.add_shape(type='line', y0=bd, y1=bd, x0=-0.5, x1=len(order) - 0.5, line=dict(color='white', width=1), xref='x', yref='y')
    fig.update_layout(title=f'{title} · sorted by {label}', width=950, height=900,
                      xaxis=dict(showticklabels=False), yaxis=dict(showticklabels=False, autorange='reversed'))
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
