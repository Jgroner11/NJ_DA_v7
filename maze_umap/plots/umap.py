"""3D embedding figures: one embedding, coloured by one view."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..config import params
from ..views import resolve as resolve_view
from .common import colour_values, underlay_colour


def _camera(name):
    p = params()['plot']
    eye = p['cameras'].get(name, p['camera'])
    return dict(eye=eye)


def _display_rows(n):
    """Rows to draw: all of them, or a fixed random subset beyond max_points."""
    cap = params()['plot']['max_points']
    if n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng(0).choice(n, cap, replace=False))


def traces(emb, view_name, only=None, legend=True):
    """Plotly traces for one embedding under one view."""
    view = resolve_view(view_name, only)
    s = emb.session
    rows = np.flatnonzero(emb.mask)
    pts = emb.points
    keep = _display_rows(len(rows))
    rows, pts = rows[keep], pts[keep]
    values, kind, names, colours = colour_values(s, view.color)
    values = values[rows]
    shown = s.bins.eval(view.only).to_numpy(bool)[rows] if view.only else np.ones(len(rows), bool)
    size = params()['plot']['marker_size']
    out = []

    if kind == 'category':
        labelled = shown & np.isin(values, list(names))
    else:
        labelled = shown & np.isfinite(values)
    if (~labelled).any():
        u = pts[~labelled]
        out.append(go.Scatter3d(x=u[:, 0], y=u[:, 1], z=u[:, 2], mode='markers', name='unlabelled',
                                marker=dict(size=size, color=underlay_colour(), opacity=0.25),
                                hoverinfo='skip', showlegend=legend))
    if kind == 'category':
        for code, nm in names.items():
            sel = labelled & (values == code)
            if sel.any():
                q = pts[sel]
                out.append(go.Scatter3d(x=q[:, 0], y=q[:, 1], z=q[:, 2], mode='markers', name=f'{nm} ({sel.sum()})',
                                        marker=dict(size=size, color=colours[code]), showlegend=legend,
                                        legendgroup=str(code)))
    else:
        from ..registry import get
        lab = get(view.color)
        q, v = pts[labelled], values[labelled]
        lo, hi = lab.range or (np.nanpercentile(v, 1), np.nanpercentile(v, 99)) if len(v) else (0, 1)
        out.append(go.Scatter3d(x=q[:, 0], y=q[:, 1], z=q[:, 2], mode='markers', name=view.color,
                                marker=dict(size=size, color=v, colorscale=lab.scale, cmin=lo, cmax=hi,
                                            colorbar=dict(title=view.color.replace('_', ' '), len=0.6) if legend else None,
                                            showscale=legend),
                                showlegend=False))
    return out


def _scene(name):
    axis = dict(showticklabels=False, title='', showbackground=False)
    return dict(xaxis=axis, yaxis=axis, zaxis=axis, camera=_camera(name), aspectmode='data')


def figure(emb, view_name, only=None):
    fig = go.Figure(traces(emb, view_name, only))
    s = emb.session
    fig.update_layout(title=f'session {s.info.session} ({s.info.date}) · {emb.name} · {view_name} · '
                            f'{emb.mask.sum()} bins, {s.bin_ms} ms',
                      scene=_scene(emb.name), legend=dict(itemsizing='constant'), margin=dict(l=0, r=0, t=50, b=0))
    return fig


def sweep_page(cells, view_name, title, n_cols):
    """One page of embeddings in a grid, n_cols per row, all under one view.

    cells: (cell title, Embedding or None) in reading order; None leaves the
    cell empty (e.g. a selection too small to fit at that setting).
    """
    n_rows = -(-len(cells) // n_cols)
    fig = make_subplots(rows=n_rows, cols=n_cols, specs=[[{'type': 'scene'}] * n_cols] * n_rows,
                        subplot_titles=[c[0] for c in cells], horizontal_spacing=0.01, vertical_spacing=0.06)
    first = True
    for i, (_, e) in enumerate(cells):
        r, c = divmod(i, n_cols)
        scene = f'scene{i + 1 if i else ""}'
        if e is None:
            continue
        for tr in traces(e, view_name, legend=first):
            fig.add_trace(tr, row=r + 1, col=c + 1)
        fig.layout[scene].update(_scene(e.name))
        first = False
    fig.update_layout(title=title, height=430 * n_rows, legend=dict(itemsizing='constant'),
                      margin=dict(l=0, r=0, t=70, b=0))
    return fig


def grid(embs, view_name, title):
    """Several embeddings side by side under one view (e.g. the four patches)."""
    fig = make_subplots(rows=1, cols=len(embs), specs=[[{'type': 'scene'}] * len(embs)],
                        subplot_titles=[e.name for e in embs])
    for i, e in enumerate(embs, start=1):
        for tr in traces(e, view_name, legend=(i == 1)):
            fig.add_trace(tr, row=1, col=i)
        fig.layout[f'scene{i if i > 1 else ""}'].update(_scene(e.name))
    fig.update_layout(title=title, legend=dict(itemsizing='constant'), margin=dict(l=0, r=0, t=60, b=0))
    return fig
