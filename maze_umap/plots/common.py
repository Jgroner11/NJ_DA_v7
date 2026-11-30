"""Shared plotting helpers: output paths, saving, and colouring bins by a label."""

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative

from ..config import FIGURES, params
from ..registry import get


def figure_path(session, *parts, suffix='.html'):
    """figures/<session>/<parts...>.html -- named by what made the figure."""
    path = FIGURES.joinpath(session.name, *parts[:-1], f'{parts[-1]}{suffix}')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def fit_suffix(bin_ms, sigma=None, subsample=None):
    """Filename tag for the fit settings: '100ms', plus '_s4' for a non-default
    sigma and '_sub10' for a subsampled fit, so different fits never overwrite."""
    tag = f'{bin_ms}ms'
    if sigma is not None and sigma != params()['sigma_bins']:
        tag += f'_s{sigma:g}'
    if subsample:
        tag += f'_sub{subsample}'
    return tag


def save(fig, path, log=print):
    """The figure as an interactive HTML file (no static image: kaleido is slow)."""
    fig.write_html(path, include_plotlyjs='cdn')
    log(f'  wrote {path.relative_to(FIGURES.parent)}')


def category_style(label, codes):
    """(names, colours) for every code present, from the label's registry entry."""
    lab = get(label)
    present = sorted(c for c in np.unique(codes) if c not in (0, '', False) and not (isinstance(c, float) and np.isnan(c)))
    palette = qualitative.Dark24 + qualitative.Light24
    names, colours = {}, {}
    for i, c in enumerate(present):
        key = int(c) if isinstance(c, (np.integer, np.floating, int, float)) and not isinstance(c, (bool, np.bool_)) else c
        names[c] = lab.names.get(key, f'{label} {c}')
        colours[c] = lab.colours.get(key, palette[i % len(palette)])
    return names, colours


def colour_values(session, label):
    """Per-bin values of a label, and how to draw it ('category' or 'continuous')."""
    lab = get(label)
    values = session.bins[label].to_numpy()
    if lab.kind == 'bool':
        return values.astype(int), 'category', {1: label.replace('_', ' ')}, {1: '#D62728'}
    if lab.kind in ('category', 'text'):
        names, colours = category_style(label, values)
        return values, 'category', names, colours
    return values.astype(float), 'continuous', None, None


def underlay_colour():
    return params()['plot']['underlay']
