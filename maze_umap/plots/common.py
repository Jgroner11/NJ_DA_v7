"""Shared plotting helpers: output paths, saving, and colouring bins by a label."""

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative

from ..config import FIGURES, params
from ..registry import get

_png_failed = False


def figure_path(session, *parts, suffix='.html'):
    """figures/<session>/<parts...>.html -- named by what made the figure."""
    path = FIGURES.joinpath(session.name, *parts[:-1], f'{parts[-1]}{suffix}')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save(fig, path, png=True, width=1000, height=800, log=print):
    """HTML (interactive) and, if possible, a PNG of the starting view beside it."""
    global _png_failed
    fig.write_html(path, include_plotlyjs='cdn')
    if png and not _png_failed:
        try:
            fig.write_image(path.with_suffix('.png'), width=width, height=height)
        except Exception as e:      # kaleido missing or broken: keep going with HTML only
            _png_failed = True
            log(f'  (PNG export unavailable: {e}; writing HTML only)')
    log(f'  wrote {path.relative_to(FIGURES.parent)}')


def exists(path):
    return path.exists() and (_png_failed or path.with_suffix('.png').exists())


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
