"""Render a video from a layout: rows of panels, one frame per bin.

    python -m maze_umap video grid --session 26 --start 4731 --duration 60
    python -m maze_umap video trial_clip --session 26 --trials 40-55 --embedding patch_3_all --view valuable_patch
    python -m maze_umap video grid --session 26 --frame 4750          # one PNG, to check a layout
    python -m maze_umap video grid --session 26 --trials 40-45 --preview   # half size, every other frame

A layout (maze_umap/video/layouts/<name>.yaml) lists rows of panels; each panel is
'maze', 'info', {behaviour: span} or {embedding: name, view: view}. "$embedding"
and "$view" in a layout are replaced by --embedding / --view. The output lands
in figures/<session>/videos/<layout>_<window>.mp4.
"""

from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from ..config import params
from ..plots.common import figure_path, fit_suffix
from .panels import PANELS

LAYOUTS = Path(__file__).parent / 'layouts'


def load_layout(name, embedding=None, view=None):
    path = LAYOUTS / f'{name}.yaml'
    if not path.exists():
        raise FileNotFoundError(f'no layout {name!r}; have {[p.stem for p in LAYOUTS.glob("*.yaml")]}')
    text = path.read_text()
    if '$embedding' in text and not embedding:
        raise ValueError(f'layout {name} needs --embedding')
    text = text.replace('$embedding', embedding or '').replace('$view', view or 'plain')
    return yaml.safe_load(text)


def build_panels(session, layout, unit, embed_kwargs=None, log=print):
    rows = []
    for row in layout['rows']:
        panels = []
        for spec in row:
            if isinstance(spec, str):
                panels.append(PANELS[spec](session, unit))
            elif 'embedding' in spec:
                panels.append(PANELS['embedding'](session, unit, log=log, embed_kwargs=embed_kwargs, **spec))
            elif 'behaviour' in spec:
                panels.append(PANELS['behaviour'](session, unit, span=spec['behaviour']))
            else:
                raise ValueError(f'unknown panel {spec}')
        rows.append(panels)
    return rows


def window_bins(session, start=None, duration=None, trials=None):
    b, t = session.bins, session.trials
    if trials:
        first, last = trials
        sel = t[(t.trial >= first) & (t.trial <= last)]
        lo, hi = sel.start.min(), sel.end.max()
    else:
        lo = start or 0.0
        hi = lo + (duration or 60.0)
    return np.flatnonzero((b.time.to_numpy() >= lo) & (b.time.to_numpy() < hi))


def compose(rows, backgrounds, bin_index, trail_rows):
    width = max(sum(p.w for p in row) for row in rows)
    height = sum(row[0].h for row in rows)
    frame = Image.new('RGB', (width, height), (255, 255, 255))
    y = 0
    for row, bgs in zip(rows, backgrounds):
        x = 0
        for p, bg in zip(row, bgs):
            img = bg.copy()
            p.draw(img, bin_index, trail_rows)
            frame.paste(img, (x, y))
            x += p.w
        y += row[0].h
    return frame


def render(session, layout_name, start=None, duration=None, trials=None, frame_time=None,
           embedding=None, view=None, preview=False, embed_kwargs=None, log=print):
    layout = load_layout(layout_name, embedding, view)
    vp = params()['video']
    unit = int(layout.get('panel', vp['panel']) * (0.5 if preview else 1))
    rows = build_panels(session, layout, unit, embed_kwargs, log=log)
    log('  drawing backgrounds ...')
    backgrounds = [[p.background() for p in row] for row in rows]
    times = session.bins.time.to_numpy()
    trail_s = vp['trail_s']

    def trail_for(i):
        lo = np.searchsorted(times, times[i] - trail_s)
        return np.arange(lo, i + 1)

    tag = ''.join(c if c.isalnum() or c in '_-' else '_' for c in (embedding or ''))
    if frame_time is not None:
        i = int(np.clip(np.searchsorted(times, frame_time), 0, len(times) - 1))
        path = figure_path(session, 'videos', f'{layout_name}{"_" + tag if tag else ""}_frame_{frame_time:g}s', suffix='.png')
        compose(rows, backgrounds, i, trail_for(i)).save(path)
        log(f'  wrote {path}')
        return path

    bins = window_bins(session, start, duration, trials)
    if preview:
        bins = bins[::2]
    if not len(bins):
        raise ValueError('the window holds no bins')
    window = f'trials_{trials[0]}-{trials[1]}' if trials else f'{times[bins[0]]:.0f}s_{times[bins[-1]] - times[bins[0]]:.0f}s'
    kw = embed_kwargs or {}
    fit = fit_suffix(session.bin_ms, kw.get('sigma_bins'), kw.get('subsample'))
    name = f'{layout_name}{"_" + tag if tag else ""}_{window}_{fit}{"_preview" if preview else ""}'
    path = figure_path(session, 'videos', name, suffix='.mp4')
    fps = 1000 / session.bin_ms / (2 if preview else 1)
    import imageio.v2 as imageio
    log(f'  rendering {len(bins)} frames at {fps:g} fps ...')
    with imageio.get_writer(path, fps=fps, codec='libx264', quality=8, macro_block_size=2,
                            ffmpeg_log_level='error') as writer:
        for n, i in enumerate(bins):
            writer.append_data(np.asarray(compose(rows, backgrounds, i, trail_for(i))))
            if n and n % 200 == 0:
                log(f'    {n}/{len(bins)}')
    log(f'  wrote {path}')
    return path
