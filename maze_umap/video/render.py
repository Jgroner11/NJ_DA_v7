"""Render a video from a layout: rows of panels, one frame per bin.

    python -m maze_umap video grid --session 26 --start 4731 --duration 60
    python -m maze_umap video trial_clip --session 26 --trials 40-55 --embedding patch_3_all --view valuable_patch
    python -m maze_umap video grid --session 26 --frame 4750          # one PNG, to check a layout
    python -m maze_umap video grid --session 26 --trials 40-45 --preview   # half size, every other frame

A layout (maze_umap/video/layouts/<name>.yaml) lists rows of panels; each panel is
'maze', 'info', {panel: name, w: units, h: units}, {behaviour: span, height: fraction of a
panel (default 1)} or {embedding: name, view: view}; embedding and behaviour also take w / h. "$embedding"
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
            elif 'panel' in spec:                              # {panel: maze, w: 1.3, h: 1.1}: a sized panel
                panels.append(PANELS[spec['panel']](session, unit, **{k: v for k, v in spec.items() if k != 'panel'}))
            elif 'embedding' in spec:
                panels.append(PANELS['embedding'](session, unit, log=log, embed_kwargs=embed_kwargs, **spec))
            elif 'behaviour' in spec:
                panels.append(PANELS['behaviour'](session, unit, span=spec['behaviour'],
                                                  **{k: v for k, v in spec.items() if k in ('height', 'w', 'h')}))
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


def find_video(session, layout_name, embedding, name=None):
    """The longest time-window video of this layout and embedding at the session's bin
    size, fitted at the default sigma with no subsample (any --fps), e.g.
    jump_review_full_0s_5013s_10ms_25fps.mp4. Returns dict(path, start s, length s, fps,
    step: bins per frame) or None. The start is from the name, so it is to the second:
    exact for a video from --start 0. name: use this file in the videos folder instead
    (it must still be named like one; raises if it isn't there or doesn't match)."""
    import re
    folder = figure_path(session, 'videos', 'x').parent
    pat = re.compile(rf'{re.escape(layout_name)}_{re.escape(embedding)}_(\d+)s_(\d+)s_{session.bin_ms}ms(?:_([\d.]+)fps)?\.mp4')
    files = [folder / Path(name).name] if name else folder.glob('*.mp4')
    found = [(int(m[2]), int(m[1]), m[3], p) for p in files if p.exists() and (m := pat.fullmatch(p.name))]
    if name and not found:
        raise SystemExit(f'--video {name}: no such {layout_name}_{embedding}_<start>s_<length>s_{session.bin_ms}ms[_<fps>fps].mp4 in {folder}')
    if not found:
        return None
    length, start, fps, path = max(found)
    native = 1000 / session.bin_ms
    step = max(1, round(native / float(fps))) if fps else 1
    return dict(path=path, start=start, length=length, fps=native / step, step=step)


def frame_geometry(session, layout_name, embedding=None, view=None, embed_kwargs=None, log=print):
    """Where every bin lands in a full-size video frame of this layout, exactly as render()
    draws it: dict(size=(width, height), maze=(n_bins, 2) px or None, embedding=(n_bins, 2)
    px or None, rects: {'maze' / 'embedding': [x0, y0, x1, y1]}), for the first maze and
    first embedding panel (NaN where not drawn; a point outside its rect is clipped in the video)."""
    from .panels import EmbeddingPanel, MazePanel
    layout = load_layout(layout_name, embedding, view)
    unit = int(layout.get('panel', params()['video']['panel']))
    rows = build_panels(session, layout, unit, embed_kwargs, log=log)
    out, y = dict(maze=None, embedding=None, rects={}), 0
    for row in rows:
        x = 0
        for p in row:
            if isinstance(p, MazePanel) and out['maze'] is None:
                out['maze'] = p.xy + (x, y)
                out['rects']['maze'] = [x, y, x + p.w, y + p.h]
            elif isinstance(p, EmbeddingPanel) and out['embedding'] is None:
                out['embedding'] = p.trail_px + (x, y)
                out['rects']['embedding'] = [x, y, x + p.w, y + p.h]
            x += p.w
        y += max(p.h for p in row)
    out['size'] = frame_size(rows)
    return out


def frame_size(rows):
    """(width, height) of a frame, rounded up to even numbers: H.264 needs them, and a frame
    that isn't would be stretched by a pixel, moving everything drawn on it."""
    w = max(sum(p.w for p in row) for row in rows)
    h = sum(max(p.h for p in row) for row in rows)
    return w + w % 2, h + h % 2


def compose(rows, backgrounds, bin_index, trail_rows):
    width, height = frame_size(rows)
    frame = Image.new('RGB', (width, height), (255, 255, 255))
    y = 0
    for row, bgs in zip(rows, backgrounds):
        x = 0
        for p, bg in zip(row, bgs):
            img = bg.copy()
            p.draw(img, bin_index, trail_rows)
            frame.paste(img, (x, y))
            x += p.w
        y += max(p.h for p in row)
    return frame


def render(session, layout_name, start=None, duration=None, trials=None, frame_time=None,
           embedding=None, view=None, preview=False, embed_kwargs=None, fps=None, log=print):
    """fps: draw a frame every k-th bin so the video plays at about this many frames per
    second, still in real time (k = bins per second / fps, rounded; at least 1). The
    trails still use every bin, so nothing between frames is lost. None: every bin."""
    layout = load_layout(layout_name, embedding, view)
    vp = params()['video']
    unit = int(layout.get('panel', vp['panel']) * (0.5 if preview else 1))
    rows = build_panels(session, layout, unit, embed_kwargs, log=log)
    log('  drawing backgrounds ...')
    backgrounds = [[p.background() for p in row] for row in rows]
    times = session.bins.time.to_numpy()
    trail_s = vp['trail_s']                                     # the longest trail any panel draws

    def trail_for(i):
        lo = np.searchsorted(times, times[i] - trail_s)
        return np.arange(lo, i + 1)

    tag = ''.join(c if c.isalnum() or c in '_-' else '_' for c in (embedding or ''))
    if frame_time is not None:
        i = int(np.clip(np.searchsorted(times, frame_time), 0, len(times) - 1))
        path = figure_path(session, 'videos', f'{layout_name}{"_" + tag if tag else ""}_frame_{frame_time:g}s_{session.bin_ms}ms', suffix='.png')
        compose(rows, backgrounds, i, trail_for(i)).save(path)
        log(f'  wrote {path}')
        return path

    native = 1000 / session.bin_ms                              # bins per second
    step = max(1, round(native / fps)) if fps else 1
    if preview:
        step *= 2
    bins = window_bins(session, start, duration, trials)[::step]
    if not len(bins):
        raise ValueError('the window holds no bins')
    window = f'trials_{trials[0]}-{trials[1]}' if trials else f'{times[bins[0]]:.0f}s_{times[bins[-1]] - times[bins[0]]:.0f}s'
    kw = embed_kwargs or {}
    fit = fit_suffix(session.bin_ms, kw.get('sigma_bins'), kw.get('subsample'))
    name = f'{layout_name}{"_" + tag if tag else ""}_{window}_{fit}{f"_{native / step:g}fps" if fps else ""}{"_preview" if preview else ""}'
    path = figure_path(session, 'videos', name, suffix='.mp4')
    fps = native / step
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
