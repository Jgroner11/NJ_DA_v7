"""Video panels. Each panel draws a static background once and paints the
current moment onto a copy of it every frame, so no frame re-renders anything.

    MazePanel        the maze image, with the head-position trail
    EmbeddingPanel   one embedding coloured by one view, with the trail
    InfoPanel        text: time, trial, trial type, port, reward, location
    BehaviourPanel   every trial's port coloured by trial type, block bands, a cursor

Panels are `span` units wide and one unit high; a unit is params video.panel px.
The 3D embeddings are drawn with a fixed orthographic camera (azimuth, elevation
from params video.views or video.default_view), so where a point lands is known
exactly and the trail can be painted in numpy/PIL.
"""

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont

from ..config import params
from ..embed import embed
from ..plots.common import colour_values, underlay_colour
from ..views import resolve as resolve_view

TURBO = colormaps['turbo']
TRAIL_HOT, TRAIL_COLD = 0.85, 0.20
TRANSFORMED = (255, 0, 255)
BG = (255, 255, 255)
INK = (40, 40, 40)


def font(size):
    try:
        return ImageFont.truetype('arial.ttf', size)
    except OSError:
        return ImageFont.load_default(size=size)


def hex_rgb(c):
    c = c.lstrip('#')
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def trail_colours(ages, trail_s):
    """RGB per dot, newest hot to oldest cold on the Turbo scale."""
    frac = np.clip(ages / trail_s, 0, 1)
    return (TURBO(TRAIL_HOT + (TRAIL_COLD - TRAIL_HOT) * frac)[:, :3] * 255).astype(int)


class Panel:
    span = 1

    def __init__(self, session, unit):
        self.s, self.unit = session, unit
        self.w, self.h = unit * self.span, unit

    def title(self, draw, text):
        draw.text((8, 6), text, fill=INK, font=font(max(11, self.unit // 28)))

    def background(self):
        raise NotImplementedError

    def draw(self, img, bin_index, trail_rows):
        pass


class MazePanel(Panel):
    def __init__(self, session, unit, **_):
        super().__init__(session, unit)
        img = session.maze_image
        scale = min(self.w / img.shape[1], self.h / img.shape[0])
        self.scale = scale
        self.size = (int(img.shape[1] * scale), int(img.shape[0] * scale))
        self.offset = ((self.w - self.size[0]) // 2, (self.h - self.size[1]) // 2)
        self.xy = np.column_stack([session.bins.head_x, session.bins.head_y]) * scale + self.offset

    def background(self):
        canvas = Image.new('RGB', (self.w, self.h), BG)
        canvas.paste(Image.fromarray(self.s.maze_image).resize(self.size), self.offset)
        return canvas

    def draw(self, img, bin_index, trail_rows):
        d = ImageDraw.Draw(img)
        r = max(2, self.unit // 140)
        times = self.s.bins.time.to_numpy()
        trail_s = params()['video']['trail_s']
        cols = trail_colours(times[bin_index] - times[trail_rows], trail_s)
        for row, c in zip(trail_rows, cols):
            x, y = self.xy[row]
            if np.isfinite(x):
                d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(c))


class EmbeddingPanel(Panel):
    def __init__(self, session, unit, embedding, view='plain', trail_unfitted=True, embed_kwargs=None, log=print, **_):
        super().__init__(session, unit)
        self.name, self.view = embedding, view
        self.e = embed(session, embedding, log=log, **(embed_kwargs or {}))
        az, el = np.radians(params()['video']['views'].get(embedding, params()['video']['default_view']))
        rot_z = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
        rot_x = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
        self.rot = rot_x @ rot_z
        fitted = self.e.points @ self.rot.T
        lo, hi = np.percentile(fitted[:, :2], [0.5, 99.5], axis=0)
        margin = 0.08 * unit
        self.k = min((self.w - 2 * margin) / (hi[0] - lo[0]), (self.h - 2 * margin) / (hi[1] - lo[1]))
        self.c_world = (lo + hi) / 2
        self.fitted_px = self.project(self.e.points)
        pts = self.e.all_points(log=log) if trail_unfitted else self.e.on_bins()
        self.trail_px = self.project(pts)

    def project(self, pts):
        q = pts @ self.rot.T
        x = (q[:, 0] - self.c_world[0]) * self.k + self.w / 2
        y = self.h / 2 - (q[:, 1] - self.c_world[1]) * self.k
        return np.column_stack([x, y])

    def background(self):
        canvas = Image.new('RGB', (self.w, self.h), BG)
        d = ImageDraw.Draw(canvas)
        rows = np.flatnonzero(self.e.mask)
        px = self.fitted_px
        if self.view == 'plain':
            colours = np.tile(hex_rgb('#7F7F7F'), (len(px), 1))
        else:
            v = resolve_view(self.view)
            values, kind, names, cmap = colour_values(self.s, v.color)
            values = values[rows]
            shown = self.s.bins.eval(v.only).to_numpy(bool)[rows] if v.only else np.ones(len(rows), bool)
            colours = np.tile(hex_rgb(underlay_colour()), (len(px), 1))
            if kind == 'category':
                for code, c in cmap.items():
                    colours[shown & (values == code)] = hex_rgb(c)
            else:
                from ..registry import get
                lab = get(v.color)
                lo, hi = lab.range or (np.nanpercentile(values, 1), np.nanpercentile(values, 99))
                ok = shown & np.isfinite(values)
                cm = colormaps.get(lab.scale.lower(), colormaps['viridis']) if lab.scale.lower() in colormaps else colormaps['viridis']
                colours[ok] = (cm(np.clip((values[ok] - lo) / (hi - lo), 0, 1))[:, :3] * 255).astype(int)
        order = np.random.default_rng(0).permutation(len(px))      # no colour always on top
        for (x, y), c in zip(px[order], colours[order]):
            d.point((x, y), fill=tuple(int(v) for v in c))
        self.title(d, f'{self.name} · {self.view}')
        return canvas

    def draw(self, img, bin_index, trail_rows):
        d = ImageDraw.Draw(img)
        r = max(3, self.unit // 110)
        times = self.s.bins.time.to_numpy()
        cols = trail_colours(times[bin_index] - times[trail_rows], params()['video']['trail_s'])
        for row, c in zip(trail_rows, cols):
            x, y = self.trail_px[row]
            if not np.isfinite(x):
                continue
            colour = tuple(c) if self.e.mask[row] else TRANSFORMED
            d.ellipse([x - r, y - r, x + r, y + r], fill=colour)


class InfoPanel(Panel):
    def __init__(self, session, unit, **_):
        super().__init__(session, unit)
        from ..labels import TRIAL_TYPES
        self.types = TRIAL_TYPES

    def background(self):
        return Image.new('RGB', (self.w, self.h), BG)

    def draw(self, img, bin_index, trail_rows):
        b = self.s.bins.iloc[bin_index]
        d = ImageDraw.Draw(img)
        lines = [f'session {self.s.info.session}  ({self.s.info.date})',
                 f'time  {int(b.time // 60):d}:{b.time % 60:04.1f}']
        if b.in_trial:
            lines += [f'trial  {int(b.trial)}   block {int(b.block)} (ports {int(b.block_pair)})',
                      f'{self.types[int(b.trial_type)]}',
                      f'trial port {int(b.port)}   ' + (f'reward {int(b.reward_ms)} ms' if b.rewarded else 'unrewarded'),
                      f'{"post" if b.post else "pre"} discovery',
                      f'at port {int(b.port_at)}' if b.port_at else 'between ports',
                      f'graph: {b.graph_location or "-"}']
        else:
            lines.append('between trials')
        f = font(max(12, self.unit // 22))
        for i, line in enumerate(lines):
            d.text((14, 14 + i * (f.size + 8)), line, fill=INK, font=f)


class BehaviourPanel(Panel):
    def __init__(self, session, unit, span=2, **_):
        self.span = span
        super().__init__(session, unit)
        from ..labels import LABELS
        self.t = session.trials
        self.colours = LABELS['trial_type'].colours
        self.pad = 30

    def x_of(self, trial_row):
        return self.pad + trial_row / max(len(self.t) - 1, 1) * (self.w - 2 * self.pad)

    def y_of(self, port):
        return self.pad + (port - 1) / 7 * (self.h - 2 * self.pad)

    def background(self):
        canvas = Image.new('RGB', (self.w, self.h), BG)
        d = ImageDraw.Draw(canvas)
        t = self.t
        starts = np.flatnonzero(t.block.ne(t.block.shift()).to_numpy())
        for i, st in enumerate(starts):
            en = starts[i + 1] if i + 1 < len(starts) else len(t)
            pair = t.block_pair.iloc[st]
            for port in (int(pair // 10), int(pair % 10)):
                y = self.y_of(port)
                d.rectangle([self.x_of(st), y - 6, self.x_of(en - 1), y + 6], fill=(232, 240, 232))
        r = max(2, self.unit // 160)
        for row, (port, tt) in enumerate(zip(t.port, t.trial_type)):
            x, y = self.x_of(row), self.y_of(port)
            d.ellipse([x - r, y - r, x + r, y + r], fill=hex_rgb(self.colours[int(tt)]))
        f = font(max(10, self.unit // 32))
        for port in range(1, 9):
            d.text((6, self.y_of(port) - f.size / 2), str(port), fill=INK, font=f)
        self.title(d, 'trials (port, coloured by trial type; green bands: rewarded pair)')
        return canvas

    def draw(self, img, bin_index, trail_rows):
        b = self.s.bins.iloc[bin_index]
        if not b.trial:
            row = np.searchsorted(self.t.start.to_numpy(), b.time) - 0.5
        else:
            row = np.flatnonzero(self.t.trial.to_numpy() == b.trial)[0]
        x = self.x_of(row)
        ImageDraw.Draw(img).line([x, 4, x, self.h - 4], fill=(214, 39, 40), width=2)


PANELS = {'maze': MazePanel, 'embedding': EmbeddingPanel, 'info': InfoPanel, 'behaviour': BehaviourPanel}
