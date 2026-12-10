"""Video panels. Each panel draws a static background once and paints the
current moment onto a copy of it every frame, so no frame re-renders anything.

    MazePanel        the maze image, with the head-position trail, port numbers (green: the
                     block's rewarded ports, red: the rest) and a green flash at each reward
    EmbeddingPanel   one embedding coloured by one view, with the trail
    InfoPanel        text: time, trial, trial type, port, reward, location
    BehaviourPanel   every trial's port coloured by trial type, block bands, a cursor
    MazePortsPanel   the maze panel with each port's centre ringed and numbered
    PortInfoPanel    start port (the previous trial's) and end port three ways, for the trial and its neighbours

Panels are `span` units wide and one unit high; a unit is params video.panel px.
The 3D embeddings are drawn with a fixed orthographic camera (azimuth, elevation
from params video.views or video.default_view), so where a point lands is known
exactly and the trail can be painted in numpy/PIL.
"""

import numpy as np
import pandas as pd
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
PORT_ON, PORT_OFF = (0, 160, 60), (215, 30, 30)    # port labels: the current block's rewarded ports / the rest
REWARD_GREEN = (0, 220, 70)
REWARD_FLASH_S = 0.6                               # how long the maze flashes green after a reward


def font(size):
    try:
        return ImageFont.truetype('arial.ttf', size)
    except OSError:
        return ImageFont.load_default(size=size)


def font_bold(size):
    try:
        return ImageFont.truetype('arialbd.ttf', size)
    except OSError:
        return font(size)


def hex_rgb(c):
    c = c.lstrip('#')
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def embedding_trail_s(bin_ms):
    """Seconds of trail in an embedding panel: video.embedding_trail_s for this bin size, else video.trail_s."""
    vp = params()['video']
    return float((vp.get('embedding_trail_s') or {}).get(bin_ms, vp['trail_s']))


def trail_colours(ages, trail_s):
    """RGB per dot, newest hot to oldest cold on the Turbo scale."""
    frac = np.clip(ages / trail_s, 0, 1)
    return (TURBO(TRAIL_HOT + (TRAIL_COLD - TRAIL_HOT) * frac)[:, :3] * 255).astype(int)


class Panel:
    span = 1

    def __init__(self, session, unit, w=None, h=None):
        """w, h: the panel's size in units (default span x 1)."""
        self.s, self.unit = session, unit
        self.w = round(unit * w) if w else unit * self.span
        self.h = round(unit * h) if h else unit

    def title(self, draw, text):
        draw.text((8, 6), text, fill=INK, font=font(max(11, self.unit // 28)))

    def background(self):
        raise NotImplementedError

    def draw(self, img, bin_index, trail_rows):
        pass


class MazePanel(Panel):
    port_labels = True

    def __init__(self, session, unit, w=None, h=None, **_):
        super().__init__(session, unit, w, h)
        img = session.maze_image
        scale = min(self.w / img.shape[1], self.h / img.shape[0])
        self.scale = scale
        self.size = (int(img.shape[1] * scale), int(img.shape[0] * scale))
        self.offset = ((self.w - self.size[0]) // 2, (self.h - self.size[1]) // 2)
        self.xy = np.column_stack([session.bins.head_x, session.bins.head_y]) * scale + self.offset
        # port labels: green for the current block's two rewarded ports, red for the rest. The block
        # is the latest trial's to have started (so between trials it's the one just finished)
        t = session.trials
        self.starts = t.start.to_numpy()
        self.pairs = t.block_pair.to_numpy().astype(int)
        self.centres = session.port_centres() * scale + self.offset
        mid = np.nanmean(self.centres, axis=0)
        out = self.centres - mid
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        self.label_xy = self.centres + out * (0.075 * min(self.size))        # just outside each port, away from the middle
        self.label_font = font_bold(max(16, self.unit // 22))
        rew = t[t.rewarded.to_numpy(bool) & np.isfinite(t.reward_time)]   # reward_time is set on unrewarded trials too
        self.rewards = rew.reward_time.to_numpy()                            # sorted, as the trials are
        self.reward_port = rew.port.to_numpy().astype(int)

    def background(self):
        canvas = Image.new('RGB', (self.w, self.h), BG)
        canvas.paste(Image.fromarray(self.s.maze_image).resize(self.size), self.offset)
        return canvas

    def draw(self, img, bin_index, trail_rows):
        d = ImageDraw.Draw(img)
        r = max(2, self.unit // 140)
        times = self.s.bins.time.to_numpy()
        now = times[bin_index]
        # the reward flash: for REWARD_FLASH_S after each reward, a green ring on its port and a green frame
        k = np.searchsorted(self.rewards, now, side='right') - 1
        if k >= 0 and now - self.rewards[k] < REWARD_FLASH_S:
            x, y = self.centres[self.reward_port[k] - 1]
            rad = 0.06 * min(self.size)
            if np.isfinite(x):
                d.ellipse([x - rad, y - rad, x + rad, y + rad], outline=REWARD_GREEN, width=max(5, self.unit // 70))
            e = max(6, self.unit // 60)
            d.rectangle([0, 0, self.w - 1, self.h - 1], outline=REWARD_GREEN, width=e)
        trail_s = params()['video']['trail_s']
        cols = trail_colours(now - times[trail_rows], trail_s)
        for row, c in zip(trail_rows, cols):
            x, y = self.xy[row]
            if np.isfinite(x):
                d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(c))
        if not self.port_labels:
            return
        i = max(np.searchsorted(self.starts, now, side='right') - 1, 0)
        active = {self.pairs[i] // 10, self.pairs[i] % 10}
        for q, (x, y) in enumerate(self.label_xy, start=1):
            if np.isfinite(x):
                d.text((x, y), str(q), fill=PORT_ON if q in active else PORT_OFF, font=self.label_font,
                       anchor='mm', stroke_width=3, stroke_fill=(255, 255, 255))


class EmbeddingPanel(Panel):
    def __init__(self, session, unit, embedding, view='plain', trail_unfitted=True, embed_kwargs=None, log=print,
                 w=None, h=None, **_):
        super().__init__(session, unit, w, h)
        self.name, self.view = embedding, view
        self.e = embed(session, embedding, log=log, **(embed_kwargs or {}))
        views = params()['video']['views']                 # '<embedding>_<bin>ms' first, then '<embedding>'
        az, el = np.radians(views.get(f'{embedding}_{session.bin_ms}ms', views.get(embedding, params()['video']['default_view'])))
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
        trail_s = embedding_trail_s(self.s.bin_ms)
        ages = times[bin_index] - times[trail_rows]
        trail_rows, ages = trail_rows[ages <= trail_s], ages[ages <= trail_s]
        cols = trail_colours(ages, trail_s)
        for row, c in zip(trail_rows, cols):
            x, y = self.trail_px[row]
            if not np.isfinite(x):
                continue
            colour = tuple(c) if self.e.mask[row] else TRANSFORMED
            d.ellipse([x - r, y - r, x + r, y + r], fill=colour)


class InfoPanel(Panel):
    def __init__(self, session, unit, w=None, h=None, **_):
        super().__init__(session, unit, w, h)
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
    """v5's behaviour_plot.m figure, drawn once with matplotlib, with a line at the current trial.

    Top, the port strip: one circle per trial at its port, in that port's colour,
    filled if rewarded and open if not. Below, the rolling share of the last
    ROLLING trials at a correct port and rewarded. Blocks are shaded down both
    in their rewarded pair's colour washed towards white. Trials sit at x = 1..n
    in s.trials order; between trials the line sits halfway between the two.
    """
    ROLLING = 20
    TINT = 0.25                    # how much of the pair's colour survives the wash
    LINE = (82, 81, 78)            # the current-trial line, v5's #52514e
    INCHES = 4.8                   # the figure is span * INCHES by INCHES; dpi scales it to the panel

    def __init__(self, session, unit, span=2, height=1.0, w=None, h=None, **_):
        self.span = span
        super().__init__(session, unit, w, h or height)   # height: a fraction of a unit, to keep the strip short
        self.t = session.trials
        self.starts = self.t.start.to_numpy()
        self.trial_row = {int(k): i for i, k in enumerate(self.t.trial)}

    def background(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        t, n = self.t, len(self.t)
        colours = params()['port_colors']
        dpi = self.unit / self.INCHES
        fig = Figure(figsize=(self.w / dpi, self.h / dpi), dpi=dpi, facecolor='white')
        FigureCanvasAgg(fig)
        fs = 7.5

        # the axes take the left of the panel; the legends get a fixed margin at the right
        margin_in, left_in, bottom_in, top_in = 1.95, 0.55, 0.42, 0.08
        W, H = self.w / dpi, self.h / dpi
        ax_w = (W - left_in - margin_in) / W
        port_h = 0.36 * (H - bottom_in - top_in) / H
        rate_h = (H - bottom_in - top_in) / H - port_h
        ax_rate = fig.add_axes([left_in / W, bottom_in / H, ax_w, rate_h])
        ax_port = fig.add_axes([left_in / W, bottom_in / H + rate_h, ax_w, port_h], sharex=ax_rate)

        x = np.arange(1, n + 1)
        block_first = np.flatnonzero(t.block.ne(t.block.shift()).to_numpy())
        edges = np.r_[0, block_first[1:] + 0.5, n]
        bands = []
        for k, first in enumerate(block_first):
            pair = int(t.block_pair.iloc[first])
            a, b_ = pair // 10, pair % 10
            rgb = 1 - self.TINT * (1 - np.array(hex_rgb(colours[a - 1])) / 255)
            for ax in (ax_port, ax_rate):
                ax.axvspan(edges[k], edges[k + 1], color=rgb, lw=0, zorder=0)
            bands.append(Patch(color=rgb, label=f'Block {k + 1} (ports {a}, {b_})'))

        port = t.port.to_numpy().astype(int)
        rewarded = t.rewarded.to_numpy(bool)
        rgb = np.array([np.array(hex_rgb(colours[p - 1])) / 255 for p in port])
        size = 9
        ax_port.scatter(x[rewarded], port[rewarded], s=size, c=rgb[rewarded], lw=0, zorder=2)
        ax_port.scatter(x[~rewarded], port[~rewarded], s=size, facecolors='none', edgecolors=rgb[~rewarded],
                        lw=0.7, zorder=2)
        ax_port.set_ylim(0.3, 8.7)
        ax_port.set_yticks(range(1, 9))
        ax_port.invert_yaxis()
        ax_port.set_ylabel('Port', fontsize=fs)
        ax_port.tick_params(axis='x', labelbottom=False, length=0)

        roll = lambda v: 100 * pd.Series(v.astype(float)).rolling(self.ROLLING, min_periods=1).mean()
        ax_rate.plot(x, roll(t.correct.to_numpy(bool)), color=(0.10, 0.15, 0.50), lw=1.4, zorder=2,
                     label=f'% correct port (last {self.ROLLING})')
        ax_rate.plot(x, roll(rewarded), color=(0.25, 0.60, 0.85), lw=1.4, zorder=2,
                     label=f'% rewarded (last {self.ROLLING})')
        ax_rate.set_ylim(0, 102)
        ax_rate.set_yticks(range(0, 101, 20))
        ax_rate.set_xlim(0, n)
        ax_rate.set_xlabel('Trial', fontsize=fs, labelpad=1)
        ax_rate.set_ylabel('% (rolling)', fontsize=fs)
        for ax in (ax_port, ax_rate):
            ax.tick_params(labelsize=fs - 1, pad=1.5)
            ax.set_axisbelow(False)

        lx = (left_in + 0.08) / W + ax_w
        grey = (0.5, 0.5, 0.5)
        fill_key = [Line2D([], [], ls='', marker='o', ms=4, mfc=grey, mec=grey, label='rewarded'),
                    Line2D([], [], ls='', marker='o', ms=4, mfc='none', mec=grey, label='unrewarded')]
        top_port = ax_port.get_position().y1
        top_rate = ax_rate.get_position().y1
        kw = dict(fontsize=fs - 0.5, frameon=False, borderaxespad=0, handlelength=1.4, labelspacing=0.35)
        fig.legend(handles=fill_key, loc='upper left', bbox_to_anchor=(lx, top_port), **kw)
        blocks = fig.legend(handles=bands, loc='upper left', bbox_to_anchor=(lx, top_rate), **kw)
        fig.canvas.draw()
        below = blocks.get_window_extent().y0 / self.h - 0.03
        fig.legend(handles=ax_rate.get_lines(), loc='upper left', bbox_to_anchor=(lx, below), **kw)
        fig.canvas.draw()

        # where trial x lands in image pixels, and the vertical extent of the two axes
        x0, x1 = ax_rate.transData.transform([(0, 0), (n, 0)])[:, 0]
        self.x_px = lambda xv: x0 + xv / n * (x1 - x0)
        self.y_top = self.h - ax_port.bbox.y1
        self.y_bottom = self.h - ax_rate.bbox.y0
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        return img.resize((self.w, self.h)) if img.size != (self.w, self.h) else img

    def draw(self, img, bin_index, trail_rows):
        b = self.s.bins.iloc[bin_index]
        if b.trial:
            xv = self.trial_row[int(b.trial)] + 1
        else:
            xv = np.searchsorted(self.starts, b.time) + 0.5
        x = self.x_px(xv)
        w = max(1, round(self.unit / 240))
        ImageDraw.Draw(img).line([x, self.y_top, x, self.y_bottom], fill=self.LINE, width=w)


class MazePortsPanel(MazePanel):
    """The maze with each port's centre ringed and numbered (Session.port_centres)."""
    port_labels = False                                # it numbers them itself, in the port colours

    def background(self):
        canvas = super().background()
        d = ImageDraw.Draw(canvas)
        colours = params()['port_colors']
        rad = params()['tracking']['port_threshold_px'] * self.scale
        f = font(max(11, self.unit // 30))
        for q, (x, y) in enumerate(self.s.port_centres() * self.scale + self.offset, start=1):
            c = hex_rgb(colours[q - 1])
            d.ellipse([x - rad, y - rad, x + rad, y + rad], outline=c, width=2)
            d.text((x + rad + 3, y - f.size / 2), str(q), fill=c, font=f)
        return canvas


class PortInfoPanel(Panel):
    """The current trial and its neighbours: end port (the trial's labelled port) and
    start port (the previous trial's port)."""
    span = 1
    DIM = (150, 150, 150)

    def __init__(self, session, unit, w=None, h=None, **_):
        super().__init__(session, unit, w, h)
        self.p = session.trials[['trial', 'port']].reset_index(drop=True)
        self.starts = session.trials.start.to_numpy()
        self.ends = session.trials.end.to_numpy()

    def background(self):
        return Image.new('RGB', (self.w, self.h), BG)

    def draw(self, img, bin_index, trail_rows):
        b = self.s.bins.iloc[bin_index]
        d = ImageDraw.Draw(img)
        f = font(max(11, self.unit // 30))
        line = f.size + 6
        y = 12

        def text(x, s, fill=INK):
            d.text((x, y), s, fill=fill, font=f)

        text(14, f'session {self.s.info.session}   time {int(b.time // 60):d}:{b.time % 60:04.1f}')
        y += line
        if b.in_trial:
            row = int(np.flatnonzero(self.p.trial.to_numpy() == b.trial)[0])
            text(14, f'trial {int(b.trial)}')
        else:
            row = int(min(np.searchsorted(self.starts, b.time), len(self.p) - 1))
            text(14, 'trial -')
            if 0 < row and b.time < self.starts[row]:          # in the gap between two trials
                gap = self.starts[row] - self.ends[row - 1]
                text(int(self.w * 0.24), f'between {int(self.p.trial.iloc[row - 1])} and '
                                         f'{int(self.p.trial.iloc[row])}: gap {gap:.2f} s', self.DIM)
        y += line
        text(14, f'at port {int(b.port_at)}' if b.port_at else 'between ports')
        text(int(self.w * 0.40), f'graph {b.graph_location or "-"}')
        y += int(line * 1.5)

        cols = [14, int(self.w * 0.25), int(self.w * 0.50)]
        for x, n in zip(cols, ['trial', 'start', 'end']):
            text(x, n, self.DIM)
        y += line
        trials = self.p.trial.to_numpy()
        for r in range(max(row - 1, 0), min(row + 2, len(self.p))):
            current = r == row and b.in_trial
            if current:
                d.rectangle([8, y - 2, self.w - 8, y + f.size + 3], fill=(235, 240, 250))
            text(cols[0], str(int(trials[r])), INK if current else self.DIM)
            follows = r > 0 and trials[r] - trials[r - 1] == 1
            text(cols[1], str(int(self.p.port.iloc[r - 1])) if follows else '-')
            text(cols[2], str(int(self.p.port.iloc[r])))
            y += line
        text(14, "end = the trial's port; start = the previous trial's port", self.DIM)


PANELS = {'maze': MazePanel, 'maze_ports': MazePortsPanel, 'embedding': EmbeddingPanel, 'info': InfoPanel,
          'behaviour': BehaviourPanel, 'port_info': PortInfoPanel}
