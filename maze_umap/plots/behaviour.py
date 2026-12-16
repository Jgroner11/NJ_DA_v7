"""The behaviour figure: every trial's port and the rolling performance, with no neural data.

v5's behaviour_plot.m. The `behaviour` command saves it for each session, and the videos'
BehaviourPanel draws the same figure with a line at the current trial.
"""

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..config import params

ROLLING = 20
TINT = 0.25                    # how much of the pair's colour survives the wash


def behaviour_figure(session, w_in, h_in, dpi, title=None):
    """(figure, port axes, performance axes), w_in x h_in inches.

    Top, the port strip: one circle per trial at its port, in that port's colour,
    filled if rewarded and open if not. Below, the rolling share of the last
    ROLLING trials at a correct port and rewarded (over the trials so far, for the
    first ROLLING). Blocks are shaded down both in their rewarded pair's colour washed
    towards white. Trials sit at x = 1..n in session.trials order.
    """
    t, n = session.trials, len(session.trials)
    colours = params()['port_colors']
    fig = Figure(figsize=(w_in, h_in), dpi=dpi, facecolor='white')
    FigureCanvasAgg(fig)
    fs = 7.5

    # the axes take the left of the panel; the legends get a fixed margin at the right
    margin_in, left_in, bottom_in, top_in = 1.95, 0.55, 0.42, 0.36 if title else 0.08
    W, H = w_in, h_in
    ax_w = (W - left_in - margin_in) / W
    port_h = 0.36 * (H - bottom_in - top_in) / H
    rate_h = (H - bottom_in - top_in) / H - port_h
    ax_rate = fig.add_axes([left_in / W, bottom_in / H, ax_w, rate_h])
    ax_port = fig.add_axes([left_in / W, bottom_in / H + rate_h, ax_w, port_h], sharex=ax_rate)

    if title:
        fig.text(left_in / W, 1 - 0.1 / H, title, fontsize=fs + 2, va='top')

    x = np.arange(1, n + 1)
    block_first = np.flatnonzero(t.block.ne(t.block.shift()).to_numpy())
    edges = np.r_[0, block_first[1:] + 0.5, n]
    bands = []
    for k, first in enumerate(block_first):
        pair = int(t.block_pair.iloc[first])
        a, b_ = pair // 10, pair % 10
        rgb = 1 - TINT * (1 - np.array(to_rgb(colours[a - 1])))
        for ax in (ax_port, ax_rate):
            ax.axvspan(edges[k], edges[k + 1], color=rgb, lw=0, zorder=0)
        bands.append(Patch(color=rgb, label=f'Block {k + 1} (ports {a}, {b_})'))

    port = t.port.to_numpy().astype(int)
    rewarded = t.rewarded.to_numpy(bool)
    rgb = np.array([np.array(to_rgb(colours[p - 1])) for p in port])
    size = 9
    ax_port.scatter(x[rewarded], port[rewarded], s=size, c=rgb[rewarded], lw=0, zorder=2)
    ax_port.scatter(x[~rewarded], port[~rewarded], s=size, facecolors='none', edgecolors=rgb[~rewarded],
                    lw=0.7, zorder=2)
    ax_port.set_ylim(0.3, 8.7)
    ax_port.set_yticks(range(1, 9))
    ax_port.invert_yaxis()
    ax_port.set_ylabel('Port', fontsize=fs)
    ax_port.tick_params(axis='x', labelbottom=False, length=0)

    roll = lambda v: 100 * pd.Series(v.astype(float)).rolling(ROLLING, min_periods=1).mean()
    ax_rate.plot(x, roll(t.correct.to_numpy(bool)), color=(0.10, 0.15, 0.50), lw=1.4, zorder=2,
                 label=f'% correct port (last {ROLLING})')
    ax_rate.plot(x, roll(rewarded), color=(0.25, 0.60, 0.85), lw=1.4, zorder=2,
                 label=f'% rewarded (last {ROLLING})')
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
    below = blocks.get_window_extent().y0 / fig.bbox.height - 0.03
    fig.legend(handles=ax_rate.get_lines(), loc='upper left', bbox_to_anchor=(lx, below), **kw)
    fig.canvas.draw()
    return fig, ax_port, ax_rate
