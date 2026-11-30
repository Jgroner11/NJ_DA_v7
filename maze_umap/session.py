"""Session: one recording's trials, bins and spikes, built from the fetched tables.

    s = Session(26)                 # by DataJoint session number, date or name
    s.trials                        # one row per trial, every trial label as a column
    s.bins                          # one row per bin (s.bin_ms), every trial and bin label as a column
    s.spikes()                      # (n_bins, n_units) smoothed, z-scored; same row order as s.bins
    s.counts                        # (n_bins, n_units) raw spike counts

Bins cover the session from 0 to the end of the last trial; a bin belongs to a
trial if its centre falls between the trial's start and start + duration. Every
table is computed when first used; counts are cached on disk per bin size.
"""

import json
from functools import cached_property

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import convolve1d

from . import labels  # noqa: F401  (registers every label)
from .config import CACHE, params, session_info
from .fetch import is_fetched, raw_dir
from .registry import LABELS


class Session:
    def __init__(self, which, bin_ms=None):
        self.info = session_info(which)
        self.bin_ms = int(bin_ms or params()['bin_ms'])
        self.raw = raw_dir(self.info)
        if not is_fetched(self.info):
            raise FileNotFoundError(f'session {self.info.session} not fetched yet: run `python -m maze_umap fetch`')

    def __repr__(self):
        return f'Session({self.info.session}, {self.info.date}, bin_ms={self.bin_ms})'

    @property
    def name(self):
        return self.info.short

    # ── raw tables ──
    @cached_property
    def meta(self):
        return json.loads((self.raw / 'meta.json').read_text())

    @cached_property
    def blocks(self):
        return pd.read_pickle(self.raw / 'blocks.pkl')

    @cached_property
    def units(self):
        return pd.read_pickle(self.raw / 'units.pkl')

    @cached_property
    def pose(self):
        return pd.read_pickle(self.raw / 'pose.pkl')

    @cached_property
    def visits(self):
        return pd.read_pickle(self.raw / 'visits.pkl')

    @cached_property
    def maze_image(self):
        return np.asarray(Image.open(self.raw / 'maze.png').convert('RGB'))

    @cached_property
    def fingerprint(self):
        """Identifies the fetched data, for cache keys."""
        return json.dumps(self.meta['counts'], sort_keys=True)

    # ── trials ──
    @cached_property
    def trials(self):
        t = pd.read_pickle(self.raw / 'trials.pkl')
        for label in LABELS.values():
            if label.level == 'trial':
                t[label.name] = label.func(t, self)
        return t

    # ── bins ──
    @cached_property
    def bin_times(self):
        end = self.trials.end.iloc[-1]
        n = int(np.ceil(end * 1000 / self.bin_ms))
        return (np.arange(n) + 0.5) * self.bin_ms / 1000

    @cached_property
    def bin_trial_row(self):
        """Row of s.trials each bin falls in, -1 between trials."""
        t = self.trials
        row = np.searchsorted(t.start.values, self.bin_times, side='right') - 1
        inside = (row >= 0) & (self.bin_times < t.end.values[np.maximum(row, 0)])
        return np.where(inside, row, -1)

    @cached_property
    def bins(self):
        t, row = self.trials, self.bin_trial_row
        inside = row >= 0
        b = pd.DataFrame({'time': self.bin_times, 'in_trial': inside})
        b['trial'] = np.where(inside, t.trial.values[np.maximum(row, 0)], 0)
        copy = ['port', 'reward_time'] + [n for n, l in LABELS.items() if l.level == 'trial']
        for name in dict.fromkeys(copy):
            fill = LABELS[name].fill if name in LABELS else (np.nan if name == 'reward_time' else 0)
            values = t[name].values[np.maximum(row, 0)]
            b[name] = np.where(inside, values, fill)
            if name in LABELS and LABELS[name].kind == 'bool':
                b[name] = b[name].astype(bool)
        for label in LABELS.values():
            if label.level == 'bin':
                b[label.name] = label.func(b, t, self)
        return b

    # ── tracking helpers used by bin labels ──
    def frame_times(self, frames):
        """Session seconds of (trial, frame_idx_in_trial) rows."""
        t = self.trials.set_index('trial')
        return t.start.reindex(frames.trial).values + frames.frame_idx_in_trial.values / t.fps.reindex(frames.trial).values

    def head_position(self):
        if not hasattr(self, '_head'):
            p = self.pose[self.pose.bodypart_name == 'headstage']
            p = p[p.trial.isin(self.trials.trial)]
            time = self.frame_times(p)
            good = (p.traj_likelihood.values >= params()['tracking']['min_likelihood']) & np.isfinite(time)
            order = np.argsort(time[good])
            ft, x, y = time[good][order], p.traj_x.values[good][order], p.traj_y.values[good][order]
            inside = self.bin_trial_row >= 0
            hx = np.interp(self.bin_times, ft, x, left=np.nan, right=np.nan)
            hy = np.interp(self.bin_times, ft, y, left=np.nan, right=np.nan)
            self._head = (np.where(inside, hx, np.nan), np.where(inside, hy, np.nan))
        return self._head

    def port_centres(self):
        """(8, 2) pixel centre of each port: mean head position at reward time over the trials at that port."""
        if not hasattr(self, '_ports'):
            p = self.pose[self.pose.bodypart_name == 'headstage']
            p = p[p.trial.isin(self.trials.trial)]
            time = self.frame_times(p)
            good = (p.traj_likelihood.values >= params()['tracking']['min_likelihood']) & np.isfinite(time)
            order = np.argsort(time[good])
            ft, x, y = time[good][order], p.traj_x.values[good][order], p.traj_y.values[good][order]
            t = self.trials
            rx = np.interp(t.reward_time, ft, x, left=np.nan, right=np.nan)
            ry = np.interp(t.reward_time, ft, y, left=np.nan, right=np.nan)
            self._ports = np.array([[np.nanmean(rx[t.port == q]), np.nanmean(ry[t.port == q])] for q in range(1, 9)])
        return self._ports

    def graph_location_per_bin(self):
        """(label, type) arrays: the NaviGraph node/edge at each bin's frame."""
        if not hasattr(self, '_graph'):
            v = self.visits.sort_values(['trial', 'start_frame_in_trial'])
            t, row = self.trials, self.bin_trial_row
            inside = row >= 0
            fps = t.fps.values[np.maximum(row, 0)]
            frame = np.floor((self.bin_times - t.start.values[np.maximum(row, 0)]) * fps).astype(np.int64)
            key = np.where(inside, self.bins_trial_numbers() * 10**7 + frame, -1)
            start = v.trial.values.astype(np.int64) * 10**7 + v.start_frame_in_trial.values
            stop = v.trial.values.astype(np.int64) * 10**7 + v.end_frame_in_trial.values
            i = np.searchsorted(start, key, side='right') - 1
            ok = inside & (i >= 0) & (key <= stop[np.maximum(i, 0)])
            labels = np.where(ok, v.location_label.values[np.maximum(i, 0)], '')
            types = np.where(ok, v.location_type.values[np.maximum(i, 0)], '')
            self._graph = (labels, types)
        return self._graph

    def bins_trial_numbers(self):
        return np.where(self.bin_trial_row >= 0, self.trials.trial.values[np.maximum(self.bin_trial_row, 0)], 0)

    # ── spikes ──
    @cached_property
    def counts(self):
        """(n_bins, n_units) uint16 spike counts, cached in cache/counts/."""
        path = CACHE / 'counts' / f'{self.name}_{self.bin_ms}ms.npz'
        if path.exists():
            z = np.load(path)
            if str(z['fingerprint']) == self.fingerprint:
                return z['counts']
        sp = np.load(self.raw / 'spikes.npz')
        start = self.trials.set_index('trial').start
        time = start.reindex(sp['trial']).values + sp['time']
        idx = np.floor(time * 1000 / self.bin_ms).astype(np.int64)
        n_bins, n_units = len(self.bin_times), len(self.units)
        keep = (idx >= 0) & (idx < n_bins) & np.isfinite(time)
        flat = np.bincount(idx[keep] * n_units + sp['unit'][keep], minlength=n_bins * n_units)
        counts = flat.reshape(n_bins, n_units).astype(np.uint16)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, counts=counts, fingerprint=self.fingerprint)
        return counts

    def spikes(self, sigma_bins=None, units=None):
        """(n_bins, n_kept) float32: counts smoothed along time and z-scored per unit.

        units: optional boolean mask over s.units. Units with no variance after
        smoothing are dropped; s.kept_units(...) says which remain.
        """
        sigma = params()['sigma_bins'] if sigma_bins is None else sigma_bins
        cache = self.__dict__.setdefault('_spikes', {})
        if sigma not in cache:
            x = self.counts.astype(np.float32)
            if sigma > 0:
                r = int(np.ceil(3 * sigma))
                k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
                x = convolve1d(x, (k / k.sum()).astype(np.float32), axis=0, mode='constant')
            sd = x.std(axis=0)
            usable = sd > 0
            x = (x[:, usable] - x[:, usable].mean(axis=0)) / sd[usable]
            cache[sigma] = (x.astype(np.float32), usable)
        x, usable = cache[sigma]
        if units is None:
            return x
        return x[:, np.asarray(units)[usable]]

    def kept_units(self, sigma_bins=None):
        sigma = params()['sigma_bins'] if sigma_bins is None else sigma_bins
        self.spikes(sigma)
        return self.units[self.__dict__['_spikes'][sigma][1]]
