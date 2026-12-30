"""Movement states and onsets, from the clean head speed (speed.clean_speed).

    o = detect(session)           dict(t, v, moving, onsets, offsets)
    r = umap_speed_around(steps, session, o['onsets'])   UMAP speed around the onsets, mean and SEM over trials

Each moment on the speed grid is labelled, with params movement_onset:
    1. moving where speed is at or above `threshold`, otherwise not moving (missing speed: not moving)
    2. a not-moving stretch shorter than `min_pause_s` between two moving stretches becomes moving
       (so a brief dip joins the movements on either side)
    3. a moving stretch shorter than `min_move_s` becomes not moving
An onset is a switch from not moving to moving, an offset the reverse; a switch next to missing speed
is left out, so a tracking gap never makes one. Only switches inside trials are kept.
"""

import numpy as np

from ..config import params


def _runs(mask):
    """(start, stop) of every run of True in mask."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))


def label(t, v, threshold, min_pause_s, min_move_s):
    """Boolean moving / not moving for every sample, after filling short pauses and removing short moves."""
    dt = t[1] - t[0]
    moving = np.nan_to_num(v, nan=-1) >= threshold
    for a, b in list(_runs(~moving)):                      # short pauses between two movements
        if a > 0 and b < len(v) and (b - a) * dt < min_pause_s:
            moving[a:b] = True
    for a, b in list(_runs(moving)):                       # short movements
        if (b - a) * dt < min_move_s:
            moving[a:b] = False
    return moving


def detect(session):
    """The clean speed, its moving / not-moving labels, and onset and offset times inside trials."""
    from .speed import clean_speed
    p = params()['movement_onset']
    t, v = clean_speed(session)
    moving = label(t, v, p['threshold'], p['min_pause_s'], p['min_move_s'])
    known = np.isfinite(v)
    switch = np.flatnonzero(np.diff(moving.astype(int))) + 1           # first sample of the new state
    switch = switch[known[switch] & known[switch - 1]]
    tr = session.trials
    row = np.searchsorted(tr.start.to_numpy(), t[switch], side='right') - 1
    switch = switch[(row >= 0) & (t[switch] < tr.end.to_numpy()[np.maximum(row, 0)])]
    up = moving[switch]
    return dict(t=t, v=v, moving=moving, onsets=t[switch[up]], offsets=t[switch[~up]])


def umap_speed(steps, session):
    """(t, v): UMAP trajectory speed (embedding distance per second) on a regular grid of the bin
    size, at the boundary between each step's two bins; NaN where there is no step."""
    dt = session.bin_ms / 1000
    tt = steps.time.to_numpy() + dt / 2
    i = np.round((tt - tt.min()) / dt).astype(int)
    t = tt.min() + np.arange(i.max() + 1) * dt
    v = np.full(len(t), np.nan)
    v[i] = steps.distance.to_numpy() / dt
    return t, v


def umap_speed_around(steps, session, onsets, window_s=3.0):
    """Mean UMAP speed around the movement onsets, and its SEM over trials (cluster-robust, as
    speed.around_jumps: onsets in one trial have overlapping windows). Also the mean in-trial UMAP speed."""
    from .speed import traces
    t, v = umap_speed(steps, session)
    offsets, M = traces(onsets, t, v, window_s)
    ok = np.isfinite(M)
    M = np.where(ok, M, 0)
    row = np.searchsorted(session.trials.start.to_numpy(), onsets, side='right') - 1
    trials, row = np.unique(row, return_inverse=True)
    S = np.zeros((len(trials), len(offsets)))                       # per trial and offset: sum of speed over its onsets
    C = np.zeros_like(S)                                            # ... and how many onsets have a speed there
    np.add.at(S, row, M)
    np.add.at(C, row, ok)
    cnt = C.sum(axis=0)
    cnt = np.where(cnt > 0, cnt, np.nan)
    mean = S.sum(axis=0) / cnt
    g = (C > 0).sum(axis=0).astype(float)
    g = np.where(g > 1, g, np.nan)
    sem = np.sqrt(g / (g - 1) * ((S - mean * C) ** 2).sum(axis=0)) / cnt
    inside = steps.in_trial.to_numpy()
    return dict(offsets=offsets, mean=mean, sem=sem, n=len(onsets), n_trials=len(trials),
                mean_speed=float(np.mean(steps.distance.to_numpy()[inside])) / (session.bin_ms / 1000))
