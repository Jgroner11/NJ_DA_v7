"""Head speed, and the mean speed around jumps.

    t, v = head_speed(session)                          speed on a regular grid, pixels per second
    t, v = clean_speed(session)                         the same with glitches removed and gaps up to 1 s bridged
    r = around_jumps(steps, session, t, v)              mean speed around jumps, at every threshold
    r = umap_by_head_speed(steps, session, edges)       mean UMAP speed in each head-speed bin, SEM over trials

Speed comes from the headstage tracking (40 fps), not from the bins, so it is the
same for every bin size: frames under tracking.min_likelihood are dropped, x and y
are put on a regular grid (frames more than max_gap_s apart are not joined), smoothed
with a Gaussian of sigma_s, and differentiated. clean_speed also drops glitches (frames that jump
more than glitch_px from their neighbours) and bridges gaps up to params speed.clean.max_gap_s.
"""

import numpy as np

from ..config import params


def _smooth(x, sigma):
    """Gaussian smoothing (sigma in samples) that leaves NaNs out instead of spreading them."""
    if sigma <= 0:
        return x
    half = int(np.ceil(4 * sigma))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    ok = np.isfinite(x)
    num = np.convolve(np.where(ok, x, 0), k, mode='same')
    den = np.convolve(ok.astype(float), k, mode='same')
    out = num / np.where(den > 0, den, np.nan)
    return np.where(ok, out, np.nan)


def head_speed(session, dt=0.025, sigma_s=0.1, max_gap_s=0.25):
    """(times, speed): headstage speed in pixels per second every dt seconds through the session."""
    return _track(session, dt, sigma_s, max_gap_s)


def clean_speed(session, dt=0.025, sigma_s=0.1):
    """(times, speed): head_speed with tracking glitches removed and longer gaps bridged
    (params speed.clean: max_gap_s, glitch_px, glitch_window)."""
    c = params()['speed']['clean']
    return _track(session, dt, sigma_s, c['max_gap_s'], c['glitch_px'], c['glitch_window'])


def _track(session, dt, sigma_s, max_gap_s, glitch_px=None, glitch_window=9):
    """(t, speed) on a grid every dt: frames under tracking.min_likelihood dropped (and, given
    glitch_px, glitches), x and y interpolated across gaps up to max_gap_s (longer gaps left NaN),
    smoothed with a Gaussian of sigma_s, and differentiated."""
    ft, x, y, L = _frames(session)
    good = L >= params()['tracking']['min_likelihood']
    if glitch_px is not None:
        good &= ~glitches(x, y, good, glitch_window, glitch_px)
    ft, x, y = ft[good], x[good], y[good]
    t = np.arange(ft[0], ft[-1], dt)
    i = np.clip(np.searchsorted(ft, t), 1, len(ft) - 1)
    near = np.minimum(np.abs(ft[i] - t), np.abs(ft[i - 1] - t))
    gap = ft[i] - ft[i - 1]
    keep = (near <= max_gap_s) & (gap <= max_gap_s)
    gx = np.where(keep, np.interp(t, ft, x), np.nan)
    gy = np.where(keep, np.interp(t, ft, y), np.nan)
    gx, gy = _smooth(gx, sigma_s / dt), _smooth(gy, sigma_s / dt)
    v = np.hypot(np.gradient(gx), np.gradient(gy)) / dt
    return t, v


def _frames(session):
    """Headstage frames in time order: (times, x, y, likelihood), every frame kept."""
    p = session.pose[session.pose.bodypart_name == 'headstage']
    p = p[p.trial.isin(session.trials.trial)]
    ft = session.frame_times(p)
    ok = np.isfinite(ft)
    order = np.argsort(ft[ok])
    return (ft[ok][order], p.traj_x.to_numpy()[ok][order], p.traj_y.to_numpy()[ok][order],
            p.traj_likelihood.to_numpy()[ok][order])


def glitches(x, y, use, window=9, max_px=15.0):
    """Frames (among `use`) that jump away from their neighbours: further than max_px from the median
    position of the `window` usable frames around them. A straight or gently curving path, however
    fast, stays close to its running median, so only brief jumps to a wrong spot are caught."""
    from numpy.lib.stride_tricks import sliding_window_view
    idx = np.flatnonzero(use)
    half = window // 2
    pad = lambda a: np.r_[np.full(half, np.nan), a, np.full(half, np.nan)]
    mx = np.nanmedian(sliding_window_view(pad(x[idx]), window), axis=1)
    my = np.nanmedian(sliding_window_view(pad(y[idx]), window), axis=1)
    out = np.zeros(len(x), bool)
    out[idx] = np.hypot(x[idx] - mx, y[idx] - my) > max_px
    return out


def traces(times, t, v, window_s):
    """Speed from -window_s to +window_s around each time: (offsets, array of len(times) x len(offsets)), NaN off the grid."""
    dt = t[1] - t[0]
    k = int(round(window_s / dt))
    offsets = np.arange(-k, k + 1) * dt
    idx = np.round((np.asarray(times)[:, None] + offsets[None, :] - t[0]) / dt).astype(int)
    inside = (idx >= 0) & (idx < len(t))
    return offsets, np.where(inside, v[np.clip(idx, 0, len(t) - 1)], np.nan)


# Every session's curves are kept at these thresholds, so the same raw value means the same
# thing in every session and the all-sessions page can average them.
THRESHOLDS = np.geomspace(0.05, 50, 121)


def umap_by_head_speed(steps, session, edges, min_trials=10, samples=5):
    """Mean UMAP speed (embedding distance / bin length) of the in-trial steps in each head-speed bin
    (edges, pixels/s), and its SEM over trials.

    A step runs from its first bin's centre to the next one's; its head speed is the mean clean speed
    (clean_speed) at `samples` evenly spaced times across that interval (linear interpolation), and the
    step is left out if any of them is missing or it is past the last edge. The SEM is cluster-robust with
    trials as the units (as around_jumps): with y the UMAP speeds in a bin, m their mean, N their number
    and G the trials they come from, SEM = sqrt(G / (G - 1) * sum over trials of (sum of the trial's (y - m))^2) / N.
    Bins with points from fewer than min_trials trials are NaN (n is still counted).
    """
    import pandas as pd
    dt = session.bin_ms / 1000
    st = steps[steps.in_trial]
    th, vh = clean_speed(session)
    at = st.time.to_numpy()[:, None] + np.linspace(0, dt, samples)[None, :]
    x = np.interp(at, th, vh, left=np.nan, right=np.nan)
    x = np.where(np.isnan(x).any(axis=1), np.nan, x.mean(axis=1))
    y = st.distance.to_numpy() / dt
    k = np.digitize(x, edges) - 1                                    # bin index; -1 below, len(edges)-1 past the end
    keep = np.isfinite(x) & (k >= 0) & (k < len(edges) - 1)
    d = pd.DataFrame(dict(k=k[keep], trial=st.trial.to_numpy()[keep], y=y[keep]))
    nb = len(edges) - 1
    n = np.bincount(d.k, minlength=nb)
    mean = np.bincount(d.k, weights=d.y, minlength=nb) / np.where(n > 0, n, np.nan)
    per = d.groupby(['k', 'trial']).y.agg(['sum', 'size']).reset_index()     # per bin and trial: sum of y, count
    per['dev'] = per['sum'] - per['size'] * mean[per.k]
    g = np.bincount(per.k, minlength=nb).astype(float)                       # trials in each bin
    ss = np.bincount(per.k, weights=per.dev ** 2, minlength=nb)
    with np.errstate(invalid='ignore', divide='ignore'):
        sem = np.sqrt(g / (g - 1) * ss) / n
    bad = g < max(min_trials, 2)
    mean[bad] = np.nan
    sem[bad] = np.nan
    return dict(edges=np.asarray(edges, float), centres=(np.asarray(edges[:-1]) + np.asarray(edges[1:])) / 2,
                mean=mean, sem=sem, n=n, n_trials=g.astype(int))


def mean_speed(session, t, v):
    """Mean head speed (pixels/s) over the grid times inside trials."""
    tr = session.trials
    row = np.searchsorted(tr.start.to_numpy(), t, side='right') - 1
    inside = (row >= 0) & (t < tr.end.to_numpy()[np.maximum(row, 0)])
    return float(np.nanmean(v[inside]))


def around_jumps(steps, session, t, v, window_s=3.0, min_jumps=10, floor_q=90):
    """Mean over in-trial jumps of the speed around them, and its SEM over trials, at each of THRESHOLDS.

    The SEM takes trials, not jumps, as the independent units (cluster-robust): jumps in the same
    trial have overlapping windows. With s the speed around a jump, m the mean over all N jumps and G trials,
    SEM = sqrt(G / (G - 1) * sum over trials of (sum over the trial's jumps of (s - m))^2) / N.

    A jump's time is the boundary between its two bins. Rows for thresholds under the
    floor_q-th percentile of in-trial step distances, or leaving fewer than min_jumps
    jumps, are NaN (n is still counted). Also returns the session's mean in-trial speed.
    """
    st = steps[steps.in_trial]
    half_bin = session.bin_ms / 2000
    floor = float(np.percentile(st.distance, floor_q))
    big = st[st.distance >= floor].sort_values('distance', ascending=False)
    d = big.distance.to_numpy()
    offsets, M = traces(big.time.to_numpy() + half_bin, t, v, window_s)
    ok = np.isfinite(M)
    M = np.where(ok, M, 0)
    trials, row = np.unique(big.trial.to_numpy(), return_inverse=True)
    S = np.zeros((len(trials), len(offsets)))                       # per trial and offset: sum of speed over its jumps
    C = np.zeros_like(S)                                            # ... and how many jumps have a speed there
    mean = np.full((len(THRESHOLDS), len(offsets)), np.nan)
    sem = mean.copy()
    n = np.array([int(np.sum(st.distance.to_numpy() >= th)) for th in THRESHOLDS])
    n_trials = np.zeros(len(THRESHOLDS), int)                       # trials with a jump (0 in the NaN rows)
    done = 0
    for i in range(len(THRESHOLDS) - 1, -1, -1):                    # high to low, so each jump is added once
        th = THRESHOLDS[i]
        k = int(np.sum(d >= th))
        if th < floor or k < min_jumps:
            continue
        np.add.at(S, row[done:k], M[done:k])
        np.add.at(C, row[done:k], ok[done:k])
        done = k
        cnt = C.sum(axis=0)
        cnt = np.where(cnt > 0, cnt, np.nan)
        m = S.sum(axis=0) / cnt
        g = (C > 0).sum(axis=0).astype(float)                       # trials with a speed at this offset
        g = np.where(g > 1, g, np.nan)
        mean[i] = m
        sem[i] = np.sqrt(g / (g - 1) * ((S - m * C) ** 2).sum(axis=0)) / cnt
        n_trials[i] = len(np.unique(row[:k]))
    return dict(offsets=offsets, thresholds=THRESHOLDS, mean=mean, sem=sem, n=n, n_trials=n_trials, mean_speed=mean_speed(session, t, v))
