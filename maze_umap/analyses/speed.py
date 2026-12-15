"""Head speed, and the mean speed around jumps.

    t, v = head_speed(session)                          speed on a regular grid, pixels per second
    r = around_jumps(steps, session, t, v)              mean speed around jumps, at every threshold

Speed comes from the headstage tracking (40 fps), not from the bins, so it is the
same for every bin size: frames under tracking.min_likelihood are dropped, x and y
are put on a regular grid (frames more than max_gap_s apart are not joined), smoothed
with a Gaussian of sigma_s, and differentiated.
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
    p = session.pose[session.pose.bodypart_name == 'headstage']
    p = p[p.trial.isin(session.trials.trial)]
    ft = session.frame_times(p)
    good = (p.traj_likelihood.to_numpy() >= params()['tracking']['min_likelihood']) & np.isfinite(ft)
    order = np.argsort(ft[good])
    ft, x, y = ft[good][order], p.traj_x.to_numpy()[good][order], p.traj_y.to_numpy()[good][order]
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


def mean_speed(session, t, v):
    """Mean head speed (pixels/s) over the grid times inside trials."""
    tr = session.trials
    row = np.searchsorted(tr.start.to_numpy(), t, side='right') - 1
    inside = (row >= 0) & (t < tr.end.to_numpy()[np.maximum(row, 0)])
    return float(np.nanmean(v[inside]))


def around_jumps(steps, session, t, v, window_s=3.0, min_jumps=10, floor_q=90):
    """Mean and SEM of speed around in-trial jumps, at each of THRESHOLDS.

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
    s1 = np.cumsum(np.where(ok, M, 0), axis=0)                      # row n-1: sums over the n largest jumps
    s2 = np.cumsum(np.where(ok, M ** 2, 0), axis=0)
    c = np.cumsum(ok, axis=0)
    mean = np.full((len(THRESHOLDS), len(offsets)), np.nan)
    sem = mean.copy()
    n = np.array([int(np.sum(st.distance.to_numpy() >= th)) for th in THRESHOLDS])
    for i, th in enumerate(THRESHOLDS):
        k = int(np.sum(d >= th))
        if th < floor or k < min_jumps:
            continue
        cnt = c[k - 1].astype(float)
        m = s1[k - 1] / np.where(cnt > 0, cnt, np.nan)
        var = s2[k - 1] / np.where(cnt > 0, cnt, np.nan) - m ** 2
        mean[i] = m
        sem[i] = np.sqrt(np.maximum(var, 0) * cnt / np.maximum(cnt - 1, 1)) / np.sqrt(np.maximum(cnt, 1))
    return dict(offsets=offsets, thresholds=THRESHOLDS, mean=mean, sem=sem, n=n, mean_speed=mean_speed(session, t, v))
