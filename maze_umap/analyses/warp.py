"""Time warping: each trial's trajectory resampled onto a fixed number of bins, split at the reward.

    trials, warped, pre_bins = warp_trials(session, emb, n_bins)
    means = group_means(session, trials, warped, 'trial_type')

Each trial runs from its start to its reward time ("the lick") and from there to
its end. The two sections get their own share of the bins, in proportion to the
average trial: pre_bins = n_bins * mean(lick - start) / mean(end - start). Each
section's fitted points are interpolated at evenly spaced times (v5 warp.py).
A trial whose reward does not fall strictly inside it, or with fewer than two
fitted bins on either side, is left out.
"""

import numpy as np


def warp_trials(session, emb, n_bins):
    b, t = session.bins, session.trials
    on = emb.on_bins()
    lick = (t.reward_time - t.start).to_numpy()
    length = t.duration.to_numpy()
    pre_bins = int(round(n_bins * np.nanmean(lick / length)))
    numbers, warped = [], []
    times = b.time.to_numpy()
    for row, (trial, start, rt, end) in enumerate(zip(t.trial, t.start, t.reward_time, t.end)):
        if not start < rt < end:
            continue
        sel = (b.trial.to_numpy() == trial) & np.isfinite(on).all(axis=1)
        tt, pts = times[sel], on[sel]
        pre, post = tt < rt, tt >= rt
        if pre.sum() < 2 or post.sum() < 2:
            continue
        a = np.linspace(tt[pre][0], rt, pre_bins, endpoint=False)
        z = np.linspace(rt, tt[post][-1], n_bins - pre_bins)
        warped.append(np.column_stack([np.interp(np.r_[a, z], tt, pts[:, k]) for k in range(pts.shape[1])]))
        numbers.append(trial)
    return np.array(numbers), np.array(warped), pre_bins


def group_means(session, trials, warped, label):
    """{code: (mean warped trajectory, n trials)} for each value of a trial label."""
    values = session.trials.set_index('trial')[label].reindex(trials).to_numpy()
    return {v: (warped[values == v].mean(axis=0), int((values == v).sum())) for v in np.unique(values) if v not in (0, False)}
