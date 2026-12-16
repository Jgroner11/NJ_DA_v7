"""Jumps: how far an embedding moves from one bin to the next.

    steps = step_table(e)                     one row per pair of consecutive fitted bins
    summary = by_group(steps, 'trial_type', threshold)

A step is only measured between bins that are next to each other in time and
both in the embedding, so masked embeddings never count a "jump" across a gap
in the selection. A jump is a step at or above the threshold (params jumps.threshold).
"""

import numpy as np
import pandas as pd


def step_table(emb):
    s = emb.session
    rows = np.flatnonzero(emb.mask)
    consecutive = np.diff(rows) == 1
    d = np.linalg.norm(np.diff(emb.points, axis=0), axis=1)
    b = s.bins.iloc[rows[:-1][consecutive]]
    out = b[['time', 'trial', 'in_trial', 'head_x', 'head_y']].copy()
    out['bin'] = rows[:-1][consecutive]
    out['distance'] = d[consecutive]
    return out.reset_index(drop=True)


def attach(steps, session, label):
    """Add a label column (per bin) to a step table."""
    steps = steps.copy()
    steps[label] = session.bins[label].to_numpy()[steps.bin]
    return steps


def by_group(steps, session, label, threshold):
    """Jumps per value of a label: count, per trial, per second (only bins inside trials)."""
    st = attach(steps[steps.in_trial], session, label)
    st['jump'] = st.distance >= threshold
    secs = session.bin_ms / 1000
    g = st.groupby(label)
    out = pd.DataFrame({
        'jumps': g.jump.sum(),
        'bins': g.size(),
        'trials': g.trial.nunique(),
    })
    out['seconds'] = out.bins * secs
    out['jumps_per_trial'] = out.jumps / out.trials
    out['jumps_per_second'] = out.jumps / out.seconds
    return out.reset_index()


# ── jump raster ──
def reward_split(session):
    """(r_bar, kept): r_bar is the mean over trials of each trial's reward time as a fraction of
    its length; kept is the trial numbers whose reward falls strictly inside the trial (the
    others cannot be warped and are left out of r_bar and the raster)."""
    t = session.trials
    ok = (t.start < t.reward_time) & (t.reward_time < t.end)
    r = (t.reward_time - t.start) / (t.end - t.start)
    return float(r[ok].mean()), t.trial[ok].to_numpy()


def block_bands(session):
    """One dict per block, in trial order: block, patch (the block's rewarded patch) and
    y0 / y1, the band of trial rows it covers. Bands meet halfway between the last trial of
    one block and the first of the next, so a gap in the trial numbers is never left blank.
    explore: the block's first exploration trial (first_explorations), or None."""
    t = session.trials
    first = t[t.block.ne(t.block.shift())]
    y = np.r_[first.trial.to_numpy() - 0.5, t.trial.iloc[-1] + 0.5]
    explore = first_explorations(session)
    return [dict(block=int(b), patch=int(p), y0=float(y[k]), y1=float(y[k + 1]), explore=explore.get(int(b)))
            for k, (b, p) in enumerate(zip(first.block, first.block_patch))]


def first_explorations(session):
    """For each block, the first exploration trial after its first rewarded correct one:
    the first trial after the block's first correct_rewarded trial that ends outside
    the block's rewarded patch (~correct; a return to the previous block's patch counts).
    Returns {block: trial}; a block with no rewarded correct trial, or no exploration
    after it, is left out."""
    out = {}
    for b, g in session.trials.groupby('block', sort=True):
        hit = np.flatnonzero(g.correct_rewarded.to_numpy())
        if not len(hit):
            continue
        after = g.iloc[hit[0] + 1:]
        off = after[~after.correct]
        if len(off):
            out[int(b)] = int(off.trial.iloc[0])
    return out


def raster(steps, session, floor):
    """Every in-trial step at or above `floor`, on a two-part warped time axis.

    r_bar (reward_split) splits 0-1 in two. Each trial's start -> reward is mapped linearly
    onto 0 -> r_bar and its reward -> end onto r_bar -> 1, so every trial's reward lands
    at r_bar:
        before the reward  x = r_bar * (t - start) / (reward - start)
        after the reward   x = r_bar + (1 - r_bar) * (t - reward) / (end - reward)
    A step is placed at its first bin. Returns (jumps: trial, x, distance, time (session s, the step's first bin), bin (that
    bin's row; the step runs to bin + 1); r_bar; n_dropped),
    n_dropped being the trials left out because their reward is not strictly inside them.
    """
    t = session.trials.set_index('trial')
    r_bar, kept = reward_split(session)
    st = steps[steps.in_trial & steps.trial.isin(kept) & (steps.distance >= floor)]
    time = st.time.to_numpy()
    start = t.start.reindex(st.trial).to_numpy()
    reward = t.reward_time.reindex(st.trial).to_numpy()
    end = t.end.reindex(st.trial).to_numpy()
    x = np.where(time < reward,
                 r_bar * (time - start) / (reward - start),
                 r_bar + (1 - r_bar) * (time - reward) / (end - reward))
    jumps = pd.DataFrame({'trial': st.trial.to_numpy(), 'x': x, 'distance': st.distance.to_numpy(), 'time': time,
                          'bin': st.bin.to_numpy()})
    jumps = jumps[(jumps.x >= 0) & (jumps.x <= 1)].reset_index(drop=True)
    return jumps, r_bar, len(t) - len(kept)


# ── jumps per label value at any threshold ──
def group_distances(steps, session, label, threshold, floor_q=90):
    """What by_group needs to be recounted at any threshold, for a page with a slider:
    floor (the smaller of the floor_q-th percentile of in-trial step distances and threshold),
    and per label value: trials, seconds and the distances of its in-trial steps at or above
    floor, largest first. Values 0 / '' (unlabelled) are left out, as in the bar charts."""
    st = attach(steps[steps.in_trial], session, label)
    floor = float(min(np.percentile(st.distance, floor_q), threshold))
    secs = session.bin_ms / 1000
    out = {}
    for v, g in st.groupby(label):
        if v in (0, '', False):
            continue
        d = np.sort(g.distance.to_numpy()[g.distance.to_numpy() >= floor])[::-1]
        out[v] = dict(trials=int(g.trial.nunique()), seconds=float(len(g) * secs), distances=d)
    return floor, out
