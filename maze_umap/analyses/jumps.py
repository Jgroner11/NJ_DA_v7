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
