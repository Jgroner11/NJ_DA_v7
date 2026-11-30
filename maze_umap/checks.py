"""Sanity checks: python -m maze_umap check

The expected values come from the recorded data the v5/v6 pipelines used
(the reduced .mat files): block starts from each trial's CorrectBlock, and
trial-type counts from v5's TRIAL_TYPES.md (session 26) and v6's
export_bins.m (27, 31). v7's labels reproduced v6's trial labels exactly, trial
by trial, when these checks were written, so any failure means something
changed -- in DataJoint or in labels.py.
"""

import numpy as np

from .session import Session

EXPECTED = {
    26: {'block_starts': [1, 101, 161, 241, 321, 401], 'trial_types': [18, 37, 34, 132, 82, 68, 38, 1]},
    27: {'block_starts': [1, 81, 161, 241, 321, 401], 'trial_types': [22, 22, 21, 162, 129, 43, 31, 0]},
    31: {'block_starts': [1, 81, 161, 241, 321], 'trial_types': [18, 22, 22, 93, 74, 34, 79, 9]},
}


def run(sessions, log=print):
    failures = 0

    def check(ok, what):
        nonlocal failures
        failures += not ok
        log(f'  {"ok  " if ok else "FAIL"} {what}')

    for info in sessions:
        s = Session(info.session)
        t, b = s.trials, s.bins
        log(f'session {info.session} ({info.date})')
        exp = EXPECTED.get(info.session)
        starts = t.trial[t.block.ne(t.block.shift())].tolist()
        types = np.bincount(t.trial_type, minlength=9)[1:].tolist()
        if exp:
            check(starts == exp['block_starts'], f'block starts {starts}')
            check(types == exp['trial_types'], f'trial type counts {types}')
        check(set(t.trial_type) <= set(range(1, 9)), 'every trial has exactly one trial type')
        check((t.trial.diff().dropna() == 1).all(), 'trials are consecutive')
        check(len(b) == len(s.counts), f'bins ({len(b)}) and spike counts line up')
        check(((b.trial > 0) == b.in_trial).all(), 'every in-trial bin has a trial, and only those')
        check(b.head_x[b.in_trial].notna().mean() > 0.95, f'head position on {b.head_x[b.in_trial].notna().mean():.1%} of trial bins')
        check(np.isfinite(s.port_centres()).all(), 'all 8 port centres found')
        check((b.port_at[b.in_trial] > 0).mean() > 0.1, f'at a port on {(b.port_at[b.in_trial] > 0).mean():.1%} of trial bins')
        check((b.graph_location[b.in_trial] != '').mean() > 0.85,
              f'graph location on {(b.graph_location[b.in_trial] != "").mean():.1%} of trial bins')
        check(s.spikes().shape[0] == len(b) and np.isfinite(s.spikes()).all(), 'spikes finite and aligned')
    log('all checks passed' if not failures else f'{failures} check(s) FAILED')
    return failures == 0
