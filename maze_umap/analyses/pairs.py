"""Trial pairs: each trial's path resampled by distance travelled, and pairwise distances.

    coords = coordinates(session, 'full')     # (n_bins, d): an embedding's points, or 'maze' head position
    trials, paths = trial_paths(session, coords, n_points)
    D = distance_matrix(paths)                # mean distance between corresponding points

A trial's path runs through its bins in time order; bins with no coordinate
(not in the embedding, or no head position) are dropped, so the path crosses
them in a straight line. Its length is the summed step between consecutive
bins, cut into n_points - 1 equal lengths, each coordinate interpolated there
(as v5 trial_pairs.py).
"""

import numpy as np
import pandas as pd

from ..embed import embed


def coordinates(session, source, **embed_kwargs):
    """Per-bin coordinates: 'maze' (head x, y in pixels) or an embedding name (its fitted points)."""
    if source == 'maze':
        return session.bins[['head_x', 'head_y']].to_numpy(float)
    return embed(session, source, **embed_kwargs).on_bins()


def trial_paths(session, coords, n_points):
    b = session.bins
    numbers, paths = [], []
    for trial, rows in b.groupby('trial').indices.items():
        if trial == 0:
            continue
        xy = coords[rows]
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy) < 2:
            continue
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        cum = np.r_[0, np.cumsum(step)]
        if cum[-1] == 0:
            continue
        at = np.linspace(0, cum[-1], n_points)
        paths.append(np.column_stack([np.interp(at, cum, xy[:, k]) for k in range(xy.shape[1])]))
        numbers.append(trial)
    return np.array(numbers), np.array(paths)


def distance_matrix(paths):
    """(n, n) mean Euclidean distance between the trials' corresponding resampled points."""
    n = len(paths)
    D = np.zeros((n, n))
    for i in range(n):
        D[i] = np.linalg.norm(paths - paths[i], axis=2).mean(axis=1)
    return D


def rank_disagreement(trials, D_a, D_b, top=50):
    """Pairs whose closeness ranks differ most between two distance matrices (e.g. embedding vs maze)."""
    iu = np.triu_indices(len(trials), 1)
    a, b = D_a[iu], D_b[iu]
    ra = a.argsort().argsort() / len(a)
    rb = b.argsort().argsort() / len(b)
    df = pd.DataFrame({'trial_1': trials[iu[0]], 'trial_2': trials[iu[1]], 'distance_a': a, 'distance_b': b,
                       'rank_a': ra, 'rank_b': rb, 'rank_difference': ra - rb})
    order = df.rank_difference.abs().sort_values(ascending=False).index
    return df.loc[order].head(top).reset_index(drop=True)


CATEGORIES = ['same start only', 'same end only', 'same route', 'neither']


def port_categories(session, trials, D):
    """Every pair of trials (i < j) with its distance and one of CATEGORIES.

    A trial's end port is its labelled port; its start port is the previous
    trial's port. Trials without a previous trial (trial 1, or after a gap in
    the numbering) have no start port and are left out.
    """
    port = session.trials.set_index('trial').port
    end = port.reindex(trials).to_numpy()
    start = port.reindex(trials - 1).to_numpy()
    ok = ~np.isnan(start) & ~np.isnan(end)
    t, s, e, D = trials[ok], start[ok].astype(int), end[ok].astype(int), D[np.ix_(ok, ok)]
    i, j = np.triu_indices(len(t), 1)
    same_s, same_e = s[i] == s[j], e[i] == e[j]
    category = np.select([same_s & ~same_e, same_e & ~same_s, same_s & same_e], CATEGORIES[:3], CATEGORIES[3])
    return pd.DataFrame({'trial_1': t[i], 'trial_2': t[j], 'start_1': s[i], 'start_2': s[j],
                         'end_1': e[i], 'end_2': e[j], 'distance': D[i, j], 'category': category})
