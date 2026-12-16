"""Every labeling, defined once. See registry.py for how labels are declared.

Trial labels take (t, s): the trials table so far and the Session. Bin labels
take (b, t, s): the bins table so far, the finished trials table and the
Session. `python -m maze_umap list labels` prints them all with their descriptions.

Definitions follow v5 (TRIAL_TYPES.md, embedding_and_labels.m) and v6
(export_bins.m); LABELINGS.md lists where each one was used.
"""

import numpy as np
import pandas as pd

from .config import params
from .registry import bin_label, trial_label

PORT_COLOURS = params()['port_colors']


def _mean_colour(*colours):
    rgb = np.mean([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in colours], axis=0)
    return '#' + ''.join(f'{round(v):02X}' for v in rgb)


def _tint(colour, amount=0.5):
    rgb = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(v + (255 - v) * amount):02X}' for v in rgb)


PATCH_COLOURS = [_mean_colour(*PORT_COLOURS[i:i + 2]) for i in range(0, 8, 2)]
PORTS = {p: f'port {p}' for p in range(1, 9)}
PATCHES = {p: f'patch {p}' for p in range(1, 5)}


def previous_is_consecutive(t):
    """True where the previous row is the session's real previous trial."""
    return np.r_[False, np.diff(t.trial.values) == 1]


# ── building blocks ──────────────────────────────────────────────────────────

@trial_label('category', names=PATCHES, colours=PATCH_COLOURS)
def patch(t, s):
    """The patch of the port the trial ended at: ports 1-2 are patch 1, ..., 7-8 patch 4."""
    return np.ceil(t.port / 2).astype(int)


@trial_label('bool')
def rewarded(t, s):
    """Reward longer than params behaviour.reward_threshold_s."""
    return t.reward_size > params()['behaviour']['reward_threshold_s']


@trial_label('continuous', fill=np.nan)
def reward_ms(t, s):
    """Reward size in whole milliseconds (0 when unrewarded)."""
    return np.where(t.rewarded, np.round(t.reward_size * 1000), 0).astype(int)


def assign_blocks(t, cycle, block_length, grid_tolerance):
    """Row index where each block starts, and the pair of each block.

    DataJoint's mazeBPOD.Block holds the session's cycle of rewarded pairs but
    not which trials belong to each block, so the switches are placed from the
    rewards. For a switch from pair A to the next pair B in the cycle, a
    boundary b is scored by its mismatched rewards: rewards at B before b, plus
    rewards at A in the block_length trials from b. A few rewards at A do come
    just after a real switch (1-4 per switch in these sessions), so a perfect
    score is not required:

    - the task switches every block_length trials, so the next trial numbered
      block_length * k + 1 is taken if its score is within grid_tolerance of
      the best;
    - otherwise (e.g. a first block that ran longer) the boundary is the start
      of the first run of boundaries within 1 of the best score -- just after
      the last steady reward at A. If that run reaches the end of the session,
      there is no further switch.

    Checked against the recorded blocks of all three sessions (python -m maze_umap check).
    """
    port, trial, rew = t.port.values, t.trial.values, t.rewarded.values
    n = len(t)
    starts, k = [0], 0
    while True:
        old, new = set(cycle[k % len(cycle)]), set(cycle[(k + 1) % len(cycle)])
        s0 = starts[-1]
        at_new = rew & np.isin(port, list(new - old))
        at_old = rew & np.isin(port, list(old - new))
        candidates = np.arange(s0 + 1, n + 1)
        new_cum = np.r_[0, np.cumsum(at_new)]
        old_cum = np.r_[0, np.cumsum(at_old)]
        errors = (new_cum[candidates] - new_cum[s0]) \
            + (old_cum[np.minimum(candidates + block_length, n)] - old_cum[candidates])
        grid = [b for b in candidates if b < n and (trial[b] - 1) % block_length == 0]
        if grid and errors[grid[0] - s0 - 1] <= errors.min() + grid_tolerance:
            b = grid[0]
        else:
            near = candidates[errors <= errors.min() + 1]
            breaks = np.flatnonzero(np.diff(near) > 1)
            run = near[:breaks[0] + 1] if len(breaks) else near
            if run[-1] == n:
                break
            b = run[0]
        starts.append(b)
        k += 1
    pairs = [cycle[i % len(cycle)] for i in range(len(starts))]
    return starts, pairs


@trial_label('category')
def block(t, s):
    """Block number (1, 2, ...): a run of trials with the same rewarded pair. See assign_blocks."""
    cycle = (s.blocks.groupby('block_id').port_number.apply(lambda p: tuple(sorted(p))).sort_index().tolist())
    beh = params()['behaviour']
    starts, pairs = assign_blocks(t, cycle, beh['block_length'], beh['block_grid_tolerance'])
    out = np.zeros(len(t), int)
    for i, st in enumerate(starts):
        out[st:] = i + 1
    t.attrs['block_pairs'] = {i + 1: p for i, p in enumerate(pairs)}
    return out


@trial_label('continuous', fill=np.nan)
def block_pair(t, s):
    """The block's rewarded pair spelled as two digits, e.g. 56 for ports 5 and 6."""
    pairs = t.attrs['block_pairs']
    return np.array([10 * pairs[b][0] + pairs[b][1] for b in t.block])


@trial_label('category', names=PATCHES, colours=PATCH_COLOURS)
def block_patch(t, s):
    """The block's rewarded patch."""
    return np.ceil((t.block_pair // 10) / 2).astype(int)


@trial_label('bool')
def correct(t, s):
    """The trial's port is one of its block's rewarded pair."""
    return (t.port == t.block_pair // 10) | (t.port == t.block_pair % 10)


@trial_label('bool')
def correct_rewarded(t, s):
    """Correct and rewarded."""
    return t.correct & t.rewarded


@trial_label('continuous', fill=np.nan)
def correct_rewarded_before(t, s):
    """Correct rewarded trials earlier in the same block."""
    cr = t.correct_rewarded.astype(int)
    return cr.groupby(t.block).cumsum() - cr


@trial_label('bool')
def post(t, s):
    """After the block's patch was discovered (identified): every trial after its third correct rewarded one."""
    return t.correct_rewarded_before >= params()['behaviour']['discovery_rewards']


@trial_label('category', names=PATCHES, colours=PATCH_COLOURS)
def prev_block_patch(t, s):
    """The previous block's rewarded patch (0 in block 1)."""
    first = t.block.ne(t.block.shift())
    prev = t.block_patch.shift().where(first)
    return prev.ffill().fillna(0).where(t.block > 1, 0).astype(int)


@trial_label('bool')
def perseveration(t, s):
    """Pre-discovery trial at the previous block's patch (never the current block's own)."""
    return ~t.post & (t.patch == t.prev_block_patch) & (t.patch != t.block_patch)


@trial_label('bool')
def large_reward(t, s):
    """Rewarded with the larger of the session's two sizes on correct rewarded trials."""
    sizes = sorted(set(t.reward_ms[t.correct_rewarded]))
    return t.rewarded & (t.reward_ms == sizes[-1])


# ── trial-level categories ───────────────────────────────────────────────────

TRIAL_TYPES = {1: 'pre rewarded', 2: 'pre perseveration', 3: 'pre exploration',
               4: 'post correct rewarded large', 5: 'post correct rewarded small',
               6: 'post omission', 7: 'post exploration', 8: 'post wrong rewarded'}


@trial_label('category', names=TRIAL_TYPES,
             colours=['#A6CC5C', '#8C564B', '#D4B44A', '#E07A1F', '#2A7FA8', '#5B5A57', '#E6A1C0', '#B8336A'])
def trial_type(t, s):
    """v5's unified 8 trial types (TRIAL_TYPES.md)."""
    pre, rew, cor, big = ~t.post, t.rewarded, t.correct, t.large_reward
    at_prev = (t.patch == t.prev_block_patch) & (t.patch != t.block_patch)
    masks = [pre & rew, pre & ~rew & at_prev, pre & ~rew & ~at_prev,
             t.post & cor & rew & big, t.post & cor & rew & ~big,
             t.post & cor & ~rew, t.post & ~cor & ~rew, t.post & ~cor & rew]
    stacked = np.column_stack(masks)
    assert (stacked.sum(1) == 1).all(), 'a trial matches no trial type, or more than one'
    return stacked.argmax(1) + 1


@trial_label('category', names={1: 'rewarded 30 ms', 2: 'rewarded 15 ms',
                                3: 'unrewarded after 15 ms at same port', 4: 'other unrewarded'},
             colours=['#1B7837', '#A6DBA0', '#F28E2B', '#C2A5CF'])
def reward_cycle(t, s):
    """Reward and depletion: 30 ms, 15 ms, unrewarded right after a 15 ms trial at the same port, other unrewarded."""
    prev15 = previous_is_consecutive(t) & np.r_[False, (t.rewarded & (t.reward_ms == 15)).values[:-1]] \
        & np.r_[False, t.port.values[1:] == t.port.values[:-1]]
    return np.select([t.rewarded & (t.reward_ms == 30), t.rewarded & (t.reward_ms == 15), prev15], [1, 2, 3], 4)


@trial_label('category', names={1: 'rewarded, correct patch', 2: 'unrewarded, correct patch',
                                3: 'rewarded, incorrect patch', 4: 'unrewarded, incorrect patch'},
             colours=['#1B7837', '#A6DBA0', '#762A83', '#C2A5CF'])
def correctness(t, s):
    """Correct x rewarded."""
    return 2 * (~t.correct).astype(int) + 2 - t.rewarded.astype(int)


@trial_label('category', names={1: 'pre discovery', 2: 'perseveration', 3: 'post discovery, correct patch',
                                4: 'post discovery exploration, with return'},
             colours=['#F28E2B', '#FDC48A', '#33A02C', '#7B3294'])
def valuable_patch(t, s):
    """Pre, perseveration, post at the correct patch, post elsewhere with a later return to it (0: post, never returns)."""
    returns_later = np.zeros(len(t), bool)
    cor, blk = t.correct.values, t.block.values
    for i in range(len(t) - 2, -1, -1):
        returns_later[i] = blk[i + 1] == blk[i] and (cor[i + 1] or returns_later[i + 1])
    return np.select([~t.post & ~t.perseveration, t.perseveration, t.post & t.correct,
                      t.post & ~t.correct & returns_later], [1, 2, 3, 4], 0)


@trial_label('category', names={**{p: f'patch {p}, post discovery' for p in range(1, 5)},
                                **{4 + p: f'patch {p}, perseveration' for p in range(1, 5)}},
             colours=PATCH_COLOURS + [_tint(c) for c in PATCH_COLOURS])
def specific_valuable_patch(t, s):
    """Post-discovery trials by their block's patch; perseveration by the previous block's patch (lighter)."""
    return np.select([t.post, t.perseveration], [t.block_patch, 4 + t.prev_block_patch], 0)


@trial_label('category', names={**{p: f'patch {p}, post discovery, correct' for p in range(1, 5)},
                                **{4 + p: f'patch {p}, post exploration, with return' for p in range(1, 5)}},
             colours=PATCH_COLOURS + [_tint(c) for c in PATCH_COLOURS])
def specific_valuable_patch_post(t, s):
    """Post-discovery only: correct trials by block patch, exploration-with-return by block patch (lighter)."""
    return np.select([t.valuable_patch == 3, t.valuable_patch == 4], [t.block_patch, 4 + t.block_patch], 0)


@trial_label('category', names={1: 'unrewarded -> 30 ms', 2: 'unrewarded -> 15 ms', 3: '15 ms -> 30 ms',
                                4: '30 ms -> unrewarded', 5: '15 ms -> unrewarded', 6: '30 ms -> 15 ms'},
             colours=['#1B7837', '#5AAE61', '#A6DBA0', '#762A83', '#F28E2B', '#C2A5CF'])
def reward_transition(t, s):
    """How the reward changed from the previous trial's (0: unchanged, first trial, or after a gap)."""
    outcome = np.select([t.rewarded & (t.reward_ms == 30), t.rewarded & (t.reward_ms == 15)], [0, 1], 2)
    code = np.array([[0, 6, 4], [3, 0, 5], [1, 2, 0]])      # code[previous, current]
    out = np.zeros(len(t), int)
    ok = previous_is_consecutive(t)
    out[ok] = code[outcome[np.flatnonzero(ok) - 1], outcome[ok]]
    return out


@trial_label('category', names={1: 'alternation', 2: 'depletion'}, colours=['#E07A1F', '#2A7FA8'])
def alternation_depletion(t, s):
    """This and the previous row both correct rewarded in the same block: switched port (1) or same port (2)."""
    eligible = t.correct_rewarded.values
    paired = np.r_[False, eligible[1:] & eligible[:-1] & (t.block.values[1:] == t.block.values[:-1])]
    same = np.r_[False, t.port.values[1:] == t.port.values[:-1]]
    return np.select([paired & ~same, paired & same], [1, 2], 0)


@trial_label('continuous', scale='Viridis', fill=0)
def trials_since_discovery(t, s):
    """A post trial's place among its block's post trials (1 = first); 0 before discovery."""
    p = t.post.astype(int)
    return p.groupby(t.block).cumsum().where(t.post, 0).astype(int)


@trial_label('continuous', fill=np.nan)
def reward_time(t, s):
    """Session seconds of the trial's reward (when it came, or would have)."""
    return t.start + t.reward_in_trial


@trial_label('continuous', fill=np.nan)
def end(t, s):
    """Session seconds of the trial's end."""
    return t.start + t.duration


# ── bin labels ───────────────────────────────────────────────────────────────

@bin_label('continuous', scale='Viridis')
def session_minutes(b, t, s):
    """Minutes into the session."""
    return b.time / 60


@bin_label('continuous', scale='mrybm', range=(-3, 3))
def time_to_nearest_reward(b, t, s):
    """Signed seconds to the nearest rewarded trial's reward, in any block: negative before, positive after."""
    rt = np.sort(t.reward_time[t.rewarded].values)
    i = np.searchsorted(rt, b.time.values)
    nxt = np.where(i < len(rt), rt[np.minimum(i, len(rt) - 1)] - b.time.values, np.inf)
    prv = np.where(i > 0, b.time.values - rt[np.maximum(i - 1, 0)], np.inf)
    out = np.where(nxt <= prv, -nxt, prv)
    return np.where(np.isfinite(out), out, np.nan)


@bin_label('continuous', scale='mrybm', range=(-3, 3))
def time_to_trial_reward(b, t, s):
    """Seconds from the bin to its own trial's reward time (negative before), NaN between trials."""
    return b.time - b.reward_time


@bin_label('continuous')
def head_x(b, t, s):
    """Headstage x (pixels), interpolated through frames above min_likelihood; NaN between trials."""
    return s.head_position()[0]


@bin_label('continuous')
def head_y(b, t, s):
    """Headstage y (pixels), as head_x."""
    return s.head_position()[1]


@bin_label('category', names=PORTS, colours=PORT_COLOURS)
def port_at(b, t, s):
    """The port the mouse is at: within port_threshold_px of a port centre (centres from head position at reward)."""
    centres = s.port_centres()
    xy = np.column_stack([b.head_x, b.head_y])
    d = np.linalg.norm(xy[:, None, :] - centres[None, :, :], axis=2)
    nearest = np.nanargmin(np.where(np.isnan(d), np.inf, d), axis=1)
    dist = d[np.arange(len(d)), nearest]
    return np.where(dist < params()['tracking']['port_threshold_px'], nearest + 1, 0)


@bin_label('category', names=PATCHES, colours=PATCH_COLOURS)
def port_patch_at(b, t, s):
    """The patch of the port the mouse is at (0 when at no port)."""
    return np.ceil(b.port_at / 2).astype(int)


@bin_label('bool')
def at_trial_port(b, t, s):
    """The mouse is at its own trial's port."""
    return (b.port_at > 0) & (b.port_at == b.port)


@bin_label('bool')
def in_decision_region(b, t, s):
    """Head y between the two decision-region pixel rows (params tracking.decision_region_y)."""
    top, bottom = params()['tracking']['decision_region_y']
    return (b.head_y >= top) & (b.head_y <= bottom)


@bin_label('text')
def graph_location(b, t, s):
    """The NaviGraph node or edge the mouse is at in the bin's frame (VideoGraphLocation); '' if none."""
    return s.graph_location_per_bin()[0]


@bin_label('text')
def graph_location_type(b, t, s):
    """'node' or 'edge' for graph_location."""
    return s.graph_location_per_bin()[1]


def _graph_branch(node):
    """('L', 0) for a NaviGraph node in the subtree under L10 ('L', 1 under L11, likewise R), None for
    the roots L0 / R0. Names are side + level + index (L35, L411: level 4, index 11), and a node's
    ancestor at level 1 has index >> (level - 1), so even nodes that never appear in an edge are placed."""
    import re
    m = re.fullmatch(r'([LR])(\d)(\d+)', node)
    if not m or int(m.group(2)) < 1:
        return None
    level, index = int(m.group(2)), int(m.group(3))
    return m.group(1), index >> (level - 1)


@bin_label('category', names=PATCHES, colours=PATCH_COLOURS)
def current_patch(b, t, s):
    """The patch the mouse is in: the NaviGraph subtree its node or edge belongs to, below the first
    branch point (L10, L11, R10, R11), 0 elsewhere (the roots L0 / R0, the corridors from them to the
    branch points, the bridge between the halves, untracked). Which subtree is which patch is read
    from the data: the patch of the ports the mouse is at while in it."""
    import ast
    loc = b.graph_location.to_numpy()
    branch = []
    for g in loc:
        if not g:
            branch.append(None)
        elif g.startswith('('):                              # an edge: both ends must be below a branch point
            ends = [_graph_branch(n) for n in ast.literal_eval(g)]
            branch.append(ends[0] if ends[0] is not None and ends[0] == ends[1] else None)
        else:
            branch.append(_graph_branch(g))
    out = np.zeros(len(b), int)
    at = b.port_patch_at.to_numpy()
    seen = {}
    for br in set(x for x in branch if x is not None):
        sel = np.array([x == br for x in branch])
        ports = at[sel & (at > 0)]
        if len(ports):
            seen[br] = int(np.bincount(ports).argmax())
            out[sel] = seen[br]
    if len(set(seen.values())) != len(seen):
        raise ValueError(f'current_patch: two NaviGraph branches map to the same patch: {seen}')
    return out
