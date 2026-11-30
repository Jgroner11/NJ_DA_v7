"""The view catalogue: a view is a labeling to colour by, optionally on some bins only.

    color   a label name (python -m maze_umap list labels)
    only    a pandas query on Session.bins; bins outside it are drawn pale

Any view works on any embedding. A label name that isn't listed here can be
used directly as a view too (coloured over every bin), e.g. --view block.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class View:
    color: str
    only: str = None
    doc: str = ''


AT_PORT = 'at_trial_port'

VIEWS = {
    'session_time':      View('session_minutes', doc='minutes into the session'),
    'port':              View('port_at', doc='the port the mouse is at'),
    'port_patch':        View('port_patch_at', doc='the patch of the port the mouse is at'),
    'time_to_reward':    View('time_to_nearest_reward', doc='signed seconds to the nearest reward, +-3 s'),
    'trial_type':        View('trial_type', doc="v5's 8 trial types, whole trials"),
    'reward_cycle':      View('reward_cycle', doc='30 ms / 15 ms / after depletion / other unrewarded'),
    'correctness':       View('correctness', doc='correct x rewarded'),
    'valuable_patch':    View('valuable_patch', doc='pre / perseveration / post correct / post exploration with return'),
    'specific_valuable_patch': View('specific_valuable_patch', doc='valuable patch split by which patch'),
    'specific_valuable_patch_post': View('specific_valuable_patch_post', doc='post discovery only, by block patch'),
    'alternation_depletion': View('alternation_depletion', doc='alternation vs depletion trials'),
    'trials_since_discovery': View('trials_since_discovery', only='post', doc='place among the block\'s post trials'),
    'decision_region':   View('in_decision_region', doc='bins in the decision region'),
    'block':             View('block', doc='block number'),
    'graph_type':        View('graph_location_type', doc='at a node or on an edge'),
    # the same trial labels, only where the mouse is at its own trial's port (v6 at_port/)
    'trial_type_at_port':       View('trial_type', AT_PORT),
    'reward_cycle_at_port':     View('reward_cycle', AT_PORT),
    'correctness_at_port':      View('correctness', AT_PORT),
    'valuable_patch_at_port':   View('valuable_patch', AT_PORT),
    'specific_valuable_patch_at_port': View('specific_valuable_patch', AT_PORT),
    # reward transitions, only in a window around the trial's reward (v6 transition/)
    'transition_before': View('reward_transition', '-3 <= time_to_trial_reward <= 0', '3 s before reward'),
    'transition_after':  View('reward_transition', '0 <= time_to_trial_reward <= 2', '2 s after reward'),
    'transition_around': View('reward_transition', '-3 <= time_to_trial_reward <= 2', '3 s before to 2 s after'),
}

# the views `python -m maze_umap umap <embedding>` draws when none are named
DEFAULT_VIEWS = ['session_time', 'port', 'time_to_reward', 'trial_type', 'reward_cycle', 'correctness',
                 'valuable_patch', 'specific_valuable_patch']


def resolve(name, only=None):
    from .registry import LABELS
    if name in VIEWS:
        v = VIEWS[name]
    elif name in LABELS:
        v = View(name)
    else:
        raise KeyError(f'no view or label {name!r}; run `python -m maze_umap list views`')
    if only:
        v = View(v.color, f'({v.only}) and ({only})' if v.only else only, v.doc)
    return v
