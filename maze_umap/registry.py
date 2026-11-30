"""The label registry: every labeling is a small function plus how to show it.

A label is registered with @trial_label (computed on the trials table, one
value per trial, then copied to every bin of that trial) or @bin_label
(computed on the bins table). Labels are computed in registration order, so a
label can use any label registered before it as a column.

    kind      'category'   integer codes, 0 = unlabelled, names/colours per code
              'bool'       True/False
              'continuous' numbers, shown on a colour scale
              'text'       strings (e.g. graph node labels)
"""

from dataclasses import dataclass, field
from typing import Callable

LABELS = {}


@dataclass
class Label:
    name: str
    level: str                  # 'trial' or 'bin'
    kind: str
    func: Callable
    doc: str = ''
    names: dict = field(default_factory=dict)      # category code -> name
    colours: dict = field(default_factory=dict)    # category code -> colour
    scale: str = 'Viridis'                         # continuous colour scale
    range: tuple = None                            # continuous colour range
    fill: object = 0                               # value for bins between trials (trial labels)


def _register(level, kind, **meta):
    def wrap(func):
        doc = (func.__doc__ or '').strip().split('\n\n')[0].replace('\n', ' ')
        names = meta.pop('names', {})
        colours = meta.pop('colours', {})
        if isinstance(colours, (list, tuple)):
            colours = {code: c for code, c in zip(sorted(names), colours)}
        LABELS[func.__name__] = Label(func.__name__, level, kind, func, doc, names, colours, **meta)
        return func
    return wrap


def trial_label(kind, **meta):
    meta.setdefault('fill', {'category': 0, 'bool': False, 'continuous': float('nan'), 'text': ''}[kind])
    return _register('trial', kind, **meta)


def bin_label(kind, **meta):
    return _register('bin', kind, **meta)


def get(name):
    if name not in LABELS:
        raise KeyError(f'no label {name!r}; run `python -m maze_umap list labels`')
    return LABELS[name]
