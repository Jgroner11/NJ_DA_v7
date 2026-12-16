"""The embedding catalogue: every UMAP is a name and a selection.

    bins    a pandas query on Session.bins choosing the rows the UMAP is fitted on
            (None: every bin). Any label is a column, e.g. 'correct and rewarded'.
    units   None (every unit) or 'value_selected' (assets/value_units/<date>.txt)
    source  None (fit a UMAP) or 'lda:<field>': read the points from the session's
            continuous LDA file instead (maze_umap/lda.py; 100 ms bins only), or
            'lda-umap:<field>': a 2-D UMAP of that projection, smoothed first (params lda_umap)

A name may hold {p} (a patch, 1-4) or {b} (a block number); the value is
substituted into the selection, so 'patch_3_all' fits trial_patch == 3. Bin
size, smoothing and UMAP parameters come from params.yaml unless overridden
when calling embed(); all of them are part of the cache key.

Add an embedding by adding a line here. `python -m maze_umap list embeddings` prints them.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Embed:
    bins: str = None
    units: str = None
    doc: str = ''
    source: str = None


EMBEDDINGS = {
    'full':             Embed(doc='every bin of the session, gaps between trials included'),
    'correct_rewarded': Embed('correct_rewarded', doc='bins of correct rewarded trials'),
    'block_{b}_cr':     Embed('block == {b} and correct_rewarded', doc='correct rewarded bins of block b'),
    'block_{b}_all':    Embed('block == {b}', doc='every bin of block b'),
    'patch_{p}_cr':     Embed('patch == {p} and correct_rewarded', doc='correct rewarded bins of trials at patch p'),
    'patch_{p}_all':    Embed('patch == {p}', doc='every bin of the trials that ended at patch p'),
    'patch_{p}_post':   Embed('patch == {p} and post', doc='trials at patch p after its block\'s patch was discovered'),
    'decision_region':  Embed('in_decision_region', doc='bins with the head in the decision region'),
    'correct':          Embed('in_trial and correct', doc='every bin of correct trials, rewarded or not'),
    'correct_patch_{p}': Embed('in_trial and correct and patch == {p}', doc='correct trials at patch p'),
    'incorrect':        Embed('in_trial and not correct', doc='every bin of incorrect trials, rewarded or not'),
    'value_units':      Embed(units='value_selected', doc='every bin, only the value-selected units'),
    'lda_valuable':     Embed(source='lda:valuableLocation', doc='continuous LDA trained on which patch was valuable '
                                                                 '(assets/lda; not a UMAP)'),
    'lda_current':      Embed(source='lda:currentLocation', doc='continuous LDA trained on which patch the mouse was in '
                                                                '(assets/lda; not a UMAP)'),
    'lda_valuable_2d':  Embed(source='lda-umap:valuableLocation', doc='2-D UMAP of lda_valuable, smoothed first (params lda_umap)'),
    'lda_current_2d':   Embed(source='lda-umap:currentLocation', doc='2-D UMAP of lda_current, smoothed first (params lda_umap)'),
}


def _pattern(template):
    return '^' + re.sub(r'\\\{(\w)\\\}', r'(?P<\1>\\d+)', re.escape(template)) + '$'


def resolve(name):
    """The Embed for a concrete name, with any {p}/{b} filled in."""
    for template, spec in EMBEDDINGS.items():
        m = re.match(_pattern(template), name)
        if m:
            values = m.groupdict()
            return Embed(spec.bins.format(**values) if spec.bins else None, spec.units, spec.doc.format(**values)
                         if '{' in spec.doc else spec.doc, spec.source)
    raise KeyError(f'no embedding {name!r}; run `python -m maze_umap list embeddings`')


def expand(names, session):
    """Concrete names for a session: 'patch_{p}_all' -> patch_1_all..patch_4_all, '{b}' -> its blocks."""
    out = []
    for name in names:
        if '{p}' in name:
            out += [name.replace('{p}', str(p)) for p in range(1, 5)]
        elif '{b}' in name:
            out += [name.replace('{b}', str(b)) for b in sorted(set(session.trials.block))]
        else:
            out.append(name)
    return out
