"""Continuous LDA projections made outside this package (MATLAB), read as embeddings.

    assets/lda/<subject name>_<YYYY-MM-DD>_continuousLDA.mat, e.g. NPC4_2026-05-17_continuousLDA.mat

Each file holds one struct, proj, with fields
    timeSec            (n_bins,)    bin centres in seconds, 0.05, 0.15, ... (100 ms bins)
    valuableLocation   (n_bins, 3)  LDA trained on which patch was valuable (each block has its own rewarding patch)
    currentLocation    (n_bins, 3)  LDA trained on which patch the mouse was in
4 classes give 3 discriminant axes (LD1-LD3); the projections cover every bin of the session.

    load(session) -> {'valuableLocation': (n_bins, 3), 'currentLocation': (n_bins, 3)}

aligned row for row with session.bins. It refuses a session whose bins don't match
timeSec (another bin size, or another recording), so a projection is never drawn
against the wrong bins.
"""

import numpy as np

from .config import ASSETS

LDA_DIR = ASSETS / 'lda'
FIELDS = ('valuableLocation', 'currentLocation')


def path(session):
    """The LDA file for a session: named by the recording's subject prefix and date."""
    subject = session.info.name.split('_')[0]                 # NPC4_2026_05_17_17_10_50 -> NPC4
    return LDA_DIR / f'{subject}_{session.info.date}_continuousLDA.mat'


def available(session):
    return path(session).exists()


def load(session):
    import scipy.io as sio
    f = path(session)
    if not f.exists():
        raise FileNotFoundError(f'no LDA file for session {session.info.session}: {f.relative_to(ASSETS.parent)}')
    proj = sio.loadmat(f, squeeze_me=True, struct_as_record=False)['proj']
    t = np.asarray(proj.timeSec, float)
    bt = session.bin_times
    if len(t) != len(bt) or np.max(np.abs(t - bt)) > 1e-3:
        raise ValueError(f'{f.name}: timeSec ({len(t)} points, step {np.median(np.diff(t)):g} s) does not match '
                         f'session {session.info.session} at {session.bin_ms} ms ({len(bt)} bins); '
                         f'the LDA files are on 100 ms bins, so use --bin 100')
    return {name: np.asarray(getattr(proj, name), np.float32) for name in FIELDS}
