"""Paths, settings and the session list, read once for every module."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / 'cache'
RAW = CACHE / 'raw'            # what fetch.py downloads from DataJoint, one folder per session
FIGURES = ROOT / 'figures'
ASSETS = ROOT / 'assets'
EPOCH = {'session_epoch_type': 'behav_only', 'session_epoch_number': 2}


@lru_cache
def params():
    return yaml.safe_load((ROOT / 'params.yaml').read_text())


@dataclass(frozen=True)
class SessionInfo:
    subject_id: int
    session: int
    date: str          # YYYY-MM-DD
    name: str          # recording name, e.g. NPC4_2026_05_17_17_10_50

    @property
    def key(self):
        return {'subject_id': self.subject_id, 'session': self.session}

    @property
    def short(self):
        return str(self.session)


@lru_cache
def sessions():
    """Every session in sessions.txt, in file order."""
    rows = []
    for line in (ROOT / 'sessions.txt').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            subject_id, session, date, name = line.split()
            rows.append(SessionInfo(int(subject_id), int(session), date, name))
    return rows


def session_info(which):
    """A session by its DataJoint session number, date, or recording name."""
    for s in sessions():
        if str(which) in (str(s.session), s.date, s.name):
            return s
    raise KeyError(f'no session {which!r} in sessions.txt; known: {[s.session for s in sessions()]}')


def resolve_sessions(which):
    """'all' or a list of session identifiers -> SessionInfo list."""
    if which in (None, 'all', ['all']):
        return list(sessions())
    if isinstance(which, (str, int)):
        which = [which]
    return [session_info(w) for w in which]
