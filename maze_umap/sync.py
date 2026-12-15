"""Mirror figures/ to the shared drive (params drive_figures), for opening figures elsewhere.

    python -m maze_umap sync            # rebuild the viewer, then mirror
    python -m maze_umap sync --dry-run  # list what would be copied and deleted, change nothing

One way, local -> drive, with robocopy /MIR: only new or changed files are copied,
and files gone from figures/ are deleted from the drive copy (Drive keeps them in
its trash for 30 days). So drive_figures must be a folder of its own.
"""

import subprocess
from pathlib import Path

from .config import FIGURES, ROOT, params


def target():
    """The drive folder from params drive_figures, checked: the drive must be there,
    and it must not be (or hold, or sit inside) this project."""
    raw = params().get('drive_figures')
    if not raw:
        raise SystemExit('no drive_figures in params.yaml: set it to the shared-drive folder to mirror figures/ to')
    dest = Path(raw)
    if not dest.anchor or not Path(dest.anchor).exists():
        raise SystemExit(f'{dest.anchor or raw} is not available: is Google Drive for desktop running?')
    if not dest.parent.parent.exists():
        raise SystemExit(f'{dest.parent.parent} does not exist: check drive_figures in params.yaml')
    here = ROOT.resolve()
    d = dest.resolve()
    if d == here or here in d.parents or d in here.parents:
        raise SystemExit(f'drive_figures ({dest}) overlaps the project folder; pick a folder of its own')
    return dest


def sync(dry_run=False, log=print):
    from .plots.viewer import build
    build(log=log)
    dest = target()
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ['robocopy', str(FIGURES), str(dest), '/MIR', '/FFT', '/XJ', '/R:2', '/W:5', '/NP', '/NDL', '/NJH']
    if dry_run:
        cmd.append('/L')
    log(f'  {"would mirror" if dry_run else "mirroring"} {FIGURES} -> {dest}')
    res = subprocess.run(cmd, capture_output=True, text=True, errors='replace')
    lines = [l.rstrip() for l in res.stdout.splitlines() if l.strip()]
    changed = [l for l in lines if any(k in l for k in ('New File', 'Newer', 'Older', 'Changed', '*EXTRA File', 'Modified'))]
    for l in changed[:40]:
        log('   ' + ' '.join(l.split()))
    if len(changed) > 40:
        log(f'   ... and {len(changed) - 40} more')
    for l in lines:
        if l.lstrip().startswith(('Files :', 'Bytes :')):
            log('   ' + ' '.join(l.split()))
    if res.returncode >= 8:                          # robocopy: 0-7 are kinds of success, 8+ failures
        log('\n'.join(lines[-20:]))
        raise SystemExit(f'robocopy failed (exit {res.returncode})')
    if not changed:
        log('   already up to date')
    return dest
