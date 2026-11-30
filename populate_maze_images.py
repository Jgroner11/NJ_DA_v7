"""Insert each session's maze image into DataJoint's TRACKING.MazeStructure.

One row per session in sessions.txt, for its behav_only epoch (number 2, the
epoch every other tracking table uses). The image is assets/<name>_blackout.png,
stored as an RGB uint8 array of shape (height, width, 3). Only the image is
written; graph_structure and port_map are left NULL.

    python populate_maze_images.py             # show what would be inserted, write nothing
    python populate_maze_images.py --insert    # insert the rows

Run from the v7 folder, with datajoint.json (credentials, gitignored) beside it.

The table as declared cannot take these rows yet: maze_image is a MySQL `blob`
(64 KB max, each image packs to ~0.9 MB) and graph_structure and port_map are
NOT NULL. The script checks the columns and, until they are changed, prints
the ALTER statements and inserts nothing.

DataJoint 2.x treats the table's native blob columns as raw bytes, so the
image is packed here with dj.blob.pack -- the same encoding DataJoint 0.14
writes, so either version reads it back (2.x via dj.blob.unpack).
"""

import argparse
from pathlib import Path

import datajoint as dj
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
EPOCH = {'session_epoch_type': 'behav_only', 'session_epoch_number': 2}
TABLE = '`noamjoshua_TRACKING`.`maze_structure`'
NEEDED = {  # column -> (type, nullable) this script needs, and the ALTER that gives it
    'maze_image': ('longblob', 'NO',
                   "MODIFY maze_image longblob NOT NULL COMMENT 'overhead maze image'"),
    'graph_structure': ('blob', 'YES',
                        "MODIFY graph_structure blob NULL COMMENT 'networkX graph of the maze (serialised)'"),
    'port_map': ('blob', 'YES',
                 "MODIFY port_map blob NULL COMMENT 'dict mapping port id -> graph node'"),
}


def read_sessions():
    """(subject_id, session, name) for each line of sessions.txt."""
    rows = []
    for line in (ROOT / 'sessions.txt').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            subject_id, session, _date, name = line.split()
            rows.append((int(subject_id), int(session), name))
    return rows


def missing_alters(conn):
    """The ALTER clauses still needed before the rows can be inserted."""
    alters = []
    for column, (type_, nullable, clause) in NEEDED.items():
        _, have_type, have_null, *_ = conn.query(f"SHOW COLUMNS FROM {TABLE} LIKE '{column}'").fetchone()
        if (have_type, have_null) != (type_, nullable):
            alters.append(clause)
    return alters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--insert', action='store_true', help='insert the rows (default: only report)')
    args = ap.parse_args()

    conn = dj.conn()
    tracking = dj.VirtualModule('tracking', 'noamjoshua_TRACKING')

    alters = missing_alters(conn)
    if alters:
        print(f'MazeStructure cannot take image-only rows yet. Change it first:\n'
              f'    ALTER TABLE {TABLE}\n      ' + ',\n      '.join(alters) + ';')

    rows = []
    for subject_id, session, name in read_sessions():
        key = {'subject_id': subject_id, 'session': session, **EPOCH}
        image = np.array(Image.open(ROOT / 'assets' / f'{name}_blackout.png').convert('RGB'))
        exists = len(tracking.MazeStructure & key) > 0
        print(f'{name}: session {session}, image {image.shape}, '
              f'{"already in MazeStructure, skipped" if exists else "to insert"}')
        if not exists:
            rows.append({**key, 'maze_image': dj.blob.pack(image)})

    if not rows:
        return
    if not args.insert:
        print('nothing written; rerun with --insert')
    elif alters:
        raise SystemExit('nothing inserted')
    else:
        tracking.MazeStructure.insert(rows)
        print(f'inserted {len(rows)} rows')


if __name__ == '__main__':
    main()
