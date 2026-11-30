"""Download one session's tables from DataJoint into cache/raw/<session>/.

This is the only module that talks to the database. Everything is saved as
pandas pickles / numpy files, so the rest of v7 works offline:

    trials.pkl   one row per completed trial: start, duration, port, reward
    blocks.pkl   the session's block cycle: block_id -> its two rewarded ports
    units.pkl    one row per unit: electrode group, unit, cluster id, quality
    spikes.npz   every spike: trial, unit row, time in trial (s)
    pose.pkl     per-frame body-part positions (params.yaml tracking.bodyparts)
    visits.pkl   NaviGraph node/edge visits (VideoGraphLocation)
    maze.png     the session's maze image (MazeStructure, else assets/)
    meta.json    row counts, used as the data fingerprint in cache keys

Trials without a Reward row (the session's last, unfinished trial) are left out.
"""

import json
import time

import numpy as np
import pandas as pd

from .config import ASSETS, EPOCH, RAW, params

FILES = ['trials.pkl', 'blocks.pkl', 'units.pkl', 'spikes.npz', 'pose.pkl', 'visits.pkl', 'maze.png', 'meta.json']


def raw_dir(info):
    return RAW / info.short


def is_fetched(info):
    return all((raw_dir(info) / f).exists() for f in FILES)


def _modules():
    import datajoint as dj
    return dj, {
        'exp': dj.VirtualModule('exp', 'noamjoshua_exp2'),
        'bpod': dj.VirtualModule('bpod', 'noamjoshua_mazeBPOD'),
        'ephys': dj.VirtualModule('ephys', 'noamjoshua_EPHYS_TEST'),
        'trk': dj.VirtualModule('trk', 'noamjoshua_TRACKING'),
    }


def _frame(query, *attrs):
    q = query.proj(*attrs) if attrs else query
    return pd.DataFrame(q.to_dicts())


def fetch(info, force=False, log=print):
    out = raw_dir(info)
    if is_fetched(info) and not force:
        log(f'session {info.session}: already fetched ({out})')
        return out
    out.mkdir(parents=True, exist_ok=True)
    dj, m = _modules()
    key = info.key
    t0 = time.time()

    # trials: start (SessionTrial), port and reward (Reward), duration (TrackingTrial)
    st = _frame(m['exp'].SessionTrial & key, 'start_time')[['trial', 'start_time']]
    rw = _frame(m['bpod'].Reward & key, 'port_number', 'reward_size', 'reward_relative_time', 'depletion_step')
    tt = _frame(m['trk'].TrackingTrial & key, 'tracking_duration', 'tracking_num_samples', 'tracking_sampling_rate')
    trials = (st.merge(rw[['trial', 'port_number', 'reward_size', 'reward_relative_time', 'depletion_step']], on='trial')
                .merge(tt[['trial', 'tracking_duration', 'tracking_num_samples', 'tracking_sampling_rate']], on='trial'))
    trials = trials.rename(columns={'start_time': 'start', 'port_number': 'port', 'tracking_duration': 'duration',
                                    'reward_relative_time': 'reward_in_trial', 'tracking_num_samples': 'n_frames',
                                    'tracking_sampling_rate': 'fps'})
    trials['start'] = trials.start.astype(float)
    trials = trials.sort_values('trial').reset_index(drop=True)
    trials.to_pickle(out / 'trials.pkl')
    log(f'  trials: {len(trials)} (of {len(st)} in SessionTrial)')

    blocks = _frame(m['bpod'].Block & key)[['block_id', 'port_number']]
    blocks.to_pickle(out / 'blocks.pkl')

    sid = _frame(m['ephys'].SorterUnitIdentity & key)[['electrode_group', 'unit', 'source_cluster_id']]
    ut = _frame(m['ephys'].Unit & key, 'unit_quality')[['electrode_group', 'unit', 'unit_quality']]
    units = sid.merge(ut, on=['electrode_group', 'unit']).rename(columns={'source_cluster_id': 'cluster_id'})
    units = units.sort_values(['electrode_group', 'unit']).reset_index(drop=True)
    units['cluster_id'] = units.cluster_id.astype(int)
    units.to_pickle(out / 'units.pkl')
    log(f'  units: {len(units)}')

    # spikes, a chunk of trials at a time; the blobs come back as raw bytes in DataJoint 2.x
    row_of = {(g, u): i for i, (g, u) in enumerate(zip(units.electrode_group, units.unit))}
    t_trial, t_unit, t_time = [], [], []
    numbers = trials.trial.tolist()
    for i in range(0, len(numbers), 40):
        chunk = numbers[i:i + 40]
        rows = (m['ephys'].TrialSpikes & key & f'trial between {chunk[0]} and {chunk[-1]}').to_dicts()
        for r in rows:
            v = r['spike_times']
            times = np.ravel(dj.blob.unpack(v) if isinstance(v, (bytes, bytearray)) else v).astype(float)
            t_trial.append(np.full(len(times), r['trial'], np.int32))
            t_unit.append(np.full(len(times), row_of[(r['electrode_group'], r['unit'])], np.int32))
            t_time.append(times)
        log(f'  spikes: trials {chunk[0]}-{chunk[-1]} ({time.time() - t0:.0f} s)')
    np.savez(out / 'spikes.npz', trial=np.concatenate(t_trial), unit=np.concatenate(t_unit),
             time=np.concatenate(t_time))

    pose = _frame(m['trk'].VideoBodypartTrajectTrialRaw & key
                  & [{'bodypart_name': b} for b in params()['tracking']['bodyparts']],
                  'traj_x', 'traj_y', 'traj_likelihood')
    pose = pose[['trial', 'bodypart_name', 'frame_idx_in_trial', 'traj_x', 'traj_y', 'traj_likelihood']]
    pose = pose.astype({'traj_x': float, 'traj_y': float, 'traj_likelihood': float})
    pose.to_pickle(out / 'pose.pkl')
    log(f'  pose: {len(pose)} rows')

    visits = _frame(m['trk'].VideoGraphLocation & key)
    visits = visits.drop(columns=['subject_id', 'session', 'session_epoch_type', 'session_epoch_number'])
    visits.to_pickle(out / 'visits.pkl')
    log(f'  graph visits: {len(visits)}')

    # maze image: DataJoint if it has one, else the copy in assets/
    image_rows = (m['trk'].MazeStructure & key & EPOCH).to_dicts()
    if image_rows:
        from PIL import Image
        image = dj.blob.unpack(image_rows[0]['maze_image'])
        Image.fromarray(np.asarray(image, np.uint8)).save(out / 'maze.png')
        source = 'DataJoint MazeStructure'
    else:
        (out / 'maze.png').write_bytes((ASSETS / f'{info.name}_blackout.png').read_bytes())
        source = 'assets/'
    log(f'  maze image from {source}')

    meta = {'session': info.session, 'fetched': time.strftime('%Y-%m-%d %H:%M'),
            'counts': {'trials': len(trials), 'units': len(units), 'spikes': int(sum(map(len, t_time))),
                       'pose': len(pose), 'visits': len(visits)},
            'maze_image': source}
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    log(f'session {info.session}: fetched in {time.time() - t0:.0f} s')
    return out
