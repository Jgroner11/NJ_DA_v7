"""Fit or load a UMAP by name: embed(session, 'patch_3_all').

The fit is cached in cache/umap/<key>.joblib, keyed by the session's data
fingerprint, bin size, smoothing, the selection, the units and every UMAP
parameter -- so changing any of them refits, and nothing else does. UMAP is
not seeded, so the cache is also what keeps an embedding the same from run to
run; delete the file to force a fresh fit.

    e = embed(s, 'full')
    e.points            (n_fitted, 3)
    e.mask              (n_bins,) bool: which bins were fitted, in Session.bins order
    e.on_bins()         (n_bins, 3) fitted points, NaN for bins not fitted
    e.all_points()      (n_bins, 3) fitted points + every other bin placed with UMAP.transform (cached)

subsample=k fits on every k-th selected bin and places the rest with
transform -- for 10 ms bins, where a full fit takes hours.
"""

import hashlib
import json
import time
from dataclasses import dataclass

import joblib
import numpy as np

from .config import ASSETS, CACHE, params
from .embeddings import resolve

UMAP_DIR = CACHE / 'umap'


class TooSmall(ValueError):
    pass


@dataclass
class Embedding:
    name: str
    session: object
    mask: np.ndarray
    points: np.ndarray
    key: str
    model_path: object
    sigma_bins: float
    unit_mask: object
    axes: tuple = None          # axis names when they mean something (LDA: LD1-LD3); None for a UMAP

    def on_bins(self):
        out = np.full((len(self.mask), self.points.shape[1]), np.nan, np.float32)
        out[self.mask] = self.points
        return out

    def all_points(self, log=print):
        """Every bin's point: fitted where fitted, placed with UMAP.transform elsewhere."""
        if self.mask.all():                          # nothing left to place (always so for an LDA)
            return self.on_bins()
        path = UMAP_DIR / f'{self.key}_all.npy'
        if path.exists():
            return np.load(path)
        out = self.on_bins()
        rest = ~self.mask
        if rest.any():
            log(f'  placing {rest.sum()} unfitted bins into {self.name} with UMAP.transform ...')
            model = joblib.load(self.model_path)['model']
            x = self.session.spikes(self.sigma_bins, self.unit_mask)
            out[rest] = model.transform(x[rest])
        np.save(path, out)
        return out


def value_units(session):
    path = ASSETS / 'value_units' / f'{session.info.date}.txt'
    if not path.exists():
        raise TooSmall(f'no value-selected unit list for {session.info.date} ({path.name})')
    ids = {int(l) for l in path.read_text().split() if l.strip() and not l.startswith('#')}
    return session.units.cluster_id.isin(ids).values


def embed(session, name, sigma_bins=None, subsample=None, log=print, **umap_overrides):
    spec = resolve(name)
    if spec.source:
        return _from_source(session, name, spec)
    p = params()
    sigma = p['sigma_bins'] if sigma_bins is None else sigma_bins
    if float(sigma).is_integer():
        sigma = int(sigma)                  # 2, not 2.0: the cache key is built from it
    umap_params = {**p['umap'], **umap_overrides}
    b = session.bins
    mask = b.eval(spec.bins).to_numpy(bool) if spec.bins else np.ones(len(b), bool)
    unit_mask = value_units(session) if spec.units == 'value_selected' else None
    min_bins = p['min_bins_factor'] * umap_params['n_neighbors']
    if mask.sum() < min_bins:
        raise TooSmall(f'{name}: {mask.sum()} bins selected, fewer than {min_bins}')

    key_source = json.dumps({
        'session': session.name, 'data': session.fingerprint, 'bin_ms': session.bin_ms, 'sigma': sigma,
        'bins': spec.bins, 'units': spec.units, 'umap': umap_params, 'subsample': subsample,
        'mask': hashlib.sha1(np.packbits(mask).tobytes()).hexdigest(), 'version': 1}, sort_keys=True)
    key = hashlib.sha1(key_source.encode()).hexdigest()[:16]
    path = UMAP_DIR / f'{key}.joblib'
    if path.exists():
        points = joblib.load(path)['points']
    else:
        import umap
        x = session.spikes(sigma, unit_mask)[mask]
        log(f'  fitting {name} on {len(x)} bins x {x.shape[1]} units '
            f'({session.bin_ms} ms, sigma {sigma}){f", every {subsample}th bin" if subsample else ""} ...')
        t0 = time.time()
        model = umap.UMAP(**umap_params, n_jobs=-1)
        if subsample:
            model.fit(x[::subsample])
            points = model.transform(x)
        else:
            points = model.fit_transform(x)
        UMAP_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({'model': model, 'points': points.astype(np.float32), 'spec': key_source}, path)
        log(f'  fitted in {time.time() - t0:.0f} s -> {path.name}')
    return Embedding(name, session, mask, np.asarray(points, np.float32), key, path, sigma, unit_mask)


def _from_source(session, name, spec):
    """An embedding whose points come from a file rather than a UMAP fit of the spikes:
    'lda:<field>' is the LDA projection itself, 'lda-umap:<field>' a 2-D UMAP of it after
    smoothing in time (params lda_umap), fitted once and cached in cache/umap/ like the others."""
    kind, field = spec.source.split(':', 1)
    if kind not in ('lda', 'lda-umap'):
        raise ValueError(f'{name}: unknown source {spec.source!r}')
    from . import lda
    points = lda.load(session)[field]
    mask = np.isfinite(points).all(axis=1)
    if spec.bins:
        mask &= session.bins.eval(spec.bins).to_numpy(bool)
    if kind == 'lda':
        return Embedding(name, session, mask, points[mask], f'{name}_{session.name}', None, None, None,
                         axes=('LD1', 'LD2', 'LD3'))
    p = params()['lda_umap']
    umap_params = {**params()['umap'], **p['umap']}
    raw = lda.path(session).read_bytes()
    key_source = json.dumps({'session': session.name, 'lda': hashlib.sha1(raw).hexdigest(), 'field': field,
                             'sigma': p['sigma_bins'], 'umap': umap_params,
                             'mask': hashlib.sha1(np.packbits(mask).tobytes()).hexdigest(), 'version': 1}, sort_keys=True)
    key = hashlib.sha1(key_source.encode()).hexdigest()[:16]
    path = UMAP_DIR / f'{key}.joblib'
    if path.exists():
        fitted = joblib.load(path)['points']
    else:
        import umap
        from scipy.ndimage import gaussian_filter1d
        x = gaussian_filter1d(points.astype(float), p['sigma_bins'], axis=0) if p['sigma_bins'] else points
        print(f'  fitting {name}: 2-D UMAP of {field} on {mask.sum()} bins (smoothed {p["sigma_bins"]} bins) ...')
        t0 = time.time()
        fitted = umap.UMAP(**umap_params, n_jobs=-1).fit_transform(x[mask]).astype(np.float32)
        UMAP_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({'points': fitted, 'spec': key_source}, path)   # points only: nothing is placed with transform
        print(f'  fitted in {time.time() - t0:.0f} s -> {path.name}')
    return Embedding(name, session, mask, fitted, key, None, p['sigma_bins'], None)
