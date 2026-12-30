"""python -m maze_umap <command> ...   (run from the NJ_DA_v7 folder)

    fetch                       download sessions from DataJoint into cache/raw/
    check                       sanity-check labels and alignment
    list [what]                 labels, embeddings, views, layouts, sessions
    umap EMB... [--view V...]   embedding figures (EMB may hold {p} / {b}, e.g. patch_{p}_all)
    behaviour                   every trial's port and rolling performance, one PNG per session
    jumps EMB [--by LABEL...]   step distances, jump map on the maze, jumps per label value
    lda                         one 3D page per continuous LDA (+ a 2-D UMAP of it), colour by current / valuable patch / time
    jump-speed EMB              mean head speed around jumps vs around any step, threshold slider
    jump-raster EMB [--bins]    every jump on two-part warped trial time, one row per trial, sigma + threshold sliders
    onset-umap-speed EMB        mean UMAP trajectory speed around movement onsets, per session and averaged
    umap-vs-head-speed EMB      mean UMAP trajectory speed in each head-speed bin, per session and averaged
    pairs SOURCE [--compare S]  per-trial resampled paths and their pairwise distances
    warp EMB [--by LABEL]       mean time-warped trajectory per label value
    video LAYOUT [...]          an mp4 (or --frame PNG) from a layout of panels
    ports [--n-trials N]        a video of N trials in a row with each trial's start and end port
    sweep EMB [--sigmas] [--bins]  one embedding across smoothing widths / bin sizes, side by side
    all                         every figure above for the standard set (no videos)
    viewer [--link FIGURE...]   rebuild figures/viewer.html (every command that writes figures does it too)
    sync [--dry-run]            mirror figures/ to the shared drive (params drive_figures)

Every command takes --session (default: all sessions in sessions.txt) and --bin.
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

from . import config


def _sessions(args):
    from .session import Session
    for info in config.resolve_sessions(args.session):
        yield Session(info.session, bin_ms=args.bin)


def _suffix(s, args):
    from .plots.common import fit_suffix
    return fit_suffix(s.bin_ms, getattr(args, 'sigma', None), getattr(args, 'subsample', None))


# ── commands ──
def cmd_fetch(args):
    from .fetch import fetch
    for info in config.resolve_sessions(args.session):
        fetch(info, force=args.force)


def cmd_check(args):
    from .checks import run
    ok = run(config.resolve_sessions(args.session))
    sys.exit(0 if ok else 1)


def cmd_list(args):
    from . import labels  # noqa: F401
    from .embeddings import EMBEDDINGS
    from .registry import LABELS
    from .video.render import LAYOUTS
    from .views import VIEWS
    what = args.what
    if what in (None, 'sessions'):
        print('sessions:')
        for s in config.sessions():
            print(f'  {s.session:>4}  {s.date}  {s.name}')
    if what in (None, 'labels'):
        print('labels (trial labels are copied to every bin of the trial):')
        for l in LABELS.values():
            print(f'  {l.name:30s} {l.level:5s} {l.kind:10s} {l.doc}')
    if what in (None, 'embeddings'):
        print('embeddings ({p} = patch 1-4, {b} = block):')
        for n, e in EMBEDDINGS.items():
            sel = e.bins or 'every bin'
            print(f'  {n:20s} {sel + (" - units: " + e.units if e.units else ""):45s} {e.doc}')
    if what in (None, 'views'):
        print('views (any label name also works as a view):')
        for n, v in VIEWS.items():
            print(f'  {n:34s} colour {v.color}{"  only " + v.only if v.only else ""}  {v.doc}')
    if what in (None, 'layouts'):
        print('video layouts:', ', '.join(p.stem for p in sorted(LAYOUTS.glob('*.yaml'))))


def cmd_umap(args):
    from .embed import TooSmall, embed
    from .embeddings import expand
    from .plots import umap as uplot
    from .plots.common import figure_path, save
    from .views import DEFAULT_VIEWS
    views = args.view or DEFAULT_VIEWS
    for s in _sessions(args):
        names = expand(args.embedding, s)
        embs = []
        for name in names:
            try:
                e = embed(s, name, sigma_bins=args.sigma, subsample=args.subsample)
            except TooSmall as err:
                print(f'  skipped: {err}')
                continue
            embs.append(e)
            for view in views:
                tag = f'{view}{"_only_" + _safe(args.only) if args.only else ""}'
                path = figure_path(s, name, f'{tag}_{_suffix(s, args)}')
                if args.skip_existing and path.exists():
                    continue
                save(uplot.figure(e, view, args.only), path)
        if args.grid and len(embs) > 1:
            for view in views:
                path = figure_path(s, 'grids', f'{"+".join(args.embedding)}_{view}_{_suffix(s, args)}'.replace('{', '').replace('}', ''))
                save(uplot.grid(embs, view, f'session {s.info.session} · {view}'), path)


def _safe(text):
    return ''.join(c if c.isalnum() else '_' for c in text)[:40]


def cmd_behaviour(args):
    """figures/<session>/behaviour/trials.png: no embedding and no bin size involved."""
    from .plots.behaviour import behaviour_figure
    from .plots.common import figure_path
    from .session import Session
    for info in config.resolve_sessions(args.session):
        s = Session(info.session)
        fig, _, _ = behaviour_figure(s, 10, 4.5, 200, title=f'session {info.session} ({info.date}) · {len(s.trials)} trials')
        path = figure_path(s, 'behaviour', 'trials', suffix='.png')
        fig.savefig(path)
        print(f'  wrote {path.relative_to(config.ROOT)}')


def cmd_jumps(args):
    from .analyses import jumps
    from .embed import embed
    from .plots import analyses as ap
    from .plots.common import figure_path, save
    threshold = args.threshold if args.threshold is not None else config.params()['jumps']['threshold']
    pages = []                                         # (session, label, out, title): bar pages, written once every session is done
    for s in _sessions(args):
        e = embed(s, args.embedding, sigma_bins=args.sigma, subsample=args.subsample)
        steps = jumps.step_table(e)
        title = f'session {s.info.session} · {e.name} · {_suffix(s, args)}'
        out = ('jumps', e.name)
        save(ap.jump_histogram(steps, threshold, title), figure_path(s, *out, f'histogram_{_suffix(s, args)}'))
        save(ap.jump_map(s, steps, threshold, title), figure_path(s, *out, f'maze_{_suffix(s, args)}'))
        for label in args.by:
            summary = jumps.by_group(steps, s, label, threshold)
            summary.to_csv(figure_path(s, *out, f'by_{label}_{_suffix(s, args)}', suffix='.csv'), index=False)
            if label == 'graph_location':
                save(ap.graph_jump_map(s, summary, title), figure_path(s, *out, f'by_{label}_{_suffix(s, args)}'))
            else:                                      # the distances behind the bars, so the page can recount them
                floor, groups = jumps.group_distances(steps, s, label, threshold)
                _save_groups(figure_path(s, *out, f'by_{label}_{_suffix(s, args)}', suffix='.npz'), floor, groups)
                pages.append((s, label, out, title))
    done = set()
    for s, label, out, title in pages:                 # every session's saved distances, for the mean page
        name = f'by_{label}_{_suffix(s, args)}'
        by_session = {}
        for info in config.sessions():
            f = config.FIGURES / str(info.session) / Path(*out) / f'{name}.npz'
            if f.exists():
                by_session[info.session] = _load_groups(f)
        path = figure_path(s, *out, name)
        path.write_text(ap.jump_bars_page(by_session, s.info.session, label, threshold, title), encoding='utf-8')
        print(f'  wrote {path.relative_to(config.ROOT)}')
        if len(by_session) > 1 and (label, name) not in done:      # the mean over sessions: figures/all/..., once per figure
            done.add((label, name))
            path = config.FIGURES / 'all' / Path(*out) / f'{name}.html'
            path.parent.mkdir(parents=True, exist_ok=True)
            mean_title = f'sessions {", ".join(map(str, by_session))} · {title.split(" · ", 1)[1]}'
            path.write_text(ap.jump_bars_page(by_session, None, label, threshold, mean_title), encoding='utf-8')
            print(f'  wrote {path.relative_to(config.ROOT)} (mean of sessions {", ".join(map(str, by_session))})')


def _save_groups(path, floor, groups):
    codes = list(groups)
    np.savez(path, floor=floor, codes=np.array(codes), trials=np.array([groups[c]['trials'] for c in codes]),
             seconds=np.array([groups[c]['seconds'] for c in codes]),
             **{f'd{i}': groups[c]['distances'] for i, c in enumerate(codes)})


def _load_groups(path):
    z = np.load(path)
    groups = {c.item(): dict(trials=int(n), seconds=float(sec), distances=z[f'd{i}'])
              for i, (c, n, sec) in enumerate(zip(z['codes'], z['trials'], z['seconds']))}
    return float(z['floor']), groups


LDA_PAGES = {'valuable': 'lda_valuable', 'current': 'lda_current',      # page name -> embedding
             'valuable_2d': 'lda_valuable_2d', 'current_2d': 'lda_current_2d'}
LDA_COLOURS = [('current patch', 'current_patch'), ('valuable patch', 'block_patch'), ('time in session', 'session_minutes')]


def cmd_lda(args):
    """One page per continuous LDA (assets/lda) and session, with a dropdown for the colouring."""
    from . import lda
    from .embed import embed
    from .plots import umap as uplot
    from .plots.common import figure_path, save
    from .session import Session
    for info in config.resolve_sessions(args.session):
        s = Session(info.session, bin_ms=100)                 # the LDA files are on 100 ms bins
        if not lda.available(s):
            print(f'  session {info.session}: no file {lda.path(s).relative_to(config.ROOT)}, skipped')
            continue
        for page, name in LDA_PAGES.items():
            e = embed(s, name)
            what = page.replace('_2d', '')
            how = (f' · 2-D UMAP after {e.sigma_bins * 100:g} ms smoothing' if page.endswith('_2d') else '')
            title = f'session {info.session} ({info.date}) · LDA trained on the {what} patch{how} · {e.mask.sum()} bins, 100 ms'
            save(uplot.dropdown_figure(e, LDA_COLOURS, title), figure_path(s, 'lda', f'{page}_100ms'))


def cmd_jump_speed(args):
    from .analyses import jumps, speed
    from .embed import embed
    from .plots import analyses as ap
    from .plots.common import figure_path
    threshold = args.threshold if args.threshold is not None else config.params()['jumps']['threshold']
    for s in _sessions(args):
        e = embed(s, args.embedding, sigma_bins=args.sigma, subsample=args.subsample)
        t, v = speed.head_speed(s)
        r = speed.around_jumps(jumps.step_table(e), s, t, v, window_s=args.window)
        name = f'head_speed_around_jumps_{_suffix(s, args)}'
        np.savez(figure_path(s, 'jumps', e.name, name, suffix='.npz'), **r)     # for the all-sessions page
        path = figure_path(s, 'jumps', e.name, name)
        path.write_text(ap.jump_speed_page({s.info.session: r}, threshold, f'session {s.info.session} · {e.name} · {_suffix(s, args)}'),
                        encoding='utf-8')
        print(f'  wrote {path.relative_to(config.ROOT)}')
        last = (e.name, name, _suffix(s, args))
    # the mean over every session that has this figure's .npz: figures/all/jumps/<embedding>/head_speed_around_jumps_<bin>ms.html
    emb, name, suffix = last
    by_session = {}
    for info in config.sessions():
        f = config.FIGURES / str(info.session) / 'jumps' / emb / f'{name}.npz'
        if f.exists():
            z = np.load(f)
            by_session[info.session] = {k: z[k] for k in z.files}
    if len(by_session) > 1:
        path = config.FIGURES / 'all' / 'jumps' / emb / f'{name}.html'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(ap.jump_speed_page(by_session, threshold, f'sessions {", ".join(map(str, by_session))} · {emb} · {suffix}'),
                        encoding='utf-8')
        print(f'  wrote {path.relative_to(config.ROOT)} (mean of sessions {", ".join(map(str, by_session))})')


def cmd_onset_umap_speed(args):
    from .analyses import jumps, onset
    from .embed import embed
    from .plots import analyses as ap
    from .plots.common import figure_path, save
    for s in _sessions(args):
        e = embed(s, args.embedding, sigma_bins=args.sigma, subsample=args.subsample)
        r = onset.umap_speed_around(jumps.step_table(e), s, onset.detect(s)['onsets'], window_s=args.window)
        name = f'umap_speed_around_onsets_{_suffix(s, args)}'
        np.savez(figure_path(s, 'jumps', e.name, name, suffix='.npz'), **r)    # for the all-sessions page
        save(ap.onset_umap_speed_figure({s.info.session: r}, f'session {s.info.session} · {e.name} · {_suffix(s, args)}'),
             figure_path(s, 'jumps', e.name, name))
        last = (e.name, name, _suffix(s, args))
    # the mean over every session that has this figure's .npz: figures/all/jumps/<embedding>/umap_speed_around_onsets_<bin>ms.html
    emb, name, suffix = last
    by_session = {}
    for info in config.sessions():
        f = config.FIGURES / str(info.session) / 'jumps' / emb / f'{name}.npz'
        if f.exists():
            z = np.load(f)
            by_session[info.session] = {k: z[k] for k in z.files}
    if len(by_session) > 1:
        path = config.FIGURES / 'all' / 'jumps' / emb / f'{name}.html'
        path.parent.mkdir(parents=True, exist_ok=True)
        save(ap.onset_umap_speed_figure(by_session, f'sessions {", ".join(map(str, by_session))} · {emb} · {suffix}'), path)


def cmd_umap_vs_head_speed(args):
    from .analyses import jumps, speed
    from .embed import embed
    from .plots import analyses as ap
    from .plots.common import figure_path, save
    edges = np.arange(0, args.max + args.width / 2, args.width)
    for s in _sessions(args):
        e = embed(s, args.embedding, sigma_bins=args.sigma, subsample=args.subsample)
        r = speed.umap_by_head_speed(jumps.step_table(e), s, edges)
        name = f'umap_speed_by_head_speed_{_suffix(s, args)}'
        np.savez(figure_path(s, 'jumps', e.name, name, suffix='.npz'), **r)    # for the all-sessions page
        save(ap.umap_by_head_speed_figure({s.info.session: r}, f'session {s.info.session} · {e.name} · {_suffix(s, args)}'),
             figure_path(s, 'jumps', e.name, name))
        last = (e.name, name, _suffix(s, args))
    # the mean over every session that has this figure's .npz: figures/all/jumps/<embedding>/umap_speed_by_head_speed_<bin>ms.html
    emb, name, suffix = last
    by_session = {}
    for info in config.sessions():
        f = config.FIGURES / str(info.session) / 'jumps' / emb / f'{name}.npz'
        if f.exists():
            z = np.load(f)
            by_session[info.session] = {k: z[k] for k in z.files}
    if len(by_session) > 1:
        path = config.FIGURES / 'all' / 'jumps' / emb / f'{name}.html'
        path.parent.mkdir(parents=True, exist_ok=True)
        save(ap.umap_by_head_speed_figure(by_session, f'sessions {", ".join(map(str, by_session))} · {emb} · {suffix}'), path)


def cmd_jump_raster(args):
    from .analyses import jumps
    from .embed import embed
    from .plots import analyses as ap
    import os
    from pathlib import Path
    from .plots.common import figure_path
    from .session import Session
    from .video.render import find_video, frame_geometry
    from .video.panels import embedding_trail_s
    from .labels import TRIAL_TYPES
    p = config.params()
    bins = args.bins or [10, p['bin_ms']]
    sigmas = [int(x) if float(x).is_integer() else x for x in (args.sigmas or [p['sigma_bins']])]   # 2, not 2.0: the fit cache is keyed on it
    # default: only params sigma_bins, the fit the jump_review videos are drawn from, so no sigma slider
    threshold = args.threshold if args.threshold is not None else p['jumps']['threshold']
    ref_bin = p['bin_ms'] if p['bin_ms'] in bins else bins[0]
    ref_sigma = p['sigma_bins'] if p['sigma_bins'] in sigmas else sigmas[0]
    for info in config.resolve_sessions(args.session):
        fits = {}                                     # (bin, sigma) -> (session, steps, in-trial distances)
        for b in bins:
            s = Session(info.session, bin_ms=b)
            for sg in sigmas:
                e = embed(s, args.embedding, sigma_bins=sg, subsample=args.subsample)
                steps = jumps.step_table(e)
                fits[b, sg] = (s, steps, steps[steps.in_trial & (steps.trial > 0)].distance.to_numpy())
        # the reference fit starts at the threshold; every other fit at as many jumps
        ref_count = int((fits[ref_bin, ref_sigma][2] >= threshold).sum())
        for b in bins:
            s = fits[b, sigmas[0]][0]
            r_bar, kept = jumps.reward_split(s)
            dropped = len(s.trials) - len(kept)
            options = []
            for sg in sigmas:
                _, steps, d = fits[b, sg]
                if (b, sg) == (ref_bin, ref_sigma):
                    default, how = threshold, f'starts at the threshold {threshold:g}'
                else:
                    default = float(np.sort(d)[::-1][max(min(ref_count, len(d)) - 1, 0)])
                    how = (f'starts where it gives as many jumps ({ref_count}) as {ref_bin} ms, '
                           f'sigma {ref_sigma:g} at {threshold:g}')
                lo = min(float(np.percentile(d, 95)), default)
                hi = float(d.max())
                jt, _, _ = jumps.raster(steps, s, lo)
                options.append(dict(
                    label=f'{sg:g} bins ({sg * b:g} ms)', jumps=jt, lo=lo, hi=hi, default=default,
                    note=f'sigma {sg:g} bins: {len(d)} in-trial steps; its threshold runs from the 95th percentile '
                         f'of their distances ({lo:.3f}) to the largest ({hi:.3f}) and {how}.'))
                print(f'  {b} ms, sigma {sg:g}: {len(d)} steps, slider {lo:.3f}-{hi:.3f}, starting at {default:.3f}')
            panel = dict(
                name=f'{args.embedding} · {b} ms bins'
                     f'{f" · sigma {sigmas[0]:g} bins ({sigmas[0] * b:g} ms)" if len(sigmas) == 1 else ""}'
                     f'{f" · fitted on every {args.subsample}th bin" if args.subsample else ""}'
                     f' · reward at {r_bar:.3f}',
                r_bar=r_bar, n_trials=len(kept), trial_range=(int(s.trials.trial.min()), int(s.trials.trial.max())),
                start=sigmas.index(ref_sigma), sigmas=options,
                blocks=jumps.block_bands(s),
                trial_types=dict(names={int(k): v for k, v in TRIAL_TYPES.items()},
                                 of={int(a): int(b) for a, b in zip(s.trials.trial, s.trials.trial_type)}))
            print(f'  {b} ms: mean reward fraction {r_bar:.3f}, {dropped} trial(s) left out')
            path = figure_path(s, 'jumps', args.embedding, f'raster_{b}ms', suffix='.html')
            # the session video clicks seek in: jump_review, this embedding and bin size, default sigma
            found = find_video(s, 'jump_review', args.embedding, name=args.video if len(bins) == 1 else None)
            if found:                          # where each jump's two bins land in a video frame
                geo = frame_geometry(s, 'jump_review', args.embedding, embed_kwargs=dict(sigma_bins=None, subsample=None))
                for o in panel['sigmas']:
                    j = o['jumps']
                    for key, pts in (('e', geo['embedding']), ('m', geo['maze'])):
                        for end, rows in (('0', j.bin.to_numpy()), ('1', j.bin.to_numpy() + 1)):
                            xy = pts[rows] if pts is not None else np.full((len(j), 2), np.nan)
                            j[f'{key}{end}x'], j[f'{key}{end}y'] = xy[:, 0], xy[:, 1]
            make = (f'python -m maze_umap video jump_review --session {info.session} --embedding {args.embedding} '
                    f'--bin {b} --start 0 --duration {int(np.ceil(s.trials.end.max()))}{" --fps 25" if b < 40 else ""}')
            if found:
                vpath = found['path']
                panel['video'] = dict(src=Path(os.path.relpath(vpath, path.parent)).as_posix(), name=vpath.name,
                                      start=found['start'], length=found['length'], fps=found['fps'], bin_s=b / 1000,
                                      size=list(geo['size']), rects=geo['rects'],
                                      same_fit=sigmas == [p['sigma_bins']], hold=embedding_trail_s(b), sigma=f'{p["sigma_bins"]:g} bins ({p["sigma_bins"] * b:g} ms)')
                print(f'  video: {vpath.name} (from {found["start"]} s, {found["length"]} s long, {found["fps"]:g} fps)')
            else:
                panel['video'] = dict(missing=make)
                print(f'  no jump_review video for {b} ms; clicks will not play anything. Make one with:\n    {make}')
            path.write_text(ap.jump_raster_page(panel, f'session {info.session} · {b} ms · jumps through the trial'),
                            encoding='utf-8')
            print(f'  wrote {path}')


def cmd_pairs(args):
    from .analyses import pairs
    from .plots import analyses as ap
    from .plots.common import figure_path, save
    n = config.params()['pairs']['path_points']
    for s in _sessions(args):
        results = {}
        for source in [args.source] + ([args.compare] if args.compare else []):
            coords = pairs.coordinates(s, source, sigma_bins=args.sigma, subsample=args.subsample)
            trials, paths = pairs.trial_paths(s, coords, n)
            D = pairs.distance_matrix(paths)
            results[source] = (trials, D)
            np.savez(figure_path(s, 'pairs', f'{source}_{_suffix(s, args)}', suffix='.npz'), trials=trials, distances=D, paths=paths)
            save(ap.pair_heatmap(s, trials, D, args.by, f'session {s.info.session} · {source} · {len(trials)} trials'),
                 figure_path(s, 'pairs', f'{source}_by_{args.by}_{_suffix(s, args)}'))
        if args.compare:
            (ta, Da), (tb, Db) = results[args.source], results[args.compare]
            common = np.intersect1d(ta, tb)
            ia, ib = np.searchsorted(ta, common), np.searchsorted(tb, common)
            Da, Db = Da[np.ix_(ia, ia)], Db[np.ix_(ib, ib)]
            fig, rho = ap.pair_scatter(Da, Db, args.source, args.compare, f'session {s.info.session}')
            save(fig, figure_path(s, 'pairs', f'{args.source}_vs_{args.compare}_{_suffix(s, args)}'))
            pairs.rank_disagreement(common, Da, Db).to_csv(
                figure_path(s, 'pairs', f'{args.source}_vs_{args.compare}_rank_disagreement_{_suffix(s, args)}', suffix='.csv'), index=False)
            print(f'  session {s.info.session}: {args.source} vs {args.compare} Spearman rho {rho:.3f} over {len(common)} trials')
        if args.by_ports:
            for source, (trials, D) in results.items():
                pc = pairs.port_categories(s, trials, D)
                tag = f'{source}_by_ports_{_suffix(s, args)}'
                pc.to_csv(figure_path(s, 'pairs', tag, suffix='.csv'), index=False)
                n = pc[['trial_1', 'trial_2']].stack().nunique()
                save(ap.pair_categories_box(pc, pairs.CATEGORIES, f'session {s.info.session} · {source} · '
                                            f'trial pairs by start and end port ({n} trials)'),
                     figure_path(s, 'pairs', tag))
                summary = pc.groupby('category').distance.agg(['count', 'mean', 'median']).reindex(pairs.CATEGORIES)
                print(f'  session {s.info.session} · {source}: pair distance by start / end port')
                print('    ' + summary.round(3).to_string().replace('\n', '\n    '))


def cmd_warp(args):
    from .analyses import warp
    from .embed import TooSmall, embed
    from .embeddings import expand
    from .plots import analyses as ap
    from .plots.common import figure_path, save
    n = config.params()['warp']['warp_bins']
    for s in _sessions(args):
        for name in expand([args.embedding], s):
            try:
                e = embed(s, name, sigma_bins=args.sigma, subsample=args.subsample)
            except TooSmall as err:
                print(f'  skipped: {err}')
                continue
            trials, warped, pre = warp.warp_trials(s, e, n)
            means = warp.group_means(s, trials, warped, args.by)
            save(ap.warp_figure(e, means, args.by, pre, f'session {s.info.session} · {name} · {len(trials)} trials'),
                 figure_path(s, name, f'warp_by_{args.by}_{_suffix(s, args)}'))


def cmd_video(args):
    from .video.render import render
    trials = tuple(int(x) for x in args.trials.split('-')) if args.trials else None
    for s in _sessions(args):
        render(s, args.layout, start=args.start, duration=args.duration, trials=trials, frame_time=args.frame,
               embedding=args.embedding, view=args.view, preview=args.preview,
               embed_kwargs=dict(sigma_bins=args.sigma, subsample=args.subsample), fps=args.fps)


def cmd_ports(args):
    """A video of a run of consecutive trials. A trial's end port is its labelled port
    (trials.port); its start port is the previous trial's port."""
    from .video.render import render
    for s in _sessions(args):
        trials = s.trials.trial.to_numpy()
        n = min(args.n_trials, len(trials))
        if args.first_trial is not None:
            if args.first_trial not in trials:
                raise SystemExit(f'session {s.info.session} has no trial {args.first_trial}')
            i = int(np.flatnonzero(trials == args.first_trial)[0])
            how = 'given'
        else:
            i = int(np.random.default_rng(args.seed).integers(0, len(trials) - n + 1))
            how = f'random start, seed {args.seed}'
        run = trials[i:i + n]
        print(f'session {s.info.session}: trials {run[0]}-{run[-1]} ({len(run)} in a row; {how})')
        render(s, 'port_check', trials=(int(run[0]), int(run[-1])), preview=args.preview)


def cmd_sweep(args):
    from .analyses import jumps
    from .embed import TooSmall, embed
    from .embeddings import expand
    from .plots import analyses as ap
    from .plots import umap as uplot
    from .plots.common import figure_path, save
    from .session import Session
    p = config.params()
    bins = args.bins or [args.bin or p['bin_ms']]
    sigmas = args.sigmas or [p['sigma_bins']]
    views = args.view or ['session_time']
    for info in config.resolve_sessions(args.session):
        sessions = {b: Session(info.session, bin_ms=b) for b in bins}
        first = sessions[bins[0]]
        for name in expand(args.embedding, first):
            cells = []
            for b in bins:
                for sg in sigmas:
                    title = f'{b} ms bins, sigma {sg:g} ({b * sg:g} ms)'
                    try:
                        e = embed(sessions[b], name, sigma_bins=sg, subsample=args.subsample)
                    except TooSmall as err:
                        print(f'  {title}: skipped ({err})')
                        e = None
                    cells.append((title, e))
            # a 2D sweep is a grid, bin sizes down the rows; a 1D sweep runs in rows of up to 5
            n_cols = len(sigmas) if len(bins) > 1 and len(sigmas) > 1 else min(len(cells), 5)
            tag = (f'{name}_b{"-".join(map(str, bins))}_s{"-".join(f"{x:g}" for x in sigmas)}'
                   f'{"_sub" + str(args.subsample) if args.subsample else ""}')
            for view in views:
                save(uplot.sweep_page(cells, view, f'session {info.session} · {name} · {view}', n_cols),
                     figure_path(first, 'sweeps', f'{tag}_{view}'))
            steps = [(t, jumps.step_table(e).distance.to_numpy()) for t, e in cells if e is not None]
            if steps:
                save(ap.step_histograms(steps, f'session {info.session} · {name}'),
                     figure_path(first, 'sweeps', f'{tag}_step_distances'))


STANDARD_EMBEDDINGS = ['full', 'correct_rewarded', 'patch_{p}_all', 'patch_{p}_post', 'decision_region',
                       'correct', 'incorrect', 'value_units']


def cmd_viewer(args):
    from .plots.viewer import build, link
    build()
    for figure in args.link or []:
        link(figure)


def cmd_sync(args):
    from .sync import sync
    sync(dry_run=args.dry_run)


def cmd_all(args):
    from .fetch import fetch, is_fetched
    for info in config.resolve_sessions(args.session):
        if not is_fetched(info):
            fetch(info)
    base = dict(session=args.session, bin=args.bin, sigma=args.sigma, subsample=args.subsample)
    t0 = time.time()
    cmd_umap(argparse.Namespace(**base, embedding=STANDARD_EMBEDDINGS, view=None, only=None, grid=False,
                                skip_existing=True))
    cmd_umap(argparse.Namespace(**base, embedding=['patch_{p}_all'], view=['valuable_patch', 'trial_type'],
                                only=None, grid=True, skip_existing=True))
    cmd_jumps(argparse.Namespace(**base, embedding='full', by=['trial_type', 'graph_location'], threshold=None))
    cmd_pairs(argparse.Namespace(**base, source='full', compare='maze', by='trial_type', by_ports=False))
    cmd_warp(argparse.Namespace(**base, embedding='full', by='trial_type'))
    cmd_warp(argparse.Namespace(**base, embedding='patch_{p}_all', by='trial_type'))
    print(f'all done in {time.time() - t0:.0f} s')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m maze_umap', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)

    def common(p, fit=True):
        p.add_argument('--session', nargs='+', default=None, help='session number(s), date(s) or "all" (default)')
        p.add_argument('--bin', type=int, default=None, help='bin size in ms (default params.yaml)')
        if fit:
            p.add_argument('--sigma', type=float, default=None, help='smoothing in bins (default params.yaml)')
            p.add_argument('--subsample', type=int, default=None, help='fit on every k-th bin, transform the rest')
        return p

    p = sub.add_parser('fetch', help='download from DataJoint')
    p.add_argument('--session', nargs='+', default=None)
    p.add_argument('--force', action='store_true', help='download again even if cached')
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser('check', help='sanity checks')
    p.add_argument('--session', nargs='+', default=None)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser('list', help='list labels, embeddings, views, layouts, sessions')
    p.add_argument('what', nargs='?', choices=['labels', 'embeddings', 'views', 'layouts', 'sessions'])
    p.set_defaults(func=cmd_list)

    p = common(sub.add_parser('umap', help='embedding figures'))
    p.add_argument('embedding', nargs='+')
    p.add_argument('--view', nargs='+', help='view(s) or label(s) to colour by (default: a standard set)')
    p.add_argument('--only', help='extra bin filter, e.g. at_trial_port')
    p.add_argument('--grid', action='store_true', help='also draw the embeddings side by side per view')
    p.add_argument('--skip-existing', action='store_true')
    p.set_defaults(func=cmd_umap)

    p = sub.add_parser('behaviour', help="every trial's port and the rolling performance, one PNG per session")
    p.add_argument('--session', nargs='+', default=None, help='session number(s), date(s) or "all" (default)')
    p.set_defaults(func=cmd_behaviour)

    p = common(sub.add_parser('jumps', help='jump analysis'))
    p.add_argument('embedding')
    p.add_argument('--by', nargs='+', default=['trial_type'], help='label(s) to count jumps by, e.g. trial_type graph_location')
    p.add_argument('--threshold', type=float)
    p.set_defaults(func=cmd_jumps)

    p = sub.add_parser('lda', help='one 3D page per continuous LDA (assets/lda), colour picked from a dropdown')
    p.add_argument('--session', nargs='+', default=None, help='session number(s), date(s) or "all" (default)')
    p.set_defaults(func=cmd_lda)

    p = common(sub.add_parser('jump-speed', help='mean head speed around jumps vs around any step, with a threshold slider'))
    p.add_argument('embedding')
    p.add_argument('--threshold', type=float, help='where the slider starts (default params jumps.threshold)')
    p.add_argument('--window', type=float, default=3.0, help='seconds either side of the jump (default 3)')
    p.set_defaults(func=cmd_jump_speed)

    p = common(sub.add_parser('onset-umap-speed', help='mean UMAP trajectory speed around movement onsets'))
    p.add_argument('embedding')
    p.add_argument('--window', type=float, default=3.0, help='seconds either side of the onset (default 3)')
    p.set_defaults(func=cmd_onset_umap_speed)

    p = common(sub.add_parser('umap-vs-head-speed', help='mean UMAP trajectory speed in each head-speed bin'))
    p.add_argument('embedding')
    p.add_argument('--width', type=float, default=10.0, help='head-speed bin width, pixels/s (default 10)')
    p.add_argument('--max', type=float, default=300.0, help='last bin edge, pixels/s (default 300)')
    p.set_defaults(func=cmd_umap_vs_head_speed)

    p = sub.add_parser('jump-raster', help='jumps per trial on warped time (split at the mean reward), one page per bin size, with sigma and threshold sliders')
    p.add_argument('embedding')
    p.add_argument('--session', nargs='+', default=None)
    p.add_argument('--bins', nargs='+', type=int, help='bin sizes in ms, one page each (default: 10 and params bin_ms)')
    p.add_argument('--threshold', type=float, help='where the default bin size slider starts (default params jumps.threshold)')
    p.add_argument('--sigmas', nargs='+', type=float, help='smoothing widths in bins, one sigma-slider stop each (default: params sigma_bins only, '
                        'the fit the videos use; give several to get the slider back)')
    p.add_argument('--video', help='link this jump_review video (file name in figures/<session>/videos/) instead of '
                                   'the longest one; needs a single --bins')
    p.add_argument('--subsample', type=int, default=None, help='fit on every k-th bin, transform the rest')
    p.set_defaults(func=cmd_jump_raster)

    p = common(sub.add_parser('pairs', help='trial pair distances'))
    p.add_argument('source', help="an embedding name or 'maze'")
    p.add_argument('--compare', help="a second source, e.g. maze")
    p.add_argument('--by', default='trial_type', help='trial label to sort the matrix by')
    p.add_argument('--by-ports', action='store_true',
                   help='also box-plot pair distances by same start port / same end port / both / neither')
    p.set_defaults(func=cmd_pairs)

    p = common(sub.add_parser('warp', help='time-warped mean trajectories'))
    p.add_argument('embedding')
    p.add_argument('--by', default='trial_type')
    p.set_defaults(func=cmd_warp)

    p = common(sub.add_parser('video', help='render a video'))
    p.add_argument('layout')
    p.add_argument('--start', type=float, help='window start, session seconds')
    p.add_argument('--duration', type=float, help='window length in seconds (default 60)')
    p.add_argument('--trials', help='a trial range, e.g. 40-55')
    p.add_argument('--frame', type=float, help='write one PNG at this session time instead')
    p.add_argument('--embedding', help='fills $embedding in the layout')
    p.add_argument('--view', help='fills $view in the layout')
    p.add_argument('--preview', action='store_true', help='half size, every other frame')
    p.add_argument('--fps', type=float, help='frames per second, still real time: a frame every k-th bin '
                                             '(default: every bin, 1000 / bin ms)')
    p.set_defaults(func=cmd_video)

    p = common(sub.add_parser('ports', help="one video of a run of trials, with each trial's start and end port"),
               fit=False)
    p.add_argument('--n-trials', type=int, default=10, help='how many consecutive trials the video covers (default 10)')
    p.add_argument('--seed', type=int, default=0, help='random seed for where the run starts (default 0)')
    p.add_argument('--first-trial', type=int, help='start the run at this trial instead of a random one')
    p.add_argument('--preview', action='store_true', help='half size, every other frame')
    p.set_defaults(func=cmd_ports)

    p = sub.add_parser('sweep', help='one embedding across smoothing widths and/or bin sizes, side by side')
    p.add_argument('embedding', nargs='+')
    p.add_argument('--session', nargs='+', default=None)
    p.add_argument('--sigmas', nargs='+', type=float, help='smoothing widths in bins (default: params sigma_bins)')
    p.add_argument('--bins', nargs='+', type=int, help='bin sizes in ms (default: params bin_ms)')
    p.add_argument('--bin', type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument('--view', nargs='+', help='view(s) to colour by, one page each (default: session_time)')
    p.add_argument('--subsample', type=int, default=None, help='fit on every k-th bin, transform the rest')
    p.set_defaults(func=cmd_sweep)

    p = common(sub.add_parser('all', help='the standard figures for every session (no videos)'))
    p.set_defaults(func=cmd_all)

    p = sub.add_parser('viewer', help='rebuild figures/viewer.html: every figure, flip between sessions')
    p.add_argument('--link', nargs='+', metavar='FIGURE',
                   help='also write figures/links/<figure>.html, a page that opens the viewer on FIGURE '
                        '(a path below figures/, e.g. 26/jumps/full/raster_10ms.html), for linking from slides')
    p.set_defaults(func=cmd_viewer)

    p = sub.add_parser('sync', help='rebuild the viewer and mirror figures/ to params drive_figures (the shared drive)')
    p.add_argument('--dry-run', action='store_true', help='list what would be copied and deleted, change nothing')
    p.set_defaults(func=cmd_sync)

    args = ap.parse_args(argv)
    args.func(args)
    if args.command not in ('fetch', 'check', 'list', 'viewer', 'sync'):    # keep the viewer's list of figures current
        try:
            from .plots.viewer import build
            build()
        except Exception as err:                                  # never fail a finished run over it
            print(f'  viewer not updated: {err}')
