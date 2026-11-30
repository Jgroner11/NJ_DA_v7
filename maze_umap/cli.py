"""python -m maze_umap <command> ...   (run from the NJ_DA_v7 folder)

    fetch                       download sessions from DataJoint into cache/raw/
    check                       sanity-check labels and alignment
    list [what]                 labels, embeddings, views, layouts, sessions
    umap EMB... [--view V...]   embedding figures (EMB may hold {p} / {b}, e.g. patch_{p}_all)
    jumps EMB [--by LABEL...]   step distances, jump map on the maze, jumps per label value
    pairs SOURCE [--compare S]  per-trial resampled paths and their pairwise distances
    warp EMB [--by LABEL]       mean time-warped trajectory per label value
    video LAYOUT [...]          an mp4 (or --frame PNG) from a layout of panels
    sweep EMB [--sigmas] [--bins]  one embedding across smoothing widths / bin sizes, side by side
    all                         every figure above for the standard set (no videos)

Every command takes --session (default: all sessions in sessions.txt) and --bin.
"""

import argparse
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


def cmd_jumps(args):
    from .analyses import jumps
    from .embed import embed
    from .plots import analyses as ap
    from .plots.common import figure_path, save
    threshold = args.threshold if args.threshold is not None else config.params()['jumps']['threshold']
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
            else:
                save(ap.jump_bars(summary, label, threshold, title), figure_path(s, *out, f'by_{label}_{_suffix(s, args)}'))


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
               embed_kwargs=dict(sigma_bins=args.sigma, subsample=args.subsample))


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
    cmd_pairs(argparse.Namespace(**base, source='full', compare='maze', by='trial_type'))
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

    p = common(sub.add_parser('jumps', help='jump analysis'))
    p.add_argument('embedding')
    p.add_argument('--by', nargs='+', default=['trial_type'], help='label(s) to count jumps by, e.g. trial_type graph_location')
    p.add_argument('--threshold', type=float)
    p.set_defaults(func=cmd_jumps)

    p = common(sub.add_parser('pairs', help='trial pair distances'))
    p.add_argument('source', help="an embedding name or 'maze'")
    p.add_argument('--compare', help="a second source, e.g. maze")
    p.add_argument('--by', default='trial_type', help='trial label to sort the matrix by')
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
    p.set_defaults(func=cmd_video)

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

    args = ap.parse_args(argv)
    args.func(args)
