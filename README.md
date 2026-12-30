# NJ_DA_v7: maze UMAP analysis from DataJoint

v7 reads everything from the lab's DataJoint database (no raw .mat files) and builds UMAP embeddings of the population activity, their figures, jump and trajectory analyses, and videos. Everything is one command-line tool:

```powershell
python -m maze_umap <command> [arguments]
```

`python -m maze_umap --help` and `python -m maze_umap <command> --help` print the options at any time.

## Setup

1. Open a terminal in this folder (`NJ_DA_v7`) and activate the conda env:
   ```powershell
   conda activate data-analysis
   ```
   Always run from an **activated** env: starting the env's `python.exe` directly leaves its DLL folder off PATH, and the UMAP fit crashes inside scipy.
2. Put the DataJoint credentials in `datajoint.json` here (copy it from v6; it is gitignored).
3. Download the sessions and check them:
   ```powershell
   python -m maze_umap fetch
   python -m maze_umap check
   ```

## Arguments most commands share

| Argument | Meaning | Examples |
|---|---|---|
| `--session` | which session(s); a DataJoint session number, a date, a recording name, or `all`. Default: every session in `sessions.txt` | `--session 26` · `--session 26 31` · `--session 2026-05-18` · `--session all` |
| `--bin` | bin size in ms (default `bin_ms` in `params.yaml`, 100) | `--bin 10` · `--bin 50` |
| `--sigma` | Gaussian smoothing width in bins (default `sigma_bins`, 2) | `--sigma 0` (none) · `--sigma 4` |
| `--subsample` | fit UMAP on every k-th bin and place the rest with `UMAP.transform`, for big fits (10 ms bins take hours otherwise) | `--subsample 10` |

`--bin`, `--sigma` and `--subsample` are part of each fit's cache key, so changing them fits a new embedding and keeps the old one. They are also in every output's filename: the bin size always (`_100ms`), a sigma when it differs from the default (`_100ms_s4`), and a subsampled fit (`_10ms_sub10`), so figures from different settings never overwrite each other.

## Commands

### `fetch`: download from DataJoint
```powershell
python -m maze_umap fetch                     # every session in sessions.txt (skips ones already fetched)
python -m maze_umap fetch --session 27
python -m maze_umap fetch --session 26 --force    # download again, e.g. after the database changed
```
Saves trials, blocks, units, spikes, headstage pose, NaviGraph visits and the maze image into `cache/raw/<session>/`. This is the only command that talks to the database.

### `check`: sanity checks
```powershell
python -m maze_umap check
python -m maze_umap check --session 31
```
Checks block assignment and trial-type counts against the values v5/v6 used, and that bins, spikes, head position, ports and graph locations line up.

### `list`: what's available
```powershell
python -m maze_umap list                # everything
python -m maze_umap list labels
python -m maze_umap list embeddings
python -m maze_umap list views
python -m maze_umap list layouts
python -m maze_umap list sessions
```

### `umap`: embedding figures
```
python -m maze_umap umap EMBEDDING [EMBEDDING ...] [--view VIEW ...] [--only QUERY] [--grid] [--skip-existing]
```
Fits (or loads from cache) each embedding and writes one interactive HTML per view.

```powershell
# the full embedding under the default views
python -m maze_umap umap full --session 26

# one embedding, chosen views
python -m maze_umap umap full --session 26 --view trial_type valuable_patch

# several embeddings at once
python -m maze_umap umap full correct_rewarded decision_region --session 26 --view trial_type

# {p} expands to patches 1-4, {b} to the session's blocks
python -m maze_umap umap "patch_{p}_all" --session 26 --view valuable_patch
python -m maze_umap umap "block_{b}_all" --session 27 --view trial_type

# the four patches side by side, one page per view
python -m maze_umap umap "patch_{p}_all" --session 26 --view valuable_patch trial_type --grid

# colour only some bins (everything else drawn pale): any pandas query on the bin labels
python -m maze_umap umap full --session 26 --view trial_type --only at_trial_port
python -m maze_umap umap full --session 26 --view reward_cycle --only "-3 <= time_to_trial_reward <= 0"
python -m maze_umap umap full --session 26 --view port --only "post and block == 2"

# any label works as a view, not just the named views
python -m maze_umap umap full --session 26 --view block graph_location_type head_y

# 10 ms bins, fitted on every 10th bin
python -m maze_umap umap full --session 26 --bin 10 --subsample 10 --view trial_type

# other smoothing
python -m maze_umap umap full --session 26 --sigma 4 --view session_time

# only make figures that don't exist yet
python -m maze_umap umap full "patch_{p}_all" --skip-existing
```
Without `--view`, it draws: `session_time`, `port`, `time_to_reward`, `trial_type`, `reward_cycle`, `correctness`, `valuable_patch`, `specific_valuable_patch`.

### `behaviour`: ports and performance through the session
```
python -m maze_umap behaviour [--session S ...]
```
Writes `figures/<session>/behaviour/trials.png`, the figure the videos show as their behaviour panel, without the current-trial line. Top: one circle per trial at the port it ended at, filled if rewarded and open if not. Bottom: the percentage of the last 20 trials that ended at a correct port, and that were rewarded. Blocks are shaded in their rewarded ports' colour. It uses no neural data, so there is no bin size. The drawing code, shared with the videos, is `maze_umap/plots/behaviour.py`.

### `jumps`: jump analysis
```
python -m maze_umap jumps EMBEDDING [--by LABEL ...] [--threshold T]
```
Measures the UMAP distance from each bin to the next (only between neighbouring bins that are both in the embedding). Writes a histogram, a map of the big jumps at head position on the maze, and jump counts, jumps per trial and jumps per second for each value of every `--by` label (figure + CSV).

The `by_<label>` pages have a **threshold slider** (logarithmic, starting at the threshold) that recounts the bars in the browser. When more than one session has a `by_<label>` page at that bin size, it also writes `figures/all/jumps/<embedding>/by_<label>_<bin>ms.html`: the same three charts averaged over those sessions, each session counting equally and drawn as a marker. Each label value's mean is over the sessions that have it. In the viewer it is the `all` button, after the sessions. The CSV is at the starting threshold. The `.npz` of the same name holds the step distances the page recounts from, so the mean page is rebuilt from every session's `.npz`; run all sessions together to keep it current.

```powershell
python -m maze_umap jumps full --session 26                                  # by trial type (default)
python -m maze_umap jumps full --session 26 --by trial_type graph_location   # graph_location: drawn on the maze
python -m maze_umap jumps full --session 26 --by valuable_patch port_at block --threshold 3
python -m maze_umap jumps patch_3_all --session 26 --by trial_type
python -m maze_umap jumps full --session 26 --bin 10 --subsample 10 --threshold 1
```
Default threshold: `jumps.threshold` in `params.yaml` (2).

### `jump-speed`: head speed around jumps
```
python -m maze_umap jump-speed EMBEDDING [--threshold T] [--window S]
```
Writes `jumps/<embedding>/head_speed_around_jumps_<bin>ms.html`: the mean headstage speed over jumps (pixels/s, ± SEM over trials: trials, not jumps, are the independent units, since jumps in one trial have overlapping windows) from `--window` seconds (3) before to after every in-trial jump, time 0 being the boundary between the jump's two bins. The dashed line is the session's mean speed over all in-trial time, for reference.

The threshold slider steps through one fixed grid shared by every session (`speed.THRESHOLDS`: 121 values, log-spaced from 0.05 to 50), so a value means the same in each session and the viewer can carry it across sessions. A session's slider only offers the thresholds from the 90th percentile of its in-trial step distances up to the last one that leaves at least 10 jumps. The y axis stays fixed as the slider moves; it fits the thresholds with at least 30 jumps, so the noisiest high ones can run off the top.

With more than one session, it also writes `figures/all/jumps/<embedding>/head_speed_around_jumps_<bin>ms.html` (the `all` button in the viewer): the mean over sessions of their speed curves, each session counting equally (no per-session lines), ± SEM over sessions (n = sessions, not jumps), with the dashed line at the mean of their mean speeds. Its slider only offers thresholds where every session has at least 10 jumps. It is built from the `head_speed_around_jumps_<bin>ms.npz` saved next to each session's page, so run all sessions together to keep it current.

Speed comes from the 40 fps tracking, not the bins, so it is the same at every bin size: frames under `tracking.min_likelihood` are dropped, gaps over 0.25 s are not bridged, and x and y are smoothed with a 100 ms Gaussian before differentiating (`analyses/speed.py`).

```powershell
python -m maze_umap jump-speed full --bin 100
python -m maze_umap jump-speed full --bin 10
```

### `onset-umap-speed`: UMAP speed around movement onsets
```
python -m maze_umap onset-umap-speed EMBEDDING [--window S]
```
The jump-speed plot flipped: writes `jumps/<embedding>/umap_speed_around_onsets_<bin>ms.html`, the mean UMAP trajectory speed (embedding distance between consecutive bins divided by the bin length, so 10 ms and 100 ms share units) from `--window` seconds (3) before to after every movement onset (`analyses/onset.py`, params `movement_onset`), ± SEM over trials. The dashed line is the mean in-trial UMAP speed. With more than one session it also writes `figures/all/jumps/<embedding>/umap_speed_around_onsets_<bin>ms.html`: the mean of the sessions' curves ± SEM over sessions, from the `.npz` saved next to each session's page.

```powershell
python -m maze_umap onset-umap-speed full --bin 100
python -m maze_umap onset-umap-speed full --bin 10
```

### `umap-vs-head-speed`: UMAP speed by head speed
```
python -m maze_umap umap-vs-head-speed EMBEDDING [--width W] [--max M]
```
Writes `jumps/<embedding>/umap_speed_by_head_speed_<bin>ms.html`: every in-trial UMAP step (consecutive bins) is paired with the head speed over the same interval (the clean speed, `analyses/speed.py`, averaged across the step from one bin centre to the next), the steps are binned by head speed (`--width` px/s wide, 10, from 0 to `--max`, 300), and each bin shows the mean UMAP speed (distance / bin length) ± SEM over trials (cluster-robust, trials as the units). Bins with steps from fewer than 10 trials are left out. With more than one session it also writes `figures/all/jumps/<embedding>/umap_speed_by_head_speed_<bin>ms.html`: the mean of the sessions' means ± SEM over sessions, only in bins every session has.

```powershell
python -m maze_umap umap-vs-head-speed full --bin 100
python -m maze_umap umap-vs-head-speed full --bin 10
```

### `jump-raster`: every jump through every trial
```
python -m maze_umap jump-raster EMBEDDING [--bins B ...] [--sigmas S ...] [--threshold T] [--subsample K]
```
One interactive page per bin size (default 10 ms and 100 ms). On each, every jump is a dot: x is warped time in the trial, y is the trial, and the colour is the jump's distance.

Time is warped in two parts so that every trial's reward lands at the same place. First, r̄ is the mean over trials of each trial's reward time as a fraction of its length (about 0.70 in session 26). Then each trial's start → reward is stretched onto 0 → r̄, and its reward → end onto r̄ → 1. A dotted line marks r̄. Grey bars underneath (right axis) are a histogram of the jumps over warped time: 20 bins split between before and after the reward in proportion, so none straddles r̄. They're recounted as the slider moves. Each block's rows sit on a pale band in the colour of its rewarded patch (`block_patch`; same patch colours as everywhere else). A dark horizontal line in each block sits just above its **first exploration trial**: the first trial after the block's first rewarded correct trial that ends outside the block's rewarded patch (a return to the previous block's patch counts). Blocks with no rewarded correct trial, or no exploration after it, have no line. Trials whose reward isn't strictly inside them can't be warped and are left out (the command prints how many). The jumps come from one UMAP fit, smoothed by `sigma_bins` in `params.yaml` (2 bins). That's the same fit the `jump_review` videos are drawn from, so a jump you click is a jump in the video's UMAP panel. Give `--sigmas` several widths (e.g. `--sigmas 0 0.5 1 2`) to get a **sigma** slider back, one UMAP fit per stop. Switching it keeps the number of jumps shown, since distances are on a different scale at each sigma. The **threshold** slider above the plot sets the jump threshold; the readout over its thumb gives the threshold, the number of jumps and jumps per trial. It is logarithmic and runs from the 95th percentile of that embedding's in-trial step distances to the largest. Distances at different bin sizes are not on the same scale, so the 100 ms page at sigma 2 starts at `jumps.threshold`, and every other bin size and sigma starts where it gives the same number of jumps.

```powershell
python -m maze_umap jump-raster full --session 26
python -m maze_umap jump-raster full --session 26 --bins 10 50 100
```
Every bin size × sigma is a UMAP fit (cached after the first run); 10 ms fits are slow without `--subsample`. Output: `figures/<session>/jumps/<embedding>/raster_10ms.html` and `raster_100ms.html` (needs internet: it loads plotly from the web).

**Click a jump to watch it.** The page fills the window: the raster (with its slider) on the left, and the video on the right. Drag the divider between them to resize. If the session has a `jump_review` video at that bin size, clicking a dot draws it much bigger and stops the video on the first frame that shows the jump. Marks are drawn over the video: in the UMAP panel, an open black equilateral triangle on the point before the jump, a corner pointing at the point after, which gets an open black circle. In the maze panel, only the after point gets a circle, black with a white outline. While the video plays (or you scrub it), every jump is marked the same way as the video reaches it, and stays marked for as long as it's in the UMAP trail (2 s at 10 ms). It's drawn bigger on the raster at the same time. A point outside its panel isn't drawn in the video, so its mark sits at the panel edge. **play from 3 s before** replays the lead-in (`VIDEO_LEAD_S` in `plots/analyses.py`). The line under the player gives the trial, the jump's session time and its distance, and the video's own info panel shows the same clock. The page finds the longest whole-window video for its embedding and bin size, fitted at the default sigma with no subsample (`jump_review_<embedding>_<start>s_<length>s_<bin>ms[_<fps>fps].mp4`). It links it by relative path, so keep `figures/<session>/` together. To link a particular video instead, such as a short test clip, pass `--video <file name>` with a single `--bins`. Clicking a jump the clip doesn't cover says so rather than seeking. Make the video first and then run `jump-raster`, which prints which video it linked, or the command to make one:

```powershell
python -m maze_umap video jump_review --session 26 --embedding full --bin 10 --start 0 --duration 5014 --fps 25
python -m maze_umap jump-raster full --session 26 --bins 10
```
The video's UMAP panel is the default-sigma fit (2 bins), the same fit the page uses by default. If you add other sigmas with `--sigmas`, their jumps still stop at the right moment but may not look like jumps in that panel.

### `pairs`: trajectory pairs
```
python -m maze_umap pairs SOURCE [--compare SOURCE] [--by LABEL] [--by-ports]
```
Resamples every trial's path by distance travelled (`pairs.path_points`, 100 points), computes the trial-by-trial distance matrix, and draws it sorted by a trial label. A source is an embedding name or `maze` (head position in pixels). With `--compare`, it also plots the two sources' distances against each other (Spearman rho) and writes the pairs whose closeness ranks disagree most to a CSV.

```powershell
python -m maze_umap pairs full --session 26
python -m maze_umap pairs full --compare maze --session 26
python -m maze_umap pairs maze --session 26 --by valuable_patch
python -m maze_umap pairs patch_3_all --compare maze --session 26 --by trial_type
python -m maze_umap pairs correct_rewarded --compare full --session 31
python -m maze_umap pairs full --session 26 --by-ports
```

`--by-ports` sorts every pair of trials into four groups by port: **same start only**, **same end only**, **same route** (same start and end) and **neither**. A trial's end port is its labelled port, and its start port is the previous trial's port; trials with no previous trial are left out. It draws one box of pair distances per group (`<source>_by_ports_<suffix>.html`), writes every pair with its ports, distance and group to a `.csv`, and prints the count, mean and median per group. With `--compare`, each source gets its own box plot. Pairs aren't independent (every trial is in hundreds of them), so this is a description, not a test.

### `warp`: time-warped mean trajectories
```
python -m maze_umap warp EMBEDDING [--by LABEL]
```
Warps every trial onto `warp.warp_bins` points split at its reward time, and draws the mean trajectory for each value of a trial label over the embedding.

```powershell
python -m maze_umap warp full --session 26
python -m maze_umap warp full --session 26 --by valuable_patch
python -m maze_umap warp "patch_{p}_all" --session 26 --by trial_type
```

### `video`: videos
```
python -m maze_umap video LAYOUT [--trials A-B | --start S --duration D | --frame T] [--embedding E] [--view V] [--preview] [--fps F]
```
Renders one frame per bin from a layout of panels (maze with trail, embeddings with trail, info text, behaviour raster). Choose the stretch of session by trial range, by time window in session seconds (default duration 60 s), or write a single still with `--frame`.

Videos always play in real time: one frame per bin is 10 fps at 100 ms bins and 100 fps at 10 ms bins. `--fps F` draws a frame only every k-th bin (k = bins per second / F, rounded) so the video runs at about F fps and is k times quicker to render and smaller. The trails are still drawn from every bin, so nothing between frames is lost. The file name gets `_<fps>fps`. Use it for 10 ms videos: `--fps 25` takes a quarter of the frames.

```powershell
# a trial range
python -m maze_umap video grid --session 26 --trials 40-55

# a time window
python -m maze_umap video grid --session 26 --start 4731 --duration 60

# a fast low-res check (half size, every other frame)
python -m maze_umap video grid --session 26 --trials 40-45 --preview

# a 10 ms video at 25 fps instead of 100 (every 4th bin), for checking jumps
python -m maze_umap video jump_review --session 26 --embedding full --bin 10 --start 0 --duration 5014 --fps 25

# moving / not moving and movement onsets to check by eye (params movement_onset), one frame per camera frame
python -m maze_umap video movement_state --session 26 --bin 25 --trials 31-90

# one PNG still, to check a layout
python -m maze_umap video grid --session 26 --frame 4750

# the slide-sized clip: maze + one embedding of your choice + behaviour
python -m maze_umap video trial_clip --session 26 --trials 40-55 --embedding patch_3_all --view valuable_patch
python -m maze_umap video trial_clip --session 26 --trials 40-55 --embedding full

# the four patch embeddings at once
python -m maze_umap video patches --session 26 --trials 100-130
```
Layouts live in `maze_umap/video/layouts/` (`grid`, `patches`, `trial_clip`, `port_check`, `jump_review`: three rows: the maze, enlarged, beside the info panel; one grey embedding on its own, large; a short behaviour strip). A layout can size any panel in units of `panel` px, e.g. `{panel: maze, w: 1.3, h: 1.1}` or `{embedding: full, w: 2.4, h: 1.6}`. In an embedding panel, bins that weren't part of the fit are placed with `UMAP.transform` and their trail dots are drawn in magenta. The trail is `video.trail_s` (12 s) long. Embedding panels can be given a shorter one per bin size with `video.embedding_trail_s`; it's 2 s at 10 ms, where 12 s is too cluttered.

### `ports`: where each trial starts and ends
```
python -m maze_umap ports [--n-trials N] [--seed S | --first-trial K] [--preview]
```
**A trial's end port is its labelled port** (`trials.port`, from `Reward.port_number`). **Its start port is the previous trial's port.** Neither needs its own column.

Renders one continuous `port_check` video of `--n-trials` trials in a row, starting at a random trial (`--seed`) or at `--first-trial`. Each frame shows the maze with the ports marked, a table of the current trial and its neighbours (start and end port), and the behaviour raster. Between trials the info panel shows `trial -` and the length of the gap.

```powershell
# 10 trials in a row from a random start, quick low-res video
python -m maze_umap ports --session 26 --n-trials 10 --preview

# a different random start
python -m maze_umap ports --session 26 --n-trials 5 --seed 3

# a chosen start: trials 40-59
python -m maze_umap ports --session 26 --n-trials 20 --first-trial 40
```

### `sweep`: compare smoothing widths and bin sizes
```
python -m maze_umap sweep EMBEDDING [EMBEDDING ...] [--sigmas S ...] [--bins B ...] [--view VIEW ...] [--subsample K]
```
Fits the embedding at every combination of `--sigmas` (smoothing, in bins) and `--bins` (bin size, in ms) and puts them side by side, one page per view: a row of cells (up to 5 per row) when only one list has several values, a grid with bin sizes down the rows when both do. It also writes one page overlaying each cell's distribution of step distances (bin to next bin). Each cell's title gives its smoothing in ms too (bin size × sigma).

```powershell
# smoothing sweep at the default 100 ms bins
python -m maze_umap sweep full --session 26 --sigmas 0 1 2 4 8

# coloured several ways, one page each
python -m maze_umap sweep full --session 26 --sigmas 0 1 2 4 8 --view session_time valuable_patch trial_type

# bin-size sweep at the default sigma
python -m maze_umap sweep full --session 26 --bins 50 100 200 400

# 2D: every bin size against every sigma
python -m maze_umap sweep full --session 26 --bins 50 100 200 --sigmas 1 2 4

# each patch's embedding, one page per patch
python -m maze_umap sweep "patch_{p}_all" --session 26 --sigmas 1 2 4 --view valuable_patch

# small bins need subsampled fits
python -m maze_umap sweep full --session 26 --bins 10 --sigmas 2 5 10 20 --subsample 10
```
Defaults: `--sigmas` is `sigma_bins` and `--bins` is `bin_ms` from `params.yaml`; `--view` is `session_time`. Pages go to `figures/<session>/sweeps/`, named by embedding, the values swept and the view, e.g. `full_b100_s0-1-2-4-8_session_time.html`. Each fit is cached on its own, so rerunning a sweep, or a wider one that includes the same settings, only fits what's new.

### `all`: the standard set
```powershell
python -m maze_umap all                       # every session
python -m maze_umap all --session 26
python -m maze_umap all --session 26 --bin 10 --subsample 10
```
Fetches anything missing, then makes:
- UMAP figures (default views) for `full`, `correct_rewarded`, `patch_{p}_all`, `patch_{p}_post`, `decision_region`, `correct`, `incorrect`, `value_units`;
- the patch grid under `valuable_patch` and `trial_type`;
- jumps on `full` by `trial_type` and `graph_location`;
- pairs `full` vs `maze`;
- warp of `full` and each patch by `trial_type`.

It skips UMAP figures that already exist. It makes no videos.

### `viewer`: browse figures and flip between sessions
```powershell
python -m maze_umap viewer
```
Open `figures/viewer.html` in a browser. On the left is every figure kind, grouped by folder, with the sessions that have it. Pick one and it shows on the right: HTML figures stay interactive, PNGs show as images and MP4s play. The session buttons (or ← / →) switch to the same figure in another session; sessions without it are greyed out. ↑ / ↓ move to the next figure in the list, and the filter box narrows the list (`raster 10ms`, `videos`). The keys work when the viewer, not the figure, has focus: click the bar or the list first. The bar links the file itself and any `.csv` of the same name.

**Thresholds carry over.** On a page with a threshold slider (`jumps by_<label>`, `jump-raster`), move the slider and then switch session: the next session opens at the same value (clamped to its slider's range). Each figure keeps its own value, so the 10 ms raster's threshold doesn't move the 100 ms one. The value lasts until you reload the viewer.

It copies nothing: it's one page that points at the files where they are. The same figure in different sessions is the same path below `figures/<session>/`. In names with a time window, trial range or frame time (videos and stills), those parts are ignored, so each session's `jump_review` video counts as one figure, and moving between sessions keeps the video's time. When a session has several (e.g. stills at different times), a dropdown picks one.

A page opened from disk can't list folders, so the viewer holds a list of the files. Every command that writes figures rebuilds it when it finishes; `viewer` rebuilds it on its own, e.g. after deleting figures.

To link a slide (or a Teams post) to one figure in the viewer, make a link page for it and link to that page:
```powershell
python -m maze_umap viewer --link 26/jumps/full/raster_10ms.html
```
It writes `figures/links/26_jumps_full_raster_10ms.html`, which opens the viewer on that figure and session. A link straight to `viewer.html#...` isn't safe: PowerPoint can drop everything after `#`.

### `sync`: mirror the figures to the shared drive
```powershell
python -m maze_umap sync              # rebuild the viewer, then mirror
python -m maze_umap sync --dry-run    # list what would change, change nothing
```
Copies `figures/` to `drive_figures` in `params.yaml` (`G:/Shared drives/FinkelsteinLab/People/JacobGroner/NJ_DA_v7/figures`), so another computer signed into the shared drive can open `viewer.html` there. It's a one-way mirror (`robocopy /MIR`): only new or changed files are copied, and files deleted from `figures/` are deleted from the drive copy too (Drive keeps them in its trash for 30 days). So `drive_figures` must be a folder of its own. Nothing is synced automatically: run it after making figures you want to show. In a deck saved in `JacobGroner/`, link to `NJ_DA_v7/figures/links/<page>.html` as a relative link, so it works whatever drive letter the other computer gives the shared drive.

## What you can pass

### Embeddings (`umap`, `jumps`, `pairs`, `warp`, `video --embedding`)
| Name | Fitted on |
|---|---|
| `full` | every bin of the session |
| `correct_rewarded` | bins of correct rewarded trials |
| `block_{b}_cr` / `block_{b}_all` | block b's correct rewarded bins / all its bins |
| `patch_{p}_cr` / `patch_{p}_all` / `patch_{p}_post` | trials at patch p: correct rewarded / all / after discovery |
| `decision_region` | bins with the head in the decision region |
| `correct` / `correct_patch_{p}` / `incorrect` | correct trials / correct trials at patch p / incorrect trials |
| `value_units` | every bin, only the value-selected units (2026-05-17 only) |
| `lda_valuable` / `lda_current` | not fitted: continuous LDA projections read from `assets/lda/` (see below; 100 ms bins, sessions that have a file) |
| `lda_valuable_2d` / `lda_current_2d` | 2-D UMAP of those projections, smoothed 500 ms first (see below) |

#### LDA embeddings
`assets/lda/<subject>_<YYYY-MM-DD>_continuousLDA.mat` (e.g. `NPC4_2026-05-17_continuousLDA.mat`, made in MATLAB outside this package) holds one struct, `proj`: `timeSec` (bin centres, 0.05, 0.15, … s), `valuableLocation` and `currentLocation`, each bins × 3. They are two LDAs, trained on which patch was valuable (each block has its own rewarding patch, our `block_patch`) and on which patch the mouse was in; 4 patches give 3 discriminant axes, LD1–LD3. `maze_umap/lda.py` reads the file for a session by its subject and date and checks `timeSec` against the session's bins, so they only load at `--bin 100`. The page to look at is made by `lda`: one 3D page per LDA and session, `figures/<session>/lda/valuable_100ms.html` and `current_100ms.html`, with a dropdown to colour the points by **current patch** (`current_patch`), **valuable patch** (`block_patch`) or **time in session** (`session_minutes`). The axes are named and kept to scale, since LDA distances mean something, and each patch's centroid is a black-edged diamond. Sessions without a file are skipped; drop the file in `assets/lda/` and rerun.

It also writes `valuable_2d_100ms.html` and `current_2d_100ms.html`, with the same dropdown: a 2-D UMAP of each projection (embeddings `lda_valuable_2d`, `lda_current_2d`). The projection is first smoothed in time with a Gaussian of `lda_umap.sigma_bins` (5 bins, 500 ms) and the UMAP uses euclidean distance (`lda_umap.umap` in `params.yaml`, on top of the usual `umap:` settings). Without the smoothing a 100 ms step in the LDA is about twice the distance to a bin's 40th neighbour, so the next bin is rarely its neighbour and trajectories in the 2-D map come out scattered; at 500 ms it is a neighbour about 85% of the time. The fit is cached in `cache/umap/` like the others.

```powershell
python -m maze_umap lda
```

`lda_valuable` / `lda_current` also work anywhere an embedding name does (`umap`, `jumps`, `jump-speed`, …) at `--bin 100`.

Use a number in place of `{p}` / `{b}` (`patch_3_all`) or keep the braces to run all of them; quote names with braces in PowerShell (`"patch_{p}_all"`).

### Views (`umap --view`, `video --view`)
`session_time`, `port`, `port_patch`, `time_to_reward`, `trial_type`, `reward_cycle`, `correctness`, `valuable_patch`, `specific_valuable_patch`, `specific_valuable_patch_post`, `alternation_depletion`, `trials_since_discovery`, `decision_region`, `block`, `graph_type`, and the at-port versions `trial_type_at_port`, `reward_cycle_at_port`, `correctness_at_port`, `valuable_patch_at_port`, `specific_valuable_patch_at_port`, and the reward-transition windows `transition_before`, `transition_after`, `transition_around`. In videos, `plain` draws the embedding in one grey.

Any label name also works as a view.

### Labels (`--view`, `--by`, and inside `--only` / embedding queries)
| Trial labels (copied to every bin of the trial) | Bin labels |
|---|---|
| `trial`, `port`, `patch`, `block`, `block_pair`, `block_patch`, `prev_block_patch`, `rewarded`, `reward_ms`, `large_reward`, `correct`, `correct_rewarded`, `post`, `perseveration`, `trial_type`, `reward_cycle`, `correctness`, `valuable_patch`, `specific_valuable_patch`, `specific_valuable_patch_post`, `reward_transition`, `alternation_depletion`, `trials_since_discovery`, `reward_time` | `time`, `in_trial`, `session_minutes`, `time_to_nearest_reward`, `time_to_trial_reward`, `head_x`, `head_y`, `port_at`, `port_patch_at`, `current_patch`, `at_trial_port`, `in_decision_region`, `graph_location`, `graph_location_type` |

`current_patch` is the patch the mouse is in, from the NaviGraph node or edge it is on: the maze is a binary tree, and each patch is one subtree below the first branch points (L10, L11, R10, R11); bins on the roots L0 / R0, the corridors from them and the bridge between the halves are 0. Which subtree is which patch is read from the ports the mouse visits in it.

`python -m maze_umap list labels` describes each one; `LABELINGS.md` gives the full definitions and where v5/v6 used them.

### `--only` and selection queries
These are pandas queries on the bin table: `and`, `or`, `not`, comparisons, parentheses. Examples: `at_trial_port`, `post and correct`, `trial_type in [4, 5]`, `block == 2`, `-3 <= time_to_trial_reward <= 0`, `graph_location_type == "node"`. Put queries with spaces or `<` / `>` in quotes.

## Settings (`params.yaml`)
Defaults for bin size, smoothing, UMAP parameters, the reward threshold, block length, tracking thresholds (likelihood, port distance, decision region rows), jump threshold, path/warp resolution, plot camera and point limits, and video panel size, trail length and per-embedding view angles.

## Where things go
| Folder | Contents |
|---|---|
| `figures/<session>/lda/` | `valuable_100ms.html`, `current_100ms.html`, and their 2-D UMAPs `valuable_2d_100ms.html`, `current_2d_100ms.html` (`lda`) |
| `figures/<session>/<embedding>/` | `<view>_<bin>ms.html`, `warp_by_<label>_<bin>ms.html` |
| `figures/<session>/grids/` | side-by-side embeddings (`--grid`) |
| `figures/<session>/sweeps/` | sigma / bin-size sweep pages and step-distance histograms |
| `figures/<session>/behaviour/` | `trials.png` (`behaviour`) |
| `figures/<session>/jumps/<embedding>/` | `histogram`, `maze`, `by_<label>` (`.html` + `.csv`) |
| `figures/<session>/pairs/` | distance matrices (`.npz`), heatmaps, comparisons, rank-disagreement `.csv` |
| `figures/<session>/videos/` | `.mp4` videos and `--frame` stills |
| `figures/viewer.html` | the figure viewer (`viewer`) |
| `figures/links/` | pages that open the viewer on one figure (`viewer --link`) |
| `cache/raw/<session>/` | what `fetch` downloaded |
| `cache/umap/`, `cache/counts/` | fitted UMAPs and spike counts (delete a file to force a refit / recount) |

## Adding things
| To add | Edit |
|---|---|
| a labeling | a function in `maze_umap/labels.py` with `@trial_label(...)` or `@bin_label(...)` |
| an embedding | one line in `EMBEDDINGS` in `maze_umap/embeddings.py` |
| a view | one line in `VIEWS` in `maze_umap/views.py` |
| a video layout | a `.yaml` file in `maze_umap/video/layouts/` |
| a camera angle | `plot.cameras` (figures) or `video.views` (videos, keyed `<embedding>_<bin>ms` or `<embedding>`) in `params.yaml` |

## Data notes
- **Blocks:** DataJoint stores each session's cycle of rewarded pairs but not which trials belong to each block, so the switches are placed from the rewards (`assign_blocks` in `labels.py`). This reproduces the recorded blocks of all three sessions exactly, and every trial label matches v6's.
- **Reward time:** DataJoint's `reward_relative_time` is the start of the reward; the .mat files used start + reward size (15–30 ms later).
- **Last trial:** each session's last trial has no reward row in DataJoint and is left out (410 / 430 / 351 trials).
- **Pose:** the headstage comes from `VideoBodypartTrajectTrialRaw`. For 2026-05-17 and 05-18 it is a different pose run from the one in the .mat files.
- `LABELINGS.md` and `EMBEDDINGS.md` describe the labelings and embeddings used in v5 and v6.
