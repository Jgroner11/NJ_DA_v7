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

### `jumps`: jump analysis
```
python -m maze_umap jumps EMBEDDING [--by LABEL ...] [--threshold T]
```
Measures the UMAP distance from each bin to the next (only between neighbouring bins that are both in the embedding). Writes a histogram, a map of the big jumps at head position on the maze, and jump counts, jumps per trial and jumps per second for each value of every `--by` label (figure + CSV).

```powershell
python -m maze_umap jumps full --session 26                                  # by trial type (default)
python -m maze_umap jumps full --session 26 --by trial_type graph_location   # graph_location: drawn on the maze
python -m maze_umap jumps full --session 26 --by valuable_patch port_at block --threshold 3
python -m maze_umap jumps patch_3_all --session 26 --by trial_type
python -m maze_umap jumps full --session 26 --bin 10 --subsample 10 --threshold 1
```
Default threshold: `jumps.threshold` in `params.yaml` (2).

### `pairs`: trajectory pairs
```
python -m maze_umap pairs SOURCE [--compare SOURCE] [--by LABEL]
```
Resamples every trial's path by distance travelled (`pairs.path_points`, 100 points), computes the trial-by-trial distance matrix, and draws it sorted by a trial label. A source is an embedding name or `maze` (head position in pixels). With `--compare`, it also plots the two sources' distances against each other (Spearman rho) and writes the pairs whose closeness ranks disagree most to a CSV.

```powershell
python -m maze_umap pairs full --session 26
python -m maze_umap pairs full --compare maze --session 26
python -m maze_umap pairs maze --session 26 --by valuable_patch
python -m maze_umap pairs patch_3_all --compare maze --session 26 --by trial_type
python -m maze_umap pairs correct_rewarded --compare full --session 31
```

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
python -m maze_umap video LAYOUT [--trials A-B | --start S --duration D | --frame T] [--embedding E] [--view V] [--preview]
```
Renders one frame per bin from a layout of panels (maze with trail, embeddings with trail, info text, behaviour raster). Choose the stretch of session by trial range, by time window in session seconds (default duration 60 s), or write a single still with `--frame`.

```powershell
# a trial range
python -m maze_umap video grid --session 26 --trials 40-55

# a time window
python -m maze_umap video grid --session 26 --start 4731 --duration 60

# a fast low-res check (half size, every other frame)
python -m maze_umap video grid --session 26 --trials 40-45 --preview

# one PNG still, to check a layout
python -m maze_umap video grid --session 26 --frame 4750

# the slide-sized clip: maze + one embedding of your choice + behaviour
python -m maze_umap video trial_clip --session 26 --trials 40-55 --embedding patch_3_all --view valuable_patch
python -m maze_umap video trial_clip --session 26 --trials 40-55 --embedding full

# the four patch embeddings at once
python -m maze_umap video patches --session 26 --trials 100-130
```
Layouts live in `maze_umap/video/layouts/` (`grid`, `patches`, `trial_clip`). In an embedding panel, bins that weren't part of the fit are placed with `UMAP.transform` and their trail dots are drawn in magenta.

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

Use a number in place of `{p}` / `{b}` (`patch_3_all`) or keep the braces to run all of them; quote names with braces in PowerShell (`"patch_{p}_all"`).

### Views (`umap --view`, `video --view`)
`session_time`, `port`, `port_patch`, `time_to_reward`, `trial_type`, `reward_cycle`, `correctness`, `valuable_patch`, `specific_valuable_patch`, `specific_valuable_patch_post`, `alternation_depletion`, `trials_since_discovery`, `decision_region`, `block`, `graph_type`, and the at-port versions `trial_type_at_port`, `reward_cycle_at_port`, `correctness_at_port`, `valuable_patch_at_port`, `specific_valuable_patch_at_port`, and the reward-transition windows `transition_before`, `transition_after`, `transition_around`. In videos, `plain` draws the embedding in one grey.

Any label name also works as a view.

### Labels (`--view`, `--by`, and inside `--only` / embedding queries)
| Trial labels (copied to every bin of the trial) | Bin labels |
|---|---|
| `trial`, `port`, `patch`, `block`, `block_pair`, `block_patch`, `prev_block_patch`, `rewarded`, `reward_ms`, `large_reward`, `correct`, `correct_rewarded`, `post`, `perseveration`, `trial_type`, `reward_cycle`, `correctness`, `valuable_patch`, `specific_valuable_patch`, `specific_valuable_patch_post`, `reward_transition`, `alternation_depletion`, `trials_since_discovery`, `reward_time` | `time`, `in_trial`, `session_minutes`, `time_to_nearest_reward`, `time_to_trial_reward`, `head_x`, `head_y`, `port_at`, `port_patch_at`, `at_trial_port`, `in_decision_region`, `graph_location`, `graph_location_type` |

`python -m maze_umap list labels` describes each one; `LABELINGS.md` gives the full definitions and where v5/v6 used them.

### `--only` and selection queries
These are pandas queries on the bin table: `and`, `or`, `not`, comparisons, parentheses. Examples: `at_trial_port`, `post and correct`, `trial_type in [4, 5]`, `block == 2`, `-3 <= time_to_trial_reward <= 0`, `graph_location_type == "node"`. Put queries with spaces or `<` / `>` in quotes.

## Settings (`params.yaml`)
Defaults for bin size, smoothing, UMAP parameters, the reward threshold, block length, tracking thresholds (likelihood, port distance, decision region rows), jump threshold, path/warp resolution, plot camera and point limits, and video panel size, trail length and per-embedding view angles.

## Where things go
| Folder | Contents |
|---|---|
| `figures/<session>/<embedding>/` | `<view>_<bin>ms.html`, `warp_by_<label>_<bin>ms.html` |
| `figures/<session>/grids/` | side-by-side embeddings (`--grid`) |
| `figures/<session>/sweeps/` | sigma / bin-size sweep pages and step-distance histograms |
| `figures/<session>/jumps/<embedding>/` | `histogram`, `maze`, `by_<label>` (`.html` + `.csv`) |
| `figures/<session>/pairs/` | distance matrices (`.npz`), heatmaps, comparisons, rank-disagreement `.csv` |
| `figures/<session>/videos/` | `.mp4` videos and `--frame` stills |
| `cache/raw/<session>/` | what `fetch` downloaded |
| `cache/umap/`, `cache/counts/` | fitted UMAPs and spike counts (delete a file to force a refit / recount) |

## Adding things
| To add | Edit |
|---|---|
| a labeling | a function in `maze_umap/labels.py` with `@trial_label(...)` or `@bin_label(...)` |
| an embedding | one line in `EMBEDDINGS` in `maze_umap/embeddings.py` |
| a view | one line in `VIEWS` in `maze_umap/views.py` |
| a video layout | a `.yaml` file in `maze_umap/video/layouts/` |
| a camera angle | `plot.cameras` (figures) or `video.views` (videos) in `params.yaml` |

## Data notes
- **Blocks:** DataJoint stores each session's cycle of rewarded pairs but not which trials belong to each block, so the switches are placed from the rewards (`assign_blocks` in `labels.py`). This reproduces the recorded blocks of all three sessions exactly, and every trial label matches v6's.
- **Reward time:** DataJoint's `reward_relative_time` is the start of the reward; the .mat files used start + reward size (15–30 ms later).
- **Last trial:** each session's last trial has no reward row in DataJoint and is left out (410 / 430 / 351 trials).
- **Pose:** the headstage comes from `VideoBodypartTrajectTrialRaw`. For 2026-05-17 and 05-18 it is a different pose run from the one in the .mat files.
- `LABELINGS.md` and `EMBEDDINGS.md` describe the labelings and embeddings used in v5 and v6.
