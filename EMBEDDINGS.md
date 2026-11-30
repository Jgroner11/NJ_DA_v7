# Embeddings used in v5 and v6

Every UMAP fitted so far: which bins and units it was fitted on, and which labelings it was shown with. The label names are defined in `LABELINGS.md`.

## Shared settings

Every embedding below uses these unless its row says otherwise.

| Setting | Value |
|---|---|
| Units | Good + MUA, minus units with zero variance after smoothing |
| Bin size | 100 ms (v5, v6). v6 also fits every embedding at 10 ms. |
| Smoothing | Gaussian along time, sigma = 2 bins (200 ms at 100 ms bins, 20 ms at 10 ms bins), kernel ±3 sigma, normalised to sum 1 |
| Normalisation | Z-score each unit over the whole session (v5 `PREPROCESSING.md`) |
| UMAP | `n_neighbors=40, n_components=3, min_dist=0.1, metric='correlation'`, not seeded |
| Caching | Fitted models are cached in `.cache/umap_<hash>.joblib`, keyed by the input rows and parameters. Because UMAP isn't seeded, the cache is also what keeps an embedding the same from run to run. |
| Minimum size | A selection with fewer than 200 bins (5 × `n_neighbors`) is skipped |

## Embeddings by selection

"Fitted on" says which bins are rows of the fit. Every column (unit) is used unless noted.

| Name | Fitted on | Version | Shown with |
|---|---|---|---|
| **Full** | every bin of the session, gaps between trials included | v5 `umap_full`, v6 `umap_plots.py` (100 and 10 ms) | v5: plain + trail, time to nearest reward, port the mouse is at, alternation/depletion, session time, decision region highlighted, trial ends by trial type. v6: session time, port, port patch location, reward cycle, correctness, valuable patch, specific valuable patch (+ post); each on whole trials and at own trial's port only; reward transition in three windows around reward |
| **Correct rewarded** | bins of correct rewarded trials | v5 `umap_correct_rewarded` | the v5 video rows (plain, reward, port, alt/dep) |
| **Block N, correct rewarded** | correct rewarded & block N | v5 `umap_block_<N>_cr` | the v5 interactive plots (not in the video) |
| **Block N, all** | every bin of block N | v5 `umap_block_<N>_all` | the v5 interactive plots (not in the video) |
| **Patch P, correct rewarded** | correct rewarded & trial patch P | v5 `umap_patch_<P>_cr` | the v5 interactive plots |
| **Patch P, all** | every bin of the trials that ended at patch P, wherever the mouse is | v5 `umap_patch_<P>_all`, v6 `patch_umaps.py` (same selection) | v5: the video rows, session time, trial ends, trial videos, patch comparison. v6: valuable patch (with exploration trials highlighted) |
| **Patch P, identified** | trial patch P & patch identified (post) | v5 `umap_patch_<P>_identified` | v5 `patch_comparison.py`, beside Patch P, all |
| **Decision region** | bins with the head in the decision region | v5 `umap_decision_region` | the v5 video column "Region" |
| **Correct trials** | every bin of correct trials, rewarded or not | v6 `alternate_embeddings.py` | trials since discovery (pre trials solid orange) |
| **Correct trials, patch P** | correct trials at patch P | v6 `alternate_embeddings.py` | trials since discovery |
| **Incorrect trials** | every bin of incorrect trials, rewarded or not | v6 `alternate_embeddings.py` | valuable patch |
| **Value units** | every bin, but only the value-selected units (2026-05-17 only) | v6 `alternate_embeddings.py` | specific valuable patch (+ post) |

### Placing unfitted bins
In v5, every embedding the video shows other than Full also has a `_transformed` version: each bin it wasn't fitted on is placed into it with `UMAP.transform`. The video uses these to keep a trail in every panel, drawn in magenta where the bin wasn't part of the fit.

## Parameter sweeps

These are extra fits of the same selections at other settings, kept apart from the main outputs.

| Sweep | Embeddings | Settings swept | Shown with |
|---|---|---|---|
| v5 `bin_sigma_sweep.py` | Full, Patch P all | bin size × smoothing sigma (2D grid or 1D), both in ms, e.g. bins 25–400, sigmas 10–300 | time to nearest reward |
| v6 `smoothing_sweep.py` | Full | smoothing sigma at one bin size (default 10 ms bins) | session time, valuable patch; distance histogram per sigma |

## Analyses built on an embedding

These aren't new fits; they take one of the embeddings above as input.

| Analysis | Embedding | What it does |
|---|---|---|
| v5 `warp.py` | Full, Patch P all | Warps each trial's trajectory onto a fixed number of bins, split at the reward time; plots the mean trajectory of each trial type |
| v5 `trial_pairs.py` | Full, and maze position for comparison | Resamples each trial's path by distance travelled; computes pairwise distances between trials |
| v5 `trial_ends.py` | Full, Patch P all | Each trial's last bin with the whole trial as a trail, sorted by trial type |
| v6 `distance_on_maze.py` | Full | Distance from each bin's point to the next ("jumps"); big jumps plotted at head position on the maze |
| v6 `jumps_by_trial_type.py` | Full | Jumps counted per trial type (total, per trial, per second) |
| v6 `jumps_on_graph.py` | Full | Jumps counted per NaviGraph node and edge |
