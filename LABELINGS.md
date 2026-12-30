# Labelings used in v5 and v6

Every way bins or trials have been labelled so far, either to colour an embedding or to choose which bins an embedding is fitted on. Labels were computed in MATLAB (v5 `embedding_and_labels.m`, v6 `export_bins.m`) from the reduced .mat files. The last column says what each one needs from DataJoint in v7.

## Building blocks

Many labels below are built from these.

| Term | Definition | DataJoint source |
|---|---|---|
| Trial | A behaviour trial, numbered by `SessionTrial`. A bin belongs to a trial if it falls between the trial's start and start + duration. Bins in the gaps between trials get no trial (code 0 / NaN). | `exp2.SessionTrial` (`start_time`). Duration from `TrackingTrial.tracking_duration`. |
| Port | The port (1–8) a trial ended at. | `mazeBPOD.Reward.port_number` |
| Patch | A pair of neighbouring ports: patch 1 = ports 1–2, 2 = 3–4, 3 = 5–6, 4 = 7–8. A trial's patch is `ceil(port / 2)`. | derived from port |
| Block | A run of consecutive trials with the same rewarded pair (`CorrectBlock`, e.g. `56` = ports 5 and 6). | `mazeBPOD.Block` lists each block's two ports, but not which trials belong to it, so that has to be worked out. |
| Correct | The trial's port is in its block's rewarded pair. | derived from block + port (DataJoint stores no correctness column) |
| Rewarded | Reward duration above 0.2 ms. | `Reward.reward_size` |
| Reward size | Reward duration rounded to whole ms: 30 ms (large) or 15 ms (small) in every session checked. | `Reward.reward_size` |
| Patch identified / discovery | A block's patch counts as identified after its **third correct rewarded trial**. That trial and every earlier one in the block are *pre*, every later one is *post*. The count restarts each block. v5 calls this "identification", v6 calls it "discovery"; it's the same rule. | derived |
| Perseveration | A pre trial at the **previous** block's rewarded patch, never the current block's own patch. | derived |
| Reward time | When the reward came, or would have come for an unrewarded trial: trial start + time in trial. | `Reward.reward_relative_time` (the start of the reward; the .mat used start + size, about 15–30 ms later) |

## Trial-level categorical labels

Each trial gets one code, which is copied to every bin of that trial. Bins between trials get 0.

| Label | Codes | Definition | Used in |
|---|---|---|---|
| **Trial type** | 1 pre rewarded · 2 pre perseveration · 3 pre exploration · 4 post correct rewarded large · 5 post correct rewarded small · 6 post omission · 7 post exploration · 8 post wrong rewarded | The unified 8-way type; see v5 `TRIAL_TYPES.md`. Pre: any rewarded trial is 1; unrewarded is 2 at the previous block's patch, otherwise 3. Post: split by correct/incorrect, rewarded/unrewarded, and reward size. | v5 `trial_type.csv` (warp means, trial ends, info panel); v6 `trial_type_per_bin` (jumps by trial type) |
| **Reward cycle** | 1 rewarded 30 ms · 2 rewarded 15 ms · 3 unrewarded right after a 15 ms trial at the same port (licking on after depletion) · 4 other unrewarded | The previous trial only counts if it is the session's real previous trial, not one before a gap. | v6 `reward_per_bin`, `umap_reward_cycle` |
| **Correctness** | 1 correct rewarded · 2 correct unrewarded · 3 incorrect rewarded · 4 incorrect unrewarded | Correct × rewarded. | v6 `correct_per_bin`, `umap_correctness`. v5 kept correct and rewarded as two 0/1 columns. |
| **Correct rewarded** | 0/1 | Correct and rewarded. Mostly used to choose which bins an embedding is fitted on. | v5 `correct.csv` & `rewarded.csv` |
| **Valuable patch** | 1 pre (not perseveration) · 2 perseveration · 3 post at the correct patch · 4 post at an incorrect patch, with a later trial in the same block back at the correct patch · 0 post exploration that never returns | Rewarded or not doesn't matter here, except for deciding when the patch was discovered. | v6 `valuable_per_bin`, `umap_valuable_patch`, alternate and patch UMAPs |
| **Specific valuable patch** | P = 1–4: post, in a block whose correct patch is P (wherever the mouse is) · 4 + P: perseveration at patch P · 0 otherwise | Valuable patch, split by which patch is valuable. | v6 `specific_per_bin`, `umap_specific_valuable_patch` (+ `_post` variant: post only, correct trials in the patch colour, returning exploration in a lighter tint) |
| **Reward transition** | Up: 1 none→30 · 2 none→15 · 3 15→30. Down: 4 30→none · 5 15→none · 6 30→15. 0: unchanged, first trial, or after a gap | How a trial's reward changed from the previous trial's. Plotted only on bins in a window around the trial's reward (−3→0 s, 0→2 s, −3→2 s). | v6 `transition_per_bin`, `transition/` plots |
| **Alternation / depletion** | 1 alternation · 2 depletion · 0 other | The trial and the previous one are both correct rewarded, in the same block, at the block's pair. An alternation switched between the two ports; a depletion went back to the same one. In every session checked, alternation = large reward and depletion = small. | v5 `alternation_depletion.csv`, the video's alt/dep row |
| **Patch identified** | 0/1 | Post vs pre (see building blocks). | v5 `patch_identified.csv` (selects the `patch_<P>_identified` embeddings) |
| **Trial patch** | 1–4 | The patch of the port the trial ended at, on every bin of the trial wherever the mouse is. Chooses the bins for the per-patch embeddings. | v5 `patch_id.csv`, v6 `trial_patch_per_bin` |
| **Trial port** | 1–8 | The trial's own port, on every bin of the trial. | v5 `trial_port.csv` |
| **Block id** | 1…n | The block each bin falls in, gaps between trials included. | v5 `block_id.csv` (selects the block embeddings) |
| **Trials since discovery** | 1, 2, … (0 for pre trials) | A post trial's place among its block's post trials, correct or not. Shown on a continuous colour scale. | v6 `trial_since_discovery_per_bin`, `umap_correct_trial_since_discovery` |

## Time labels (continuous, per bin)

| Label | Definition | Used in |
|---|---|---|
| **Time to nearest reward** | Signed seconds to the nearest rewarded trial's reward, in any block: negative before, positive after. Colour scale clipped to ±3 s. | v5 `time_nearest_reward.csv`, the video's reward row, bin/sigma sweeps |
| **Nearest reward size** | Size (ms) of the reward that time-to-nearest-reward is measured against. | v5 `reward_size_ms.csv`, the reward display |
| **Time to own trial's reward** | Seconds from a bin to its own trial's reward time (negative before), NaN between trials. Chooses the windows for the transition plots. | v6 `time_to_trial_reward` |
| **Reward time** | The bin's trial's reward time on the session clock. Used as the "lick" that the warping splits each trial at. | v5 `reward_time.csv` (warp) |
| **Session time** | Minutes into the session. | v5 `umap_<name>_session_time`, v6 `umap_session_time`, smoothing sweep |

## Position labels (per bin, from tracking)

| Label | Definition | DataJoint source | Used in |
|---|---|---|---|
| **Head position** | Headstage x, y, interpolated onto bin centres through frames with likelihood ≥ 0.85. NaN between trials. | `TRACKING.VideoBodypartTrajectTrialRaw` (`headstage`) | v5 `head_positions.csv`, v6 `head_x/head_y` (maze panel, distance on maze) |
| **Port the mouse is at** | 1–8 if the head is within 10 px of that port's centre, otherwise 0. Port centres are worked out per session as the mean head position at reward time over every trial at that port. | head position + `Reward` | v5 `port_ids.csv`, v6 `port_per_bin`, `umap_port` |
| **Port patch location** | The patch of the port the mouse is at. | derived | v6 `umap_port_patch_location` |
| **At own trial's port** | 1 where the port the mouse is at equals the trial's own port. Drives v6's `at_port/` plots, which colour only these bins. | derived | v5 `at_trial_port.csv`, v6 `at_trial_port` |
| **Decision region** | Head y between two fixed pixel rows (260 and 600 px) of the blackout frame. | head position (the pixel rows are per camera setup) | v5 `in_decision_region.csv` (selects an embedding, and is used to highlight bins) |
| **Graph node / edge** | The NaviGraph node or edge the mouse is at in a bin's frame. | `TRACKING.VideoGraphLocation` | v6 `graph_occupancy.py`, `jumps_on_graph.py` |

## Unit labels

| Label | Definition | Used in |
|---|---|---|
| **Unit group** | Only good and MUA units are kept; units with zero variance after smoothing are dropped. | v5 and v6, every embedding. DataJoint: `EPHYS_TEST.Unit.unit_quality` |
| **Value-selected units** | Units listed in `data/raw/<date>_value_selected_unit_PSTHs.csv`, which exists only for 2026-05-17. | v6 `umap_value_units_*`. This CSV isn't in DataJoint. |
