# Model card: Kabosu-0.8M

## What it is

A frozen encoder for multichannel recordings of physical systems. **Kabosu-0.8M = Kabosu-0M plus a trained network of 813,536
parameters.** Kabosu-0M is the part without training (62 statistics and a compact version of Hydra, parts 2 and 3 below; see
`MODEL_CARD_Kabosu-0M.md`). Per channel Kabosu-0.8M returns 254 values:

1. **KabosuNet readout (128).** A 4-block, 2-head, width-128 patch Transformer (16-sample patches, attention across channels
   and time, a 41-tap convolutional branch of 32 channels) with **813,536 trained parameters**. Pretrained from scratch,
   16,000 steps, by masked-patch reconstruction, prediction of an EMA teacher's latents, KoLeo spreading, a 64-step
   forecasting head and an augmentation contrast term. The embedding is the time mean of the second block.
2. **62 level statistics.** Fixed formulas on the raw window (levels, recency, spread, quantiles, slopes, differences,
   position, moments, autocorrelation, zero crossings, 16 band powers). No parameters.
3. **Compact Hydra (64).** Soft counts of the winning kernel among fixed random dilated kernels (2 groups x 4 kernels,
   dilations 1, 2, 4, 8, on the standardised signal and its difference), after Hydra (Dempster, Schmidt and Webb, 2023). **144 random weights, fixed, never trained**,
   stored in the weights file.

Counting only the first part, the model is about 25 times smaller than Saturn-20M (813,536 against 20.78M trained
parameters). Parts 2 and 3 carry part of the score; the controls below measure how much.

## Results on CAFE (46 datasets)

Status: self-reported, not submitted to the CAFE leaderboard. CAFE's rules of 16 December 2026 ask for one forward pass and
features from the network's own layers; this encoder does not meet them, so comparisons with listed models are not like for like.

CAFE has three tasks: C, classification (19 datasets, balanced accuracy); A, anomaly identification (12 datasets, VUS-PR); FE, forecasting events
(15 datasets, AUROC). Every metric is chance-normalised, and ALL is the mean of the three task scores. EMA: exponential moving average;
KoLeo: a regulariser that spreads embeddings apart; Hydra: competing random convolutional kernels (Dempster, Schmidt and Webb, "Hydra: competing convolutional
kernels for fast and accurate time series classification", Data Mining and Knowledge Discovery 37, 1779-1805, 2023). "Saturn-20M", "-10M" and "-1M" are the
released Saturn rows of the CAFE leaderboard.

Scores are chance-normalised, in points, with the 95% interval of the 10,000 shared test-material draws. The submitted model is
seed 17, scored from the packaged encoder in a clean environment (`results/comparison.md` has every table, `results/comparison.json` the numbers).

| model | ALL | C | A | FE |
|---|---|---|---|---|
| **Kabosu-0.8M (submitted)** | **74.71** [74.21, 75.17] | 84.72 | 65.32 | 74.10 |
| Kabosu-0.8M retrained from the released script | 74.65 [74.14, 75.11] | 84.63 | 65.30 | 74.04 |
| Kabosu-0M (no network) | 73.41 [72.92, 73.87] | 83.31 | 63.50 | 73.43 |
| Saturn-20M (released) | 74.33 [73.80, 74.82] | 84.08 | 65.92 | 72.99 |
| Saturn-10M (released) | 74.08 | 83.81 | 65.93 | 72.49 |
| Saturn-1M (released) | 73.37 | 82.44 | 65.49 | 72.19 |

*Table last updated: 16 December 2026.*

Difference to the released Saturn rows (ours minus Saturn, points):

| | ALL, same test-material draws | ALL, datasets resampled too | C | A | FE |
|---|---|---|---|---|---|
| vs Saturn-20M | +0.38 [+0.07, +0.68] | +0.38 [-0.20, +0.97], "practically equal" | +0.64 [+0.31, +0.97] | -0.60 [-1.34, +0.20] | +1.11 [+0.69, +1.47] |
| vs Saturn-10M | +0.64 [+0.32, +0.94] | +0.64 [+0.05, +1.22], "unresolved" | +0.90 | -0.61 | +1.61 |
| vs Saturn-1M | +1.34 [+1.03, +1.65] | +1.34 [+0.62, +2.11], "better" | +2.28 | -0.17 | +1.91 |

The released model is training seed 17, chosen before the evaluation. Two other seeds scored within 0.15 points of it in an
earlier scoring.

**Without the network.** Kabosu-0M, the statistics and Hydra alone, scores 73.41: these give most of the 74.71, and the
trained network adds 1.3 points.

**What can be claimed.** The encoder is level with Saturn-20M (+0.38, the interval excludes 0 only when the datasets are held
fixed), with about 25 times fewer trained parameters (813,536 against 20.78M, a factor of 25.5; the factor compares the trained network
only). It is not shown to be better than Saturn-20M. On the anomaly task the difference is -0.60 [-1.34, +0.20]: the interval is too wide
to separate a loss of 0.6 points from zero. Against Saturn-1M the difference is +1.34 [+0.62, +2.11] with the datasets resampled. Part of the
score comes from parameter-free statistics and fixed random kernels, as Kabosu-0M shows. The verdict labels ("practically equal", "unresolved",
"better") are those printed by CAFE's `cafe.stats.compare`.

## Cost

- **Parameters:** 813,536 trained, plus 144 fixed random Hydra weights (stored in the weights file); the 62 statistics have none.
  Of the 813,536, the embedding uses 416,608: blocks 3 and 4, the final norm and the mask token serve pretraining only.
  Saturn-20M has 20.78M trained parameters (about 25 times more).
- **Embedding width:** 254 per channel (128 network + 62 statistics + 64 Hydra); a recording with C channels gives 254 C values.
- **Weights file:** 3.26 MB (3.11 MiB, `model.safetensors`); peak process memory of the measurement 1.4 GB.
- **Time per window** (milliseconds, median, `scripts/measure_cost.py`, RTX 5070 laptop GPU, torch 2.11 + CUDA 13):

| window (channels x samples) | CPU 1 thread, batch 1 / 64 | CPU 4 threads, batch 1 / 64 | GPU, batch 1 / 64 | GPU peak memory, batch 64 |
|---|---|---|---|---|
| 4 x 512 | 4.8 / 3.8 | 3.4 / 1.6 | 2.2 / 0.6 | 73 MB |
| 8 x 2048 | 38.3 / 42.3 | 19.3 / 19.0 | 8.6 / 7.2 | 133 MB |

These timings are medians of 30 calls (batch 1) or 10 calls (batch 64) after 5 warm-up calls. They were taken on 2026-12-16 with no other job running on the 24-core laptop (1-minute load average 1.5 and 1.7 at the start of the two runs;
the 5-minute average was still 6 because of earlier jobs); other machines will differ. `results/cost_threads1.json` and `cost_threads4.json` hold the raw numbers and the load at the start.

## Training data

Synthetic series (85% of each batch) and FactoryNet robot simulations (15%). The original run was also given Tennessee Eastman
process runs (planned share 15%), but their episodes are 512 steps long and the training script keeps only episodes of at least 576
steps (512 of context plus 64 of future), so none reached training; the 15% fell to synthetic data. We found this when we replayed
the run. The released code no longer reads these data, and the model is unchanged. Retraining seed 17 with the released code gives a model that scores 74.65 against 74.71 for the released
weights (training on a GPU is not bit-reproducible).
The robot simulations come from Forgis's own public FactoryNet dataset (the `simulations_*` subset, MIT); the same dataset
also holds real AURSAD recordings, and AURSAD is a CAFE dataset, so the loader accepts the simulations source only and
none of the real recordings is used. All robot episodes in our two shards are labelled `ur5_isaac` (simulated UR5). The CAFE dataset UR5E comes from a UR5e, a robot of the same
family; the overlap is the robot model only, and the trained model has no advantage there (59.37, against 59.29 without the network).
No CAFE recording and no Saturn weight is used. Details: `TRAINING_DATA_AUDIT.md`.

## Design history and limits

- The readout block, the fusion with the statistics, the Hydra setting and whole-recording input were chosen on the 21
  development datasets of our own split. One earlier variant was also scored on the 22 held-out datasets on 2026-12-12; the remaining 3
  datasets (the restricted ones) belong to neither split. The 46-dataset score is therefore not a clean held-out estimate of a design chosen blind.
- One training seed is released (seed 17); with three seeds spread over 0.14, differences below about 0.15 points cannot be
  told from seed variation.
- On the anomaly task (A) the point estimate is below Saturn-20M (-0.60) and the paired interval includes 0.
- The corpus files of the first run were lost and regenerated from the same sources. The replayed losses at steps 200,
  400, 600, 800 and 1,000 (of 16,000) stay within the bounds set before the replay (5% on the total, 10% on each term) of the original
  training log (`corpus/REPLAY_VERDICT.md`); this is consistent with the released weights having been trained on this corpus. The replay could not detect a missing FactoryNet shard; the identity of the data rests on file hashes, the
  pinned revision and dates (`corpus/MANIFEST.json`). Retraining seed 17 with the released script gives 74.65 (above).
- One dataset, `C/aursad095`, has a flat cross-validation curve in the head's choice of regularisation (two candidates differ by 0.00002 in
  CV accuracy in split 2) and scored between 0.700 and 0.721 in our runs when the features changed by up to 0.002 (GPU or CPU, thread count). Our cell is 0.7003; a reviewer on other hardware can see a different value there. Details and runs: `results/AURSAD095_NOTE.md`.
- Recordings shorter than 16 samples are refused. When a recording of fewer than 512 samples is not a multiple of 16, the
  network does not read its last samples (the statistics and Hydra do).
- Not tested: recordings sampled very differently from the CAFE windows, and any use outside embedding for a light head.

## Licence and contact

Code and weights: Apache-2.0 (`LICENSE`), copyright 2026 Gruzver Romario Phocco Cáceres. Third-party terms: `NOTICE.md`.
Contact: gruzver.phocco@pucp.edu.pe. Affiliation: Independent Researcher.
