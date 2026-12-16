# Model card: Kabosu-0M

Kabosu-0M is a simple baseline for reference: it combines 62 simple statistics with a compact version of Hydra (Dempster,
Schmidt and Webb, 2023). It has 0 trained parameters, 144 fixed random numbers and no pretraining data, so there is nothing
to retrain.

**Kabosu-0.8M = Kabosu-0M plus a trained network of 813,536 parameters** (`MODEL_CARD.md`). Of the 254 values per channel of
Kabosu-0.8M, the last 126 are those of Kabosu-0M.

## What it computes

Per channel of a recording, 126 values:

1. **62 statistics.** Fixed formulas on the raw recording: levels, recency, spread, quantiles, slopes, differences,
   position, moments, autocorrelation, zero crossings and 16 band powers.
2. **64 Hydra counts.** Fixed random kernels of 9 taps compete in 2 groups of 4; per time step and group the kernel with the
   largest response adds that response to its count. Dilations 1, 2, 4 and 8, on the standardised signal and on its first
   difference. The 144 random numbers are written in `encoder.py`.

No weights file, no GPU. NaN and infinite values are replaced by the channel's mean.

## Results on CAFE (46 datasets)

Status: self-reported, not submitted to the CAFE leaderboard. CAFE's rules of 16 December 2026 ask for one forward pass and
features from the network's own layers; this encoder does not meet them, so comparisons with listed models are not like for like.

Scores are chance-normalised, in points. ALL is the mean of three tasks: C, classification (19 datasets); A, anomaly
identification (12); FE, forecasting events (15). The other rows are released rows of the CAFE leaderboard.

| model | ALL | C | A | FE |
|---|---|---|---|---|
| Kabosu-0M | 73.41 [72.92, 73.87] | 83.31 | 63.50 | 73.43 |
| Kabosu-0.8M | 74.71 [74.21, 75.17] | 84.72 | 65.32 | 74.10 |
| Saturn-20M | 74.33 [73.80, 74.82] | 84.08 | 65.92 | 72.99 |
| Saturn-1M | 73.37 | 82.44 | 65.49 | 72.19 |

*Table last updated: 16 December 2026.*

Paired differences in ALL, with the 95% interval of the shared test-material draws:

- against Saturn-20M: -0.92 [-1.28, -0.57], below;
- against Saturn-1M: +0.04 [-0.32, +0.39], level;
- against Chronos-2: +0.13 [-0.25, +0.44], level.

By task, the level score against Saturn-1M is a balance: classification +0.88 [+0.49, +1.26], forecasting events
+1.24 [+0.78, +1.67] and anomaly -2.00 [-2.88, -1.07].

In classification, MultiROCKET-Hydra, one of CAFE's references, scores 86.07 and is better than this baseline.

## How the setup was chosen

The statistics, the Hydra setting and whole-recording input were chosen on the 21 development datasets of our own split of
CAFE, so the score on those datasets is not a held-out estimate. The two groups separately:

| ALL | 21 development datasets | other 25 datasets |
|---|---|---|
| Kabosu-0M | 75.32 | 71.98 |
| Saturn-20M | 76.32 | 72.62 |
| Saturn-1M | 75.61 | 71.52 |

The other 25 are not fully blind either: one earlier variant of Kabosu-0.8M was scored once on 22 of them.

## Cost

Time per window in milliseconds (median, `scripts/measure_cost.py --baseline`, CPU only):

| window (channels x samples) | 1 thread, batch 1 / 64 | 4 threads, batch 1 / 64 |
|---|---|---|
| 4 x 512 | 1.3 / 0.7 | 1.3 / 0.5 |
| 8 x 2048 | 5.5 / 7.3 | 3.9 / 3.9 |

Peak process memory 0.7 GB. Measured on 2026-12-16 on the 24-core laptop, 1-minute load average 1.7 and 1.6 at the start of
the two runs (5-minute average about 5, from earlier jobs); other machines will differ. Raw numbers:
`results/cost_0M_threads1.json` and `results/cost_0M_threads4.json`.

## Reproduce

```bash
python scripts/build_baseline_encoder.py --name Kabosu-0M --out kabosu0m/encoder.py
cafe score --encoder kabosu0m/encoder.py          # needs the CAFE data
```

Checks of 2026-12-16 on the evaluation laptop (RTX 5070 Laptop, 24 cores):

- `cafe verify`, default settings: 6 of 6 datasets reproduce with a difference of 0.
- The features are byte-identical to those of the same encoder written as a control of Kabosu-0.8M (sample of all 46
  datasets and 7 complete ones).
- The encoder uses no GPU. Its Hydra sums do depend on the number of CPU threads, by at most 6e-8 in a feature. The head of
  the classification task is sensitive to this: between 2 threads and the default of 24, 7 of 19 classification scores
  differ, by up to 0.006 (`aursad095`; the others by at most 0.0012). The submitted cells use the default. A machine with
  another number of cores may therefore differ on `aursad095` by more than the 0.002 that `cafe verify` accepts.

## Credit

Hydra: A. Dempster, D. F. Schmidt and G. I. Webb, "Hydra: competing convolutional kernels for fast and accurate time series
classification", Data Mining and Knowledge Discovery 37, 1779-1805, 2023. doi:10.1007/s10618-023-00939-3, arXiv:2203.13652.
The implementation here is a small one of our own; it keeps only the winning (largest) response.

## Licence and contact

Code and weights: Apache-2.0 (`LICENSE`), copyright 2026 Gruzver Romario Phocco Cáceres. Third-party terms: `NOTICE.md`.
Contact: gruzver.phocco@pucp.edu.pe. Affiliation: Independent Researcher.
