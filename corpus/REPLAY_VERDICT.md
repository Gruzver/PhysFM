# Replay verdict: **MATCH**

Numbers are the worst relative deviation over the total and the five terms, divided by its bound (5% total, 10% terms): 1.00 = exactly at the bound.

- replay A vs train.json (original run): 200: 0.01  400: 0.04  600: 0.59  800: 0.83  1000: 0.27  -> within bound at all steps
- noise floor, A2 vs A (must be <= 0.33): 200: 0.00  400: 0.00  600: 0.00  800: 0.00  1000: 0.00  -> ok
- b1, one FactoryNet shard removed, vs A (needs > 1.00 at >= 2 steps): 200: 0.44  400: 0.26  600: 0.66  800: 1.30  1000: 0.57  -> NO POWER
- b2, TEP built with seed 18, vs A (needs > 1.00 at >= 2 steps): 200: 0.00  400: 0.00  600: 0.00  800: 0.00  1000: 0.00  -> NO POWER
- extra, seed 1 vs A (different seed, not different data): 200: 1.70  400: 17.45  600: 19.06  800: 1.71  1000: 2.45
- extra, seed 2 vs A (different seed, not different data): 200: 19.96  400: 2.28  600: 2.23  800: 0.84  1000: 1.41

Original replay within bound at all five steps: True. Power checks (report only): noise floor ok True, b1 False, b2 False; the first rule would have given: NO MATCH.

Rule (2026-12-15 12:52): within bound at all five steps -> submit the original seed-17 model; otherwise retrain and submit the retrained seed 17.

## How to read this verdict (added 2026-12-15, after the run)

- The replay is **consistent with** the original corpus; it does not prove it. Removing one of the two FactoryNet shards (b1) moved the losses by at most 1.30 of the bound at one step and less than 1 at the other four, so **the replay could not detect a missing shard**. The identity of the FactoryNet data therefore rests on the file hashes, the pinned revision and the dates in `corpus/MANIFEST.json`, not on the replay.
- b2 (Tennessee Eastman built with another seed) is identical to A to the last digit. The reason is that **no Tennessee Eastman episode ever enters a batch**: the episodes have 512 steps and the training script keeps only episodes of at least 576 steps (512 of context + 64 of future). Checked: robot training episodes kept 684 of 684 (759 in the two shards, 75 held out for validation), process episodes kept 0 of 672. The original `ssl_train.py` has the same filter. The pretraining data of v2 is therefore about 85% synthetic series and 15% FactoryNet simulations.
- The replay matches the original log although the Tennessee Eastman part never mattered; this is what the check can show, and no more.
