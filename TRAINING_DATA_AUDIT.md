# Training-data audit

Written 2026-12-15 and 2026-12-16. The live FactoryNet card was re-read on 2026-12-16 (see the FactoryNet bullet in the overlap section); no open items remain in this file.

## Sources

| Source | Share of each batch | Version | Licence | Files (sha256 in `corpus/MANIFEST.json`) |
|---|---|---|---|---|
| Synthetic series (`kabosu.train.synth`) | 85% (70% planned + the 15% share of the process data, see below) | code of this repository | repository licence | none (generated on the fly) |
| FactoryNet robot simulations | 15% | Hugging Face `Forgis/FactoryNet`, revision `3bea3cfc10545d898604f93170108576fd46d518` (last change 2026-10-08) | MIT for `simulations_*` | `simulations_baseline_part_008.parquet`, `simulations_counterfactual_part_009.parquet` |
| Tennessee Eastman process | 0% (planned 15%) | Harvard Dataverse `doi:10.7910/DVN/6C3JR1`, version 1 (2017-07-06) | CC0 1.0 | `TEP_FaultFree_Training.RData`, `TEP_Faulty_Training.RData` |

## Overlap with the 46 CAFE sources (`cafe/datasets.json`)

- No CAFE recording is used. No CAFE dataset is a Tennessee Eastman or a FactoryNet simulation set.
- **FactoryNet as a whole contains real recordings, among them AURSAD, and AURSAD is a CAFE dataset (`aursad095`, Zenodo 4559556).** We use only the two `simulations_*` shards. They hold 859,947 rows, all with `dataset_source == "simulations"` (566,500 and 293,447 rows; 500 healthy and 259 faulted episodes). The released loader accepts that source only, and a test checks that it rejects any other source.
- Live card re-read 2026-12-16 (public page and API, read only; no data downloaded). Revision `3bea3cfc10545d898604f93170108576fd46d518`, last change 2026-10-08, equal to the pinned revision. Licence: per subset; laboratory and `simulations_*` are MIT (`aursad_*` CC BY 4.0, `voraus_*` CC BY-NC-SA 4.0, `cnc_*` follows its source), which matches the licence column above. The card says this snapshot carries the earlier Isaac Sim 4.5.0 synthetic campaign (`simulations_baseline_*`, 11 files, and `simulations_counterfactual_*`, 10 files), not the five-arm Isaac Sim 5.1 campaign (UR3, UR5, UR10, UR30, KR10; 41,744 episodes) that the paper reports and that was being uploaded; the real subsets are separate files. We use 2 of the 21 simulation files. The card does not name the robots of the 4.5.0 episodes; the data do: in both files we use, column `machine_type` is `ur5_isaac` in all 859,947 rows (566,500 rows and 500 episodes in `simulations_baseline_part_008`, 293,447 rows and 259 episodes in `simulations_counterfactual_part_009`), so the model has seen only one simulated UR5-type arm. The label does not say whether it is a UR5 or a UR5e. CAFE's restricted dataset `UR5E` comes from a robot of the same UR5 family; the match is by robot model only: the training data are simulations, and no CAFE recording was used. The card says that UR5, UR10 and UR30 exist only in simulation, that the validity gate favours detectable faults and that simulated motor current is not calibrated to the real robots; none of this changes our use, but the faults in the simulated part are easier to detect than real ones.
- `cafe check-submission` runs a text check of `pretraining_data` against CAFE names and sources; because the string names FactoryNet and AURSAD, the check may flag AURSAD. `cafe check-submission` passes and prints one note, "the pretraining data names CAFE sources (C/aursad095); to be reviewed before listing", as expected (2026-12-16).

## Other points

- No Saturn weights or outputs were used. The training code of the first prototype imported Saturn's package through a loader module; the release has its own loader.
- Design choices (readout, fusion, Hydra setting, whole recordings) were made on the 21 development datasets of our own split. One earlier variant of v2 (middle-block readout plus statistics, without Hydra) was also scored on the 22 held-out datasets on 2026-12-12; later choices used the development split only. Source: run records in the project.
- Reproducibility of the corpus: the original files of 2026-12-12 were lost with a temporary folder; they were downloaded again from the same sources (same byte sizes, checksums recorded). Replay verdict: MATCH, the replayed losses of seed 17 stay within the bounds of the original log at steps 200 to 1000 (`corpus/REPLAY_VERDICT.md`). The replay cannot detect a missing FactoryNet shard, so the identity of the data rests on the hashes, the pinned revision and the dates in `corpus/MANIFEST.json`.

## Tennessee Eastman data: downloaded, not trained on

The original run was given 672 training episodes of 512 steps. The training script keeps only episodes of at least
`CONTEXT + FUTURE = 576` steps, so it keeps 0 of the 672 (it keeps all 684 training robot episodes, 1,133 steps each; the two shards hold 759 episodes and the loader sets 75 aside for validation). The planned 15% share of
process data therefore becomes synthetic data. The original training script has the same filter, and the replay of the original run
(`corpus/REPLAY_VERDICT.md`) matches its log, so the released weights were trained without any Tennessee Eastman data.
We left code and model unchanged. The released code no longer downloads or reads these data; `corpus/MANIFEST.json` keeps their source and hashes as a record.
