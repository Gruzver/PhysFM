# The `aursad095` score changes with small differences in the features

**Observation.** The submitted cell of `C/aursad095` is 0.7003. The first scoring of the same weights (2026-12-12) gave 0.7102.
Of the 46 datasets, 43 are bit-identical between the two scorings; the other two that moved differ by less than 0.001.

**Cause.** The head of task C (`cafe/heads/c.py`) picks the logistic-regression strength C on a grid of 11 values by 5-fold CV accuracy
(a plain maximum, ties to the smaller C). On `aursad095` (1,500 recordings, 44 channels, 4 classes, 5 splits) the CV curve is flat: in split 2
the accuracies of C=0.01 and C=3.16 are 0.869196 and 0.869177 on the GPU features, and 0.869196 and 0.870295 on CPU features.
A change of the features of up to 0.002 in absolute value (largest difference between the GPU and the CPU features, from a different kernel or thread count) moves one CV prediction and the
winner changes from C=0.01 to C=3.16 for that split. The balanced accuracy of that split then moves by about 0.05-0.08 (splits 2 and 3 in the table below), and the chance-normalised dataset score by about 0.02 (2 points; points are 100 times the normalised score).
The runs below are consistent with this mechanism; the head, not a change of the encoder, decides the difference. Nothing in the encoder, the heads or the tolerance was changed.

**Runs** (release environment unless noted):

| run | embedding | worker processes | feature hash | chosen C per split | score |
|---|---|---|---|---|---|
| submitted cell | GPU | 22 | ca4c98e8c75bf24b | 3.16, 3.16, 0.01, 0.01, 0.032 | 0.700271 |
| R1 | GPU | 8 (`cafe verify` default) | ca4c98e8c75bf24b | same | 0.700271 |
| R2 | GPU | 22 | ca4c98e8c75bf24b | same | 0.700271 |
| R4 | GPU, environment of the first scoring: torch 2.11.0+cu128, frozen original encoder code | 8 | ca4c98e8c75bf24b | same | 0.700271 |
| R5 | as R4 with the CUDA libraries that existed on 2026-12-12 | 8 | ca4c98e8c75bf24b | same | 0.700271 |
| R3 | CPU, 2 threads | 8 | 269f8b98adafe295 | 3.16 in splits 0-3, 0.032 in split 4 | 0.721342 |
| R6 | CPU, 8 threads | 8 | (not hashed) | not run | 0.717677 |

So on this machine the GPU embedding is reproducible (same hash across worker counts, environments and library versions), the number of worker
processes has no effect, and the original code in the original environment now gives 0.7003 too. We could not reproduce 0.7102: the features of the first
scoring were not kept and no run today gives them. Its cause is therefore not shown; we only know that a dataset this close to a tie can change by 0.02
from a rounding change. A CPU embedding gives 0.718-0.721.

**Consequence for `cafe verify`.** `cafe verify` accepts a difference of 0.002 per dataset. On the machine of the evaluation (RTX 5070 Laptop GPU) the submitted cell is reproduced exactly.
A maintainer who embeds on another GPU or on a CPU may get 0.70-0.72 for `aursad095` and the check would fail for that dataset. The default check draws
2 of the 19 C datasets, so `aursad095` is drawn in about 10% of default checks; `cafe verify --all` always includes it. The other 45 datasets were
bit-identical or within 0.001 in our reruns (the CPU runs of the other datasets were not repeated).

**Decision.** The cells of the packaged run in the clean environment are submitted, not the older and higher 0.7102. The model, the heads and the
tolerance were not touched. The difference of 1.0 point on this dataset moves the C score by 0.05 points and ALL by 0.02 points.

**`cafe verify` on the evaluation machine (2026-12-16).** `cafe verify` at its default settings (8 workers, encoder loaded from `encoder.py` and the weights file) on
`aursad095`, `ElectricDevices`, `AsphaltPavementTypeCoordinates`, `UTAQ`, `minati_circuits` and `usgs_reach_v2_b`: 6 of 6 reproduce the submitted cells
with a difference of +0.00000. We chose these six on purpose (the three datasets that moved plus one per task); the default draw is random.
