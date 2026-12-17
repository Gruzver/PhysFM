<p align="center">
  <img src="assets/kabosu-banner.jpg" alt="Kabosu, from PhysFM" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/Gruzver/Kabosu-0.8M"><img src="https://img.shields.io/badge/weights-Hugging_Face-222?style=flat-square" alt="weights"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-222?style=flat-square" alt="python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-222?style=flat-square" alt="Apache 2.0"></a>
  <a href="https://github.com/Forgis-Labs/CAFE"><img src="https://img.shields.io/badge/CAFE_scores-self--reported-222?style=flat-square" alt="CAFE scores: self-reported"></a>
</p>

# PhysFM

PhysFM is research towards a foundation model for physical systems. **Kabosu** is its family of small frozen
encoders: a recording with any number of channels goes in, one vector per recording comes out, and a light head (for example
logistic regression) does the task. They are a first step, not yet that foundation model.

[Models](#models) · [Quick start](#quick-start) · [Results](#results) ·
[Reproduce](#reproduce) · [Citation](#citation) · [License](#license)

## Models

| Model | What it is | Trained parameters | Values per channel | Card |
|---|---|--:|--:|---|
| **Kabosu-0.6M** (newest) | small Transformer alone, one forward pass | 615,008 | 256 | [card](kabosu-0.6M/README.md) |
| **Kabosu-0.8M** | small Transformer + 62 statistics + compact Hydra | 813,536 | 254 | [card](MODEL_CARD.md) |
| **Kabosu-0M** | 62 statistics + compact Hydra, no training | 0 | 126 | [card](MODEL_CARD_Kabosu-0M.md) |

Kabosu-0M is a simple baseline for reference. Kabosu-0.8M is Kabosu-0M plus a trained network. Hydra is the method of
[Dempster, Schmidt and Webb (2023)](https://doi.org/10.1007/s10618-023-00939-3). What the network was trained on:
[training data](TRAINING_DATA_AUDIT.md).

## Quick start

```bash
git clone https://github.com/Gruzver/PhysFM && cd PhysFM
uv sync
uv run python examples/embed.py
```

```python
import numpy as np
from kabosu import KabosuEncoder

encoder = KabosuEncoder.from_pretrained("weights")             # sha256 checked
x = np.random.randn(8, 3, 512).astype(np.float32)              # (recordings, channels, time), raw values
z = encoder.embed(x)                                           # (8, 762): 254 values per channel
```

Recordings need at least 16 samples and may have any number of channels. Missing values are filled with the channel mean.

## Results

[CAFE](https://github.com/Forgis-Labs/CAFE), 46 datasets, chance-normalised points. C: classification, A: anomaly
identification, FE: forecasting events.

| Model | Trained parameters | CAFE | C | A | FE |
|---|--:|--:|--:|--:|--:|
| **Kabosu-0.6M** | 0.62M | **74.82** | 84.00 | 67.15 | 73.30 |
| **Kabosu-0.8M** | 0.81M | **74.71** | 84.72 | 65.32 | 74.10 |
| Saturn-20M | 20.78M | 74.33 | 84.08 | 65.92 | 72.99 |
| Saturn-10M | 10.63M | 74.08 | 83.81 | 65.93 | 72.49 |
| **Kabosu-0M** | 0 | **73.41** | 83.31 | 63.50 | 73.43 |
| Saturn-1M | 0.97M | 73.37 | 82.44 | 65.49 | 72.19 |

*Table last updated: 17 December 2026.*

**Kabosu-0.6M** is a network alone and reads a recording in one pass. It is +0.49 points ahead of Saturn-20M on these 46 datasets, 95% interval [+0.19, +0.78]; [-0.34, +1.30]
when the datasets are resampled too, so it is not shown to be better in general. Its card, code and training script are in [kabosu-0.6M](kabosu-0.6M/README.md).

The rest of this page is about the two earlier models.

- **Kabosu-0.8M is level with Saturn-20M**, not shown to be better: +0.38 points, 95% interval [-0.20, +0.97] when the
  datasets are resampled ([+0.07, +0.68] with the datasets held fixed).
- **Most of the score comes without training:** the network adds 1.3 points to Kabosu-0M.
- **Not submitted to the CAFE leaderboard.** CAFE's rules of 16 December 2026 ask for one forward pass and features taken
  from the network's own layers. These encoders add fixed statistics and Hydra, and Kabosu-0.8M averages several passes on
  long recordings, so they fall outside those rules and the comparison above is not like for like.
- The scores were computed with CAFE's code on one laptop and have not been verified by its maintainers.

Full tables and per-dataset scores: [results/comparison.md](results/comparison.md).

## Reproduce

Run everything from the repository root. Scoring needs the CAFE data (about 5.7 GB); training needs one GPU.

### 1. Install and test

```bash
uv sync --extra cafe --extra train
uv run pytest
```

### 2. Score the released models on CAFE

```bash
uv run cafe download --accept-restricted        # once; 3 datasets have restrictive licences, printed on download

uv run python scripts/build_cafe_encoder.py --name Kabosu-0.8M --weights weights --out encoder.py
uv run cafe score --encoder encoder.py

uv run python scripts/build_baseline_encoder.py --name Kabosu-0M --out encoder_0M.py
uv run cafe score --encoder encoder_0M.py
```

Each run takes one to two hours on a 24-core laptop, resumes if stopped, and writes `runs/<name>/cells.npz`.
One dataset, `aursad095`, depends on the hardware ([why](results/AURSAD095_NOTE.md)).

### 3. Retrain Kabosu-0.8M

```bash
uv run python scripts/fetch_corpus.py           # the two FactoryNet simulation files, to corpus/raw
uv run python -m kabosu.train.ssl --out runs/s17                 # about 25 minutes on one GPU
uv run python scripts/export_weights.py runs/s17/model.pt runs/s17/weights
uv run python scripts/build_cafe_encoder.py --name Kabosu-0.8M-retrained --weights runs/s17/weights --out runs/s17/encoder.py
uv run cafe score --encoder runs/s17/encoder.py
```

The defaults of the training script are those of the released run. Training on a GPU is not bit-reproducible: our
retraining scored 74.65.

## Repository

```
src/kabosu/      the encoders; train/ holds the pretraining code
scripts/         build the CAFE submission files, fetch the data, export weights, compare, time
weights/         Kabosu-0.8M weights (safetensors, sha256)
corpus/          manifest of the training data
results/         CAFE cells, comparison tables, timings
tests/
```

## Citation

```bibtex
@software{phoccocaceres2026kabosu,
  author = {Phocco C{\'a}ceres, Gruzver Romario},
  title  = {{PhysFM}: Kabosu encoders for recordings of physical systems},
  year   = {2026},
  url    = {https://github.com/Gruzver/PhysFM}
}
```

## License

Code and weights: [Apache 2.0](LICENSE). Third-party terms: [NOTICE.md](NOTICE.md).
