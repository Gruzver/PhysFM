# Kabosu-0.6M

A small frozen encoder for recordings of physical systems: any number of sensors goes in, 256 values per sensor come out. **615,008 parameters**, trained from random weights, without labels,
on synthetic signals and robot simulations. One network and one forward pass per recording; nothing is computed outside the network.

```bash
pip install -r requirements.txt
python example.py            # embeds random recordings with the released weights
python -m pytest
```

## Results on CAFE (46 datasets)

Points (chance-normalised x 100) with 95% intervals over the 10,000 shared draws of the test material. Our scores are self-reported; the Saturn rows are the ones released with
[CAFE](https://github.com/Forgis-Labs/CAFE). C: classification (19 sets), A: anomaly identification (12), FE: forecasting events (15).

| model | parameters | total | C | A | FE |
|---|--:|--:|--:|--:|--:|
| **Kabosu-0.6M** | 0.62M | **74.82** [74.30, 75.29] | 84.00 | 67.15 | 73.30 |
| the same, trained again with `train.py` | 0.62M | 74.72 [74.19, 75.21] | 83.64 | 67.19 | 73.35 |
| Saturn-20M | 20.8M | 74.33 [73.80, 74.82] | 84.08 | 65.92 | 72.99 |
| Saturn-10M | 10.6M | 74.08 [73.55, 74.57] | 83.81 | 65.93 | 72.49 |
| Saturn-1M | 0.97M | 73.37 [72.86, 73.84] | 82.44 | 65.49 | 72.19 |

| Kabosu-0.6M minus Saturn-20M | total |
|---|--:|
| 46 datasets, shared draws | +0.49 [+0.19, +0.78] |
| 22 public datasets never used in development | +0.50 [+0.14, +0.88] |
| 46 datasets, resampled as well | +0.49 [-0.34, +1.30] |

**What this shows.** On these 46 datasets the model is ahead of Saturn-20M with 34 times fewer parameters. It does not show that it would be ahead on other datasets: when the datasets are
resampled too, the interval includes zero. The advantage comes from the anomaly task (+1.24); classification is level (-0.08). The largest loss is `lendb`, short seismic records (-8 points).
All tables: [results/comparison.md](results/comparison.md).

## The network

- Each sensor is standardised and cut into patches of 16 samples. A token holds the samples of a patch, their differences, its mean and spread, and the mean and maximum of 32 learned
  filters of 41 samples. The level and size of the sensor are added as an embedding.
- Three Transformer blocks, width 128, 2 heads. Every token sees all tokens of all sensors.
- **Embedding:** mean and maximum over time of the last block: 256 values per sensor, the same for every dataset. All training objectives act on this vector.
- **Length:** the whole recording is read in one pass. The network has 32 learned time positions (512 samples); longer recordings stretch them over their length.

## Training

```bash
python train.py --out runs/seed17           # 8,000 steps, 5 to 7 minutes on an RTX 5070 laptop GPU; downloads two files to corpus/
python make_encoder.py --weights runs/seed17 --name Kabosu-0.6M-retrained --out runs/seed17/encoder.py
cafe score --encoder runs/seed17/encoder.py
```

Every batch holds 85% synthetic series (`generator.py`) and 15% robot simulations: two files of the `simulations` subset of [FactoryNet](https://huggingface.co/datasets/Forgis/FactoryNet)
(MIT licence, fixed revision, checksums in `corpus.py`). Three objectives: recognise two views of one window (contrast), predict a summary of the next 64 samples, and keep the embeddings
apart (KoLeo).

No CAFE recording is used. FactoryNet as a whole also holds real recordings, including AURSAD, which is a CAFE dataset; `corpus.py` reads the two simulation files only and refuses any row
from another source.

## How the model was chosen

- Objectives, input, readout, recipe and seed were chosen with normal CAFE scores on 21 development datasets. The other 25 were scored once, after the model was frozen;
  no choice was made from them. Our earlier model, Kabosu-0.8M, had already been scored on all 46.
- On the development sets the three seeds of this recipe give 77.28 (released), 76.93 and 76.69; Saturn-20M 76.32. The released seed is the best of the three, so its development score is
  optimistic. The 22 public datasets outside development and the retrained copy do not have this bias.
- A second network (same size, with an extra training objective) was frozen and scored at the same time: 74.70. It is not released.
- **Readout.** CAFE asks for a readout chosen on the validation split; ours was chosen on the development scores above. We repeated the choice afterwards with training rows only
  (`checks/readout_vote.py`, 15 votes). Candidates block 1, mean of the last block, and our embedding: 3, 6 and 6 votes, a tie. With the means and the mean + maximum of inner blocks as
  candidates too, the mean of the last block gets 6 votes and our embedding 3. With that mean alone the model scores 75.56 on the development sets instead of 77.28.
  Event forecasting prefers mean and maximum in 26 of 27 folds; the preference for the mean comes mostly from two classification sets with 20 and 27 training rows.

## Limits

- Two trainings that differ only in the seed can differ by about 0.3 points.
- The generator makes its noise with a circular Fourier transform, so a little of the future leaks into the observed part during training. A corrected generator gave the same scores within noise.
- When the length of a recording is not a multiple of 16, its last samples are not read. Recordings need at least 16 samples.

## Files

| | |
|---|---|
| `network.py`, `example.py`, `weights/` | the model, how to use it, the weights (safetensors, SHA-256) |
| `train.py`, `generator.py`, `corpus.py` | training |
| `make_encoder.py`, `submission/` | the single-file CAFE encoder and the submitted scores |
| `checks/readout_vote.py`, `results/` | the readout check, the comparison tables |

Apache-2.0. Gruzver Romario Phocco Cáceres, gruzver.phocco@pucp.edu.pe.
