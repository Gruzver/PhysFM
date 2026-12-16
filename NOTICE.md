# Third-party material

| Material | Use | Licence |
|---|---|---|
| CAFE benchmark (https://github.com/Forgis-Labs/CAFE) | evaluation engine and the released Saturn cells used for comparison; not copied into this repository | MIT |
| Tennessee Eastman process data, Rieth et al. 2017, doi:10.7910/DVN/6C3JR1 | 0%: given to the original run, but no episode reached training; the released code does not use them (see TRAINING_DATA_AUDIT.md) | CC0 1.0 |
| FactoryNet `simulations_*` shards, Forgis (https://huggingface.co/datasets/Forgis/FactoryNet) | 15% of every pretraining batch (the rest is synthetic) | MIT (simulations subset) |
| Hydra (Dempster, Schmidt and Webb 2023, doi:10.1007/s10618-023-00939-3) | the method, re-implemented in compact form (see below) | the authors' code (https://github.com/angus924/hydra) is GPL-3.0 and is not included |
| KoLeo (Sablayrolles et al. 2019), data2vec-style latent targets, KernelSynth (Ansari et al. 2024) | ideas re-implemented from the papers; no code copied | n/a |
| PyTorch, NumPy, safetensors | dependencies | BSD-3, BSD-3, Apache-2.0 |

Saturn (Forgis, CC BY-NC-SA 4.0): no Saturn code, weights or outputs are used in the encoder or its training. The
released Saturn scores are used only as the comparison rows of the CAFE leaderboard.

Hydra block: compared with the authors' `hydra.py` on 2026-12-16. No block of it is copied. The kernel normalisation (zero
mean, unit L1 norm) and the soft count of the maximum are the same operations, as the method prescribes; this version
shares one set of kernels across dilations, counts the maximum only and takes a signed square root.

CAFE datasets: restricted ones (gas251, UR5E, NASA) were scored locally under their terms and are not redistributed.
