# Kabosu-0.6M

A tiny encoder for recordings of physical systems. Any number of sensors goes in, 256 values per sensor come out.

**615,008 parameters. Trained from scratch in minutes, on a laptop.**

| model | parameters | [CAFE](https://github.com/Forgis-Labs/CAFE) score |
|---|--:|--:|
| **Kabosu-0.6M** | **0.6M** | **74.82** |
| Saturn-20M | 20.8M | 74.33 |
| Saturn-10M | 10.6M | 74.08 |
| Saturn-1M | 1.0M | 73.37 |

Self-reported, [under review](https://github.com/Forgis-Labs/CAFE/pull/9).

## Try it

```bash
git clone https://github.com/Gruzver/PhysFM
cd PhysFM/kabosu-0.6M
pip install -r requirements.txt

python example.py                     # use it
python train.py --out runs/seed17     # train your own
```

No labels and no CAFE data in training: only synthetic signals and robot simulations.

How it works, intervals and limits: [full card](https://github.com/Gruzver/PhysFM/tree/kabosu-0.6M-v1/kabosu-0.6M).

Apache-2.0
