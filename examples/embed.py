"""Embed a few windows with the released encoder: python examples/embed.py"""
from pathlib import Path

import numpy as np

from kabosu import KabosuEncoder

encoder = KabosuEncoder.from_pretrained(Path(__file__).resolve().parent.parent / "weights")
t = np.arange(1024)
x = np.stack([np.stack([np.sin(t / 9 + p), np.cos(t / 31 + p) + 0.1 * t / 1024]) for p in (0.0, 1.0, 2.0)]).astype(np.float32)
z = encoder.embed(x)                     # [3 recordings, 2 channels x 254]
print(x.shape, "->", z.shape, "| per channel: 128 network + 62 statistics + 64 Hydra")
