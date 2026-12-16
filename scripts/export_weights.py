"""python scripts/export_weights.py CHECKPOINT OUT_DIR  -- training checkpoint (model.pt) -> model.safetensors, config.json, SHA256SUMS"""
import sys

from kabosu import checkpoint
from kabosu.features import Hydra

if __name__ == "__main__":
    ckpt, out = sys.argv[1:3]
    print(checkpoint.export(ckpt, out, Hydra(2, 4, (1, 2, 4, 8))))
