"""Embeds random recordings with the released weights: python example.py"""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from network import Kabosu

WEIGHTS = Path(__file__).resolve().parent / "weights"


def load(folder=WEIGHTS):
    net = Kabosu(**json.loads((folder / "config.json").read_text())["network"])
    net.load_state_dict(load_file(folder / "model.safetensors"))
    return net.eval()


if __name__ == "__main__":
    x = torch.randn(8, 2000, 3)                # 8 recordings, 2,000 samples, 3 sensors, raw values
    with torch.inference_mode():
        z = load()(x)
    print(tuple(z.shape))                      # (8, 3, 256): 256 values per sensor
