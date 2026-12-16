"""Write the single-file CAFE encoder of the baseline without a network (statistics and Hydra) from the package sources.

    python scripts/build_baseline_encoder.py --name <row-name> --out submissions/<row-name>/encoder.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

from build_cafe_encoder import RULE, class_name, section

HEAD = '''"""{name}: a simple baseline for reference, with 0 trained parameters (CAFE submission file).

Per channel, 126 values: [62 level statistics | 64 Hydra counts]. No weights file and no pretraining data: the
144 fixed random numbers of the Hydra block are written below. Runs on the CPU.

Generated from the package ``kabosu`` by scripts/build_baseline_encoder.py: edit the package, not this file.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import cafe'''

ADAPTER = '''class {cls}(cafe.Encoder):
    name = {name!r}
    max_len = None                  # whole recordings
    store_float16 = False           # the statistics are in raw units and can exceed the float16 range

    def __init__(self):
        self._encoder = FixedFeatureEncoder()

    def embed(self, x):
        return self._encoder.embed(x)
'''


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    parts = [HEAD.format(name=a.name), section("features.py"), section("baseline.py"),
             f"# {RULE} CAFE adapter {RULE}\n\n" + ADAPTER.format(cls=class_name(a.name), name=a.name)]
    text = "\n\n\n".join(parts)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text)
    print(a.out, len(text.splitlines()), "lines")


if __name__ == "__main__":
    main()
