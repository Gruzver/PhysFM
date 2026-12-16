"""Released weights: ``model.safetensors`` (the network and the fixed Hydra kernels) with a ``config.json`` next to it."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file

from .network import KabosuNet

HYDRA_KEY = "hydra.kernels"


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_weights(folder, digests=None):
    """-> (KabosuNet in eval mode, Hydra kernels, config). ``digests`` ({file name: SHA-256}) are checked before
    anything is read; without them the folder's ``SHA256SUMS`` is used when present."""
    folder = Path(folder)
    if digests is None:
        sums = folder / "SHA256SUMS"
        digests = dict(reversed(line.split()) for line in sums.read_text().splitlines()) if sums.exists() else {}
    for name, digest in digests.items():
        if file_sha256(folder / name) != digest:
            raise ValueError(f"{name}: checksum differs from the released file")
    config = json.loads((folder / "config.json").read_text())
    tensors = load_file(folder / "model.safetensors")
    kernels = tensors.pop(HYDRA_KEY)
    network = KabosuNet(**config["network"])
    network.load_state_dict(tensors)
    return network.eval(), kernels, config
