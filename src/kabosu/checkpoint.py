"""Turn a training checkpoint into the released weight files."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from .network import KabosuNet
from .weights import HYDRA_KEY, file_sha256

FILES = ("model.safetensors", "config.json")


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


def export(checkpoint, out, hydra):
    """Training checkpoint (``model.pt``, keys config/model/teacher) -> release folder. The EMA teacher is dropped."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tensors = {k: v.contiguous() for k, v in state["model"].items()}
    tensors[HYDRA_KEY] = hydra.w.contiguous()
    net = KabosuNet(**state["config"])
    net.load_state_dict(state["model"])
    config = {"network": state["config"], "hydra": {"groups": hydra.groups, "kernels": hydra.kernels,
                                                     "dilations": list(hydra.dilations)},
              "trained_parameters": count_parameters(net), "fixed_hydra_weights": hydra.w.numel()}
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    (out / "SHA256SUMS").write_text("".join(f"{file_sha256(out / f)}  {f}\n" for f in FILES))
    return config
