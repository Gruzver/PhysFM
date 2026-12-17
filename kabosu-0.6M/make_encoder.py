"""Writes the single-file CAFE encoder: the code of network.py, the checksums of the weights, and a cafe.Encoder class.

    python make_encoder.py --weights weights --name Kabosu-0.6M --repo Gruzver/Kabosu-0.6M --revision <commit> \\
        --out submission/encoder.py
    python make_encoder.py --weights runs/seed17 --name Kabosu-0.6M-retrained --out runs/seed17/encoder.py

Without --repo, the encoder reads the weights only from the folder it was made from.
"""
import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent

TEMPLATE = '''"""@NAME@: CAFE encoder. One network, one forward pass per recording, nothing computed outside it.

@ABOUT@
"""
import hashlib
import json
from pathlib import Path

import cafe
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

WEIGHTS_FOLDER = @FOLDER@
WEIGHTS_REPO, WEIGHTS_REVISION = @REPO@, @REVISION@
WEIGHTS_SHA256 = {
    "model.safetensors": "@SHA_MODEL@",
    "config.json": "@SHA_CONFIG@",
}

@NETWORK@


def weight_files():
    """The two weight files, from the local folder or from Hugging Face at a fixed revision, after a checksum test."""
    files = {}
    for name, digest in WEIGHTS_SHA256.items():
        if WEIGHTS_FOLDER is not None:
            path = Path(WEIGHTS_FOLDER) / name
        else:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(WEIGHTS_REPO, name, revision=WEIGHTS_REVISION))
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name}: checksum differs from the released file")
        files[name] = path
    return files


class KabosuEncoder(cafe.Encoder):
    name = "@NAME@"
    max_len = None                 # whole recordings, read in one pass
    store_float16 = False

    def __init__(self):
        files = weight_files()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = Kabosu(**json.loads(files["config.json"].read_text())["network"])
        self.net.load_state_dict(load_file(files["model.safetensors"]))
        self.net.to(self.device).eval()

    @torch.inference_mode()
    def embed(self, x):
        """[recordings, sensors, time] -> float32 [recordings, sensors * 256]. Missing values get the sensor's mean."""
        x = np.asarray(x, np.float64)
        n, sensors, time = x.shape
        missing = ~np.isfinite(x)
        if missing.any():
            mean = np.where(missing, 0, x).sum(-1, keepdims=True) / np.maximum((~missing).sum(-1, keepdims=True), 1)
            x = np.where(missing, mean, x)
        rows = torch.from_numpy(x.astype(np.float32)).transpose(1, 2)
        size = max(1, 65536 // (sensors * max(1, time // PATCH)))      # recordings per batch, independent of each other
        out = [self.net(part.to(self.device)).float().cpu() for part in rows.split(size)]
        return np.nan_to_num(torch.cat(out).reshape(n, -1).numpy(), nan=0.0, posinf=0.0, neginf=0.0)
'''


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--repo", help="Hugging Face repository of the weights")
    p.add_argument("--revision", help="commit of that repository")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if bool(a.repo) != bool(a.revision):
        raise SystemExit("--repo and --revision go together")
    source = (HERE / "network.py").read_text()
    digest = {f: hashlib.sha256((a.weights / f).read_bytes()).hexdigest()
              for f in ("model.safetensors", "config.json")}
    values = {"NAME": a.name, "ABOUT": source.split('"""')[1].strip(),
              "NETWORK": source[source.index("PATCH = "):].rstrip(),
              "FOLDER": repr(None if a.repo else str(a.weights.resolve())), "REPO": repr(a.repo),
              "REVISION": repr(a.revision), "SHA_MODEL": digest["model.safetensors"], "SHA_CONFIG": digest["config.json"]}
    text = TEMPLATE
    for key, value in values.items():
        text = text.replace(f"@{key}@", value)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
