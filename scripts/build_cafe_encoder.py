"""Write the single-file CAFE encoder (``encoder.py``) from the package sources.

CAFE loads ``encoder.py`` by file path, so it cannot import this package. The file is the inference modules one after
another without their imports, which one list in the header replaces, followed by the CAFE adapter class. No line of
code is rewritten.

    python scripts/build_cafe_encoder.py --name <row-name> --weights weights/ --out submissions/<row-name>/encoder.py
"""
from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "kabosu"
MODULES = ("network.py", "features.py", "weights.py", "encoder.py")
RULE = "-" * 30

HEAD = '''"""{name}: a frozen encoder for recordings of physical systems (CAFE submission file).

Per channel, 254 values: [network mid-block time mean (128) | level statistics (62) | Hydra counts (64)].
The weights (model.safetensors, config.json) are read from a ``weights`` folder next to this file or downloaded at a
pinned revision; both are checked against the SHA-256 digests below.

Generated from the package ``kabosu`` by scripts/build_cafe_encoder.py: edit the package, not this file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

import cafe

WEIGHTS_REPO = {repo!r}            # public location of the weights
WEIGHTS_REVISION = {revision!r}
WEIGHTS_SHA256 = {{
{digests}}}'''

ADAPTER = '''def _weights_folder():
    here = Path(__file__).resolve().parent
    for folder in (here / "weights", here):
        if (folder / "model.safetensors").exists():
            return folder
    from huggingface_hub import snapshot_download      # the public weights, at the pinned revision
    return Path(snapshot_download(WEIGHTS_REPO, revision=WEIGHTS_REVISION))


class {cls}(cafe.Encoder):
    name = {name!r}
    max_len = None                  # whole recordings; the network reads 512-sample chunks from the end
    store_float16 = False           # the statistics are in raw units and can exceed the float16 range

    def __init__(self):
        self._encoder = KabosuEncoder.from_pretrained(_weights_folder(), digests=WEIGHTS_SHA256)

    def embed(self, x):
        return self._encoder.embed(x)
'''

def class_name(name):
    """A row name as a Python class name: "Kabosu-0.8M" -> "Kabosu0_8M"."""
    return re.sub(r"\W", "", name.replace(".", "_")) or "Encoder"


def section(module):
    """A module as a section of the single file: its docstring as comments, then its code without the imports."""
    text = (SRC / module).read_text()
    tree = ast.parse(text)
    docstring = ast.get_docstring(tree)
    skip = set()
    for i, node in enumerate(tree.body):
        if isinstance(node, (ast.Import, ast.ImportFrom)) or (i == 0 and docstring is not None):
            skip.update(range(node.lineno - 1, node.end_lineno))
    code = "\n".join(line for i, line in enumerate(text.splitlines()) if i not in skip).strip("\n")
    notes = "".join(f"# {line}".rstrip() + "\n" for line in (docstring or "").splitlines())
    return f"# {RULE} kabosu/{module} {RULE}\n{notes}\n{code}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--weights", type=Path, required=True, help="folder with model.safetensors, config.json, SHA256SUMS")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo", default="<WEIGHTS_REPO placeholder>")
    p.add_argument("--revision", default="<REVISION placeholder>")
    a = p.parse_args()
    digests = dict(reversed(line.split()) for line in (a.weights / "SHA256SUMS").read_text().splitlines())
    parts = [HEAD.format(name=a.name, repo=a.repo, revision=a.revision,
                         digests="".join(f"    {name!r}: {digest!r},\n" for name, digest in digests.items()))]
    parts += [section(m) for m in MODULES]
    parts.append(f"# {RULE} CAFE adapter {RULE}\n\n" + ADAPTER.format(cls=class_name(a.name), name=a.name))
    text = "\n\n\n".join(parts)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text)
    print(a.out, len(text.splitlines()), "lines")


if __name__ == "__main__":
    main()
