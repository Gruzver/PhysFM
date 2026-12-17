"""python -m pytest"""
import hashlib
from pathlib import Path

import torch

from example import load
from generator import synth_batch

HERE = Path(__file__).resolve().parent


def test_checksums():
    for line in (HERE / "weights" / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((HERE / "weights" / name).read_bytes()).hexdigest() == digest


def test_size_and_shape():
    net = load()
    assert sum(p.numel() for p in net.parameters()) == 615008
    with torch.inference_mode():
        for time, sensors in ((16, 1), (256, 14), (512, 3), (3001, 2)):
            assert net(torch.randn(2, time, sensors)).shape == (2, sensors, 256)


def test_recordings_are_independent():
    net, x = load(), torch.randn(4, 512, 3)
    with torch.inference_mode():
        assert torch.allclose(net(x)[1:2], net(x[1:2]), atol=1e-4)


def test_generator_is_reproducible():
    a, b = (synth_batch(4, 576, 3, torch.Generator().manual_seed(0), torch.device("cpu")) for _ in range(2))
    assert a.shape == (4, 576, 3) and torch.equal(a, b) and torch.isfinite(a).all()
