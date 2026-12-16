"""The baseline without a network equals the control of the package and needs no file besides encoder.py."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kabosu import KabosuEncoder
from kabosu.baseline import KERNELS, FixedFeatureEncoder
from kabosu.features import make_kernels

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build_baseline_encoder.py"
HYDRA = {"groups": 2, "kernels": 4, "dilations": [1, 2, 4, 8]}


def windows():
    x = np.random.default_rng(0).standard_normal((3, 2, 700)).astype(np.float32).cumsum(-1)
    x[0, 1, 10:20] = np.nan
    x[1, 0] = 3.0
    return x


def test_written_kernels_are_the_seeded_ones():
    assert np.array_equal(KERNELS.numpy(), make_kernels(2, 4, seed=17).numpy())


def test_baseline_equals_the_control_without_network():
    control = KabosuEncoder(None, make_kernels(2, 4, seed=17), HYDRA, device="cpu")
    z = FixedFeatureEncoder().embed(windows())
    assert z.shape == (3, 2 * 126) and np.array_equal(z, control.embed(windows()))


def test_single_file_matches_package_and_stands_alone(tmp_path):
    cafe = pytest.importorskip("cafe")
    out = tmp_path / "encoder.py"
    subprocess.run([sys.executable, str(SCRIPT), "--name", "test-baseline", "--out", str(out)], check=True, capture_output=True)
    subprocess.run([sys.executable, "-m", "ruff", "check", "--no-cache", "--isolated", "--line-length", "120",
                    "--select", "E,F,W", str(out)], check=True, capture_output=True)
    text = out.read_text()
    assert "KabosuNet" not in text and "safetensors" not in text and text.count("(cafe.Encoder)") == 1
    assert np.array_equal(cafe.load_encoder(str(out))(windows()), FixedFeatureEncoder().embed(windows()))
