"""The generated single-file CAFE encoder: equal to the package, complete, and with exactly one cafe.Encoder class."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

cafe = pytest.importorskip("cafe")
from kabosu import KabosuEncoder  # noqa: E402

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build_cafe_encoder.py"


def build(weights_dir, folder):
    out = folder / "encoder.py"
    subprocess.run([sys.executable, str(SCRIPT), "--name", "test-model", "--weights", str(weights_dir), "--out", str(out)], check=True, capture_output=True)
    (folder / "weights").symlink_to(weights_dir)
    return out


def test_single_file_encoder_matches_package(weights_dir, tmp_path):
    enc = cafe.load_encoder(str(build(weights_dir, tmp_path)))
    assert isinstance(enc, cafe.Encoder) and enc.name == "test-model" and enc.max_len is None
    x = np.random.default_rng(0).standard_normal((3, 2, 700)).astype(np.float32)
    ref = KabosuEncoder.from_pretrained(weights_dir, device=enc._encoder.device).embed(x)
    assert np.array_equal(enc(x), ref)


def test_single_file_is_self_contained_and_clean(weights_dir, tmp_path):
    out = build(weights_dir, tmp_path)
    text = out.read_text()
    assert text.count("(cafe.Encoder)") == 1
    assert "koleo" not in text
    subprocess.run([sys.executable, "-m", "ruff", "check", "--no-cache", "--isolated", "--line-length", "120",
                    "--select", "E,F,W", str(out)], check=True, capture_output=True)
    module = type(cafe.load_encoder(str(out))).__init__.__globals__      # the public entry points of the file work
    module["KabosuEncoder"].from_pretrained(weights_dir, device="cpu").embed(np.zeros((1, 1, 32), np.float32))
