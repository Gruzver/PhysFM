import numpy as np
import pytest

from kabosu import KabosuEncoder, count_parameters
from kabosu.features import N_STATS, Hydra, level_stats
from kabosu.weights import load_weights


def windows(n=3, c=2, t=512, seed=0):
    return np.random.default_rng(seed).standard_normal((n, c, t)).astype(np.float32).cumsum(-1)


def test_width_and_shape(weights_dir):
    enc = KabosuEncoder.from_pretrained(weights_dir, device="cpu")
    assert enc.width_per_channel == 128 + N_STATS + 64 == 254
    for c, t in ((1, 512), (3, 512), (2, 300), (2, 1300)):
        z = enc.embed(windows(2, c, t))
        assert z.shape == (2, 254 * c) and z.dtype == np.float32 and np.isfinite(z).all()


def test_parameter_counts(weights_dir):
    net, kernels, config = load_weights(weights_dir)
    assert count_parameters(net) == config["trained_parameters"] == 813_536
    assert kernels.numel() == config["fixed_hydra_weights"] == 144


def test_deterministic_and_batch_independent(weights_dir):
    enc = KabosuEncoder.from_pretrained(weights_dir, device="cpu")
    x = windows(4, 3)
    assert np.array_equal(enc.embed(x), enc.embed(x))
    assert np.allclose(enc.embed(x)[1:2], enc.embed(x[1:2]), atol=1e-5)


def test_missing_values_and_constant_channels(weights_dir):
    enc = KabosuEncoder.from_pretrained(weights_dir, device="cpu")
    x = windows(2, 3)
    x[0, 1, 5:40] = np.nan
    x[1, 2] = np.inf
    x[:, 0] = 7.0
    assert np.isfinite(enc.embed(x)).all()


def test_recordings_shorter_than_one_patch_are_refused(weights_dir):
    enc = KabosuEncoder.from_pretrained(weights_dir, device="cpu")
    with pytest.raises(ValueError, match="at least 16 samples"):
        enc.embed(windows(1, 1, 15))
    assert enc.embed(windows(1, 1, 16)).shape == (1, 254)


def test_hydra_kernels_are_fixed_and_stored(weights_dir):
    _, kernels, _ = load_weights(weights_dir)
    assert np.array_equal(kernels.numpy(), Hydra(2, 4, (1, 2, 4, 8)).w.numpy())
    assert Hydra(2, 4, (1, 2, 4, 8)).width == 64


def test_there_are_62_statistics():
    assert level_stats(windows(1, 1)[0].astype(np.float64)).shape == (1, 62)


def test_checksum_detects_a_changed_file(weights_dir, tmp_path):
    import shutil
    folder = tmp_path / "w"
    shutil.copytree(weights_dir, folder)
    (folder / "config.json").write_text((folder / "config.json").read_text() + " ")
    with pytest.raises(ValueError, match="checksum"):
        load_weights(folder)
