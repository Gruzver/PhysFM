"""The corpus loader accepts FactoryNet simulations only: any other source (real recordings) must be rejected."""
import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from kabosu.train import data  # noqa: E402


def shard(path, source, n_episodes=4, steps=600):
    rows = []
    rng = np.random.default_rng(0)
    for e in range(n_episodes):
        frame = pd.DataFrame(rng.standard_normal((steps, len(data.COLUMNS))).astype(np.float32), columns=data.COLUMNS)
        frame.insert(0, "episode_id", f"ep{e}")
        frame.insert(0, "dataset_source", source)
        rows.append(frame)
    pd.concat(rows).to_parquet(path)


def test_simulations_are_accepted(tmp_path):
    shard(tmp_path / "factorynet-sim-test.parquet", "simulations", n_episodes=12)
    train, valid = data.load_episodes([tmp_path / "factorynet-sim-test.parquet"], seed=17)
    assert len(train) + len(valid) == 12 and train[0].shape[1] == 18


@pytest.mark.parametrize("source", ["aursad", "voraus", "factorywave", "AURSAD_real", "simulations_extra", ""])
def test_any_other_source_is_rejected(tmp_path, source):
    shard(tmp_path / "factorynet-sim-test.parquet", source)
    with pytest.raises(ValueError, match="outside the simulations"):
        data.load_episodes([tmp_path / "factorynet-sim-test.parquet"], seed=17)


def test_a_mixed_shard_is_rejected(tmp_path):
    shard(tmp_path / "a.parquet", "simulations")
    frame = pd.read_parquet(tmp_path / "a.parquet")
    frame.loc[frame.index[:5], "dataset_source"] = "aursad"
    frame.to_parquet(tmp_path / "factorynet-sim-mixed.parquet")
    with pytest.raises(ValueError, match="outside the simulations"):
        data.load_episodes([tmp_path / "factorynet-sim-mixed.parquet"], seed=17)


def test_wrong_file_name_is_rejected(tmp_path):
    shard(tmp_path / "other.parquet", "simulations")
    with pytest.raises(ValueError, match="FactoryNet simulation shard"):
        data.load_episodes([tmp_path / "other.parquet"], seed=17)
