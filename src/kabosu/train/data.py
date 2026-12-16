"""Loader of the FactoryNet robot *simulations* used in pretraining.


Only FactoryNet rows whose ``dataset_source`` is ``"simulations"`` are accepted. The Hugging Face dataset also holds
real recordings (voraus-AD, AURSAD, ...); a file with any other source raises ``ValueError``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SIMULATION_SOURCE = "simulations"
SIGNALS = ("feedback_pos", "feedback_vel", "effort_current")
COLUMNS = [f"{signal}_{joint}" for signal in SIGNALS for joint in range(6)]


def load_episodes(paths, seed):
    """FactoryNet simulation shards -> (train, valid) lists of float32 arrays [steps, channels].

    10% of the episode IDs go to validation."""
    import pyarrow.parquet as pq

    episodes = []
    for path in paths:
        path = Path(path)
        if not path.name.startswith("factorynet-sim-"):
            raise ValueError(f"Expected a FactoryNet simulation shard, got {path}")
        frame = pq.read_table(path, columns=["dataset_source", "episode_id", *COLUMNS]).to_pandas()
        if not frame["dataset_source"].eq(SIMULATION_SOURCE).all():
            raise ValueError(f"{path} contains recordings outside the simulations subset")
        for episode_id, rows in frame.groupby("episode_id", sort=False):
            values = rows[COLUMNS].to_numpy(dtype=np.float32)
            values = values[:, np.isfinite(values).all(axis=0)]
            if len(values) >= 512 and values.shape[1] >= 16:
                episodes.append((str(episode_id), values))
    ids = sorted({episode_id for episode_id, _ in episodes})
    if len(ids) < 2:
        raise ValueError("Need at least two eligible simulation episode IDs")
    rng = np.random.default_rng(seed)
    valid_ids = set(rng.choice(ids, max(1, len(ids) // 10), replace=False))
    train = [x for episode_id, x in episodes if episode_id not in valid_ids]
    valid = [x for episode_id, x in episodes if episode_id in valid_ids]
    return train, valid
