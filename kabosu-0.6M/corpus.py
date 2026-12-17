"""The only recorded data used in pretraining: robot simulations of FactoryNet (Forgis/FactoryNet on Hugging Face, MIT
licence), two files at a fixed revision. Rows whose source is not "simulations" are refused."""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://huggingface.co/datasets/Forgis/FactoryNet/resolve/3bea3cfc10545d898604f93170108576fd46d518/data/"
FILES = {
    "factorynet-sim-nominal-008.parquet":
        ("simulations_baseline_part_008.parquet", "592102d79a5ced84731decb819850069353b7fec88a3f25f45f70f0e4055d61d"),
    "factorynet-sim-counterfactual-009.parquet":
        ("simulations_counterfactual_part_009.parquet", "4bedbc45e7d989dc479a0d3ba5ca6024162900b2ea26359869893a5e1d4e76bf"),
}
COLUMNS = [f"{signal}_{joint}" for signal in ("feedback_pos", "feedback_vel", "effort_current") for joint in range(6)]


def fetch(folder):
    """Downloads the files that are missing and checks every file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, (source, digest) in FILES.items():
        if not (folder / name).exists():
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(URL + source, folder / name)
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name}: checksum differs from the expected file")
    return [folder / name for name in FILES]


def load_episodes(folder, seed, length):
    """-> float32 arrays [time, signals] of at least ``length`` steps; 10% of the episode names are left out."""
    import pyarrow.parquet as pq

    episodes = []
    for path in fetch(folder):
        frame = pq.read_table(path, columns=["dataset_source", "episode_id", *COLUMNS]).to_pandas()
        if not frame["dataset_source"].eq("simulations").all():
            raise ValueError(f"{path} contains recordings that are not simulations")
        for name, rows in frame.groupby("episode_id", sort=False):
            values = rows[COLUMNS].to_numpy(dtype=np.float32)
            values = values[:, np.isfinite(values).all(axis=0)]
            if len(values) >= 512 and values.shape[1] >= 16:
                episodes.append((str(name), values))
    names = sorted({name for name, _ in episodes})
    left_out = set(np.random.default_rng(seed).choice(names, max(1, len(names) // 10), replace=False))
    return [values for name, values in episodes if name not in left_out and len(values) >= length]
