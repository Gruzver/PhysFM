"""Which readout would the training rows choose? Our version of the vote described in the CAFE report (Figure 7).

    python checks/readout_vote.py --data <CAFE data> --encoder submission/encoder.py

No test row is used. C: 5 stratified splits of the training rows of the first split. FE: 3 folds of blocks inside
the training rows of the first fold. Every pair of a C split and an FE fold votes for the readout with the best mean score.
The datasets are the C and FE sets among the 21 used in development. CAFE has not published its own script for this vote.
"""
import argparse
import json
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cafe
import numpy as np
import torch
from cafe import data, embed
from cafe.heads import c as head_c
from cafe.heads import fe as head_fe

SETS = {"C": ["ACSF1", "AsphaltPavementTypeCoordinates", "ElectricDevices", "FreezerRegularTrain", "MoteStrain",
              "SonyAIBORobotSurface2", "haptic_texture8", "hydraulic"],
        "FE": ["cdip_waves_c", "heatpump_defrost", "memristor_jerk", "minati_circuits", "nasa_battery_rw",
               "ndbc_buoy_v2_b", "rotary_utrecht", "stickslip_poincloux", "usgs_reach_v2_b"]}
READOUTS = {"mean, block 1": (1, False), "mean, block 2": (2, False), "mean, block 3": (3, False),
            "mean and maximum, block 2": (2, True), "mean and maximum, block 3 (released)": (3, True)}


class TrainingRows:
    """An FE dataset whose folds lie inside the training rows of fold 0."""

    def __init__(self, dataset):
        self.dataset, self.channels, self.block = dataset, dataset.channels, dataset.block
        rows = dataset.train_rows(0, 0, dataset.n)
        self.folds = np.full(dataset.n, -1)
        self.folds[rows] = head_fe._inner_folds(dataset.block[rows])

    def labels(self, kind):
        return self.dataset.labels(kind)

    def train_rows(self, fold, seed, max_train=8000):
        rows = np.flatnonzero((self.folds >= 0) & (self.folds != fold))
        rng = np.random.default_rng(1000 * seed + fold)
        return np.sort(rng.choice(rows, min(max_train, len(rows)), replace=False))


def score_c(name, features, side, root):
    from sklearn.model_selection import StratifiedKFold
    d = data.load_c(name, root)
    y, rows = d["y"], np.asarray(d["splits"][0][0])
    folds = min(5, max(2, np.unique(y[rows], return_counts=True)[1].min()))
    out = []
    for fit, held in StratifiedKFold(folds, shuffle=True, random_state=0).split(rows, y[rows]):
        guess = head_c.predict_split(features, y[rows[fit]], rows[fit], rows[held], side["n_channels"], side["mapped"])
        out.append(head_c.norm_k(head_c.bacc_counts(y[rows[held]], guess), d["n_classes"]))
    return [out[k % folds] for k in range(5)]


def score_fe(name, features, root):
    dataset = data.FEData(name, root)
    rows = TrainingRows(dataset)
    y = dataset.labels("point")
    guess = head_fe.predict(rows, features, 0)[:, :y.shape[1]]
    return [float(np.nanmean(head_fe._auroc_cols(guess[rows.folds == k], y[rows.folds == k])[dataset.kept]))
            for k in range(3)]


def score(job):
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings("ignore")
    task, name, folder, root = job
    with threadpool_limits(1):
        features = np.load(Path(folder) / "features.npy", mmap_mode="r")
        if task == "FE":
            return score_fe(name, features, root)
        return score_c(name, features, json.loads((Path(folder) / "features.json").read_text()), root)


def use_readout(net, blocks, maximum):
    def forward(x):
        t = net.tokens(x)
        n, sensors, patches, width = t.shape
        y = t.reshape(n, sensors * patches, width)
        for block in net.blocks[:blocks]:
            y = block(y)
        y = y.view(n, sensors, patches, width)
        return torch.cat((y.mean(2), y.amax(2)), -1) if maximum else y.mean(2)
    net.forward = forward


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--procs", type=int, default=8)
    a = p.parse_args()
    encoder = cafe.load_encoder(a.encoder)
    scores = {}
    for readout, (blocks, maximum) in READOUTS.items():
        use_readout(encoder.net, blocks, maximum)
        with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(a.procs) as pool:
            jobs = []
            for task, names in SETS.items():
                for name in names:
                    folder = Path(tmp) / task / name
                    folder.mkdir(parents=True)
                    embed.EMBED[task](encoder, name, folder, a.data)
                    jobs.append((task, name, str(folder), a.data))
            result = list(pool.map(score, jobs))
        c, fe = (np.mean([r for r, job in zip(result, jobs) if job[0] == task], 0) for task in ("C", "FE"))
        scores[readout] = c, fe
        print(f"{readout:38} C {100 * c.mean():6.2f}   FE {100 * fe.mean():6.2f}", flush=True)
    names = list(READOUTS)
    for title, menu in (("block 1, block 3, released embedding", [names[0], names[2], names[4]]), ("all five", names)):
        votes = [max(menu, key=lambda m: scores[m][0][i] + scores[m][1][j]) for i in range(5) for j in range(3)]
        print(f"{title}: ", ", ".join(f"{m} {votes.count(m)}" for m in menu))


if __name__ == "__main__":
    main()
