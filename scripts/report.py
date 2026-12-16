"""Paired comparison of our runs with the released CAFE rows.

python scripts/report.py --cafe <CAFE repo> --out results/ NAME=cells.npz [NAME=cells.npz ...]

Writes results/comparison.md and comparison.json: ALL, C, A, FE per model with 95% intervals, paired differences
against Saturn-20M, Saturn-10M and Saturn-1M (same 10,000 test-material draws; and with the datasets resampled too),
and a per-dataset table. Nothing here changes a model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from cafe import stats
from cafe.reproduce import datasets as cafe_datasets

REFS = ("Saturn-20M", "Saturn-10M", "Saturn-1M")
TASKS = stats.TASKS


def load(path, model):
    z = np.load(path)
    return {(k.split("|")[0], model, k.split("|")[1]): z[k].astype(np.float64) for k in z.files}


def all_scores(cells, model, ds):
    s = {t: stats.task_score(cells, t, model, ds[t]) for t in TASKS}
    return {**s, "ALL": np.mean([s[t] for t in TASKS], 0)}


def fmt(x):
    lo, hi = stats.ci(x)
    return f"{100 * x[0]:.2f} [{100 * lo:.2f}, {100 * hi:.2f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cafe", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("runs", nargs="+", help="NAME=cells.npz")
    a = p.parse_args()
    ds = cafe_datasets()
    z = np.load(a.cafe / "results" / "cells.npz")
    cells = {tuple(k.split("|")): z[k].astype(np.float64) for k in z.files}
    ours = {}
    for r in a.runs:
        name, path = r.split("=", 1)
        ours[name] = path
        cells.update(load(path, name))
    models = list(ours) + list(REFS)
    S = {m: all_scores(cells, m, ds) for m in models}
    out = {"scores": {m: {k: [float(S[m][k][0]), *stats.ci(S[m][k])] for k in S[m]} for m in models}, "paired": {}}
    md = ["# Comparison with the released Saturn rows", "",
          "Scores in points (chance-normalised x 100) with the 95% interval of the 10,000 shared test-material draws.", "",
          "| model | ALL | C | A | FE |", "|---|---|---|---|---|"]
    md += [f"| {m} | " + " | ".join(fmt(S[m][k]) for k in ("ALL", "C", "A", "FE")) + " |" for m in models]
    md += ["", "## Paired differences (ours minus Saturn), 95% interval over the shared draws", "",
           "| ours | vs | ALL | C | A | FE |", "|---|---|---|---|---|---|"]
    for m in ours:
        for ref in REFS:
            row, rec = [], {}
            for k in ("ALL", "C", "A", "FE"):
                d = S[m][k] - S[ref][k]
                lo, hi = stats.ci(d)
                rec[k] = {"diff": float(d[0]), "lo": lo, "hi": hi, "p": stats.p_two_sided(d), "excludes_zero": bool(lo > 0 or hi < 0)}
                row.append(f"{100 * d[0]:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]" + (" *" if rec[k]["excludes_zero"] else ""))
            out["paired"][f"{m}|{ref}"] = rec
            md.append(f"| {m} | {ref} | " + " | ".join(row) + " |")
    md += ["", "`*` marks an interval that excludes 0.", "",
           "## Datasets resampled as well (wider; the datasets are a sample too)", "",
           "| ours | vs | difference in ALL | verdict |", "|---|---|---|---|"]
    for m in ours:
        X, pairs, _, _ = stats.resampled(cells, ds, [m, *REFS])
        for ref in REFS:
            q = pairs.get(f"{m}|{ref}") or pairs.get(f"{ref}|{m}")
            sign = 1 if q["a"] == m else -1
            lo, hi = (q["lo"], q["hi"]) if sign == 1 else (-q["hi"], -q["lo"])
            out["paired"][f"{m}|{ref}"]["resampled"] = {"diff": sign * q["diff"], "lo": lo, "hi": hi}
            md.append(f"| {m} | {ref} | {100 * sign * q['diff']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] | {q['verdict']} |")
    md += ["", "## Per dataset (points)", "", "| task | dataset | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for t in TASKS:
        for d in ds[t]:
            md.append(f"| {t} | {d} | " + " | ".join(f"{100 * cells[(t, m, d)][0]:.2f}" for m in models) + " |")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "comparison.md").write_text("\n".join(md) + "\n")
    (a.out / "comparison.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md[:md.index("## Per dataset (points)")]))      # everything above the per-dataset table


if __name__ == "__main__":
    main()
