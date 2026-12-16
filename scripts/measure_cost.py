"""Cost of the released encoder: parameters, embedding width, time per window and peak memory, on the GPU and on the CPU.

    python scripts/measure_cost.py --weights weights --out results/cost.json

Windows: C channels x T samples (default 4 x 512 and 8 x 2048), batch of 1 and of 64; median of 30 timed repeats (10 for batch 64) after 5 warm-ups.
Run it on an otherwise idle machine; the numbers are those of this machine only."""
import argparse
import json
import os
import platform
import resource
import time
from pathlib import Path

import numpy as np
import torch

from kabosu import KabosuEncoder, count_parameters
from kabosu.baseline import FixedFeatureEncoder


def timed(fn, n=30, warm=5, sync=None):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        if sync:
            sync()
        t = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--baseline", action="store_true", help="measure Kabosu-0M (no network, CPU only)")
    p.add_argument("--out", type=Path, default=Path("results/cost.json"))
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    res = {"machine": {"cpu": platform.processor() or platform.machine(), "torch": torch.__version__,
                       "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       "cpu_threads": torch.get_num_threads(), "load_average_at_start": os.getloadavg()}, "runs": []}
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() and not a.baseline else [])
    for dev in devices:
        enc = FixedFeatureEncoder() if a.baseline else KabosuEncoder.from_pretrained(a.weights, device=dev)
        if dev == "cpu" and not a.baseline:
            res["trained_parameters"] = count_parameters(enc.network)
            res["fixed_hydra_weights"] = enc.hydra.w.numel()
            res["width_per_channel"] = enc.width_per_channel
            res["weights_file_mb"] = round((a.weights / "model.safetensors").stat().st_size / 2 ** 20, 2)
        for C, T in ((4, 512), (8, 2048)):
            for batch in (1, 64):
                x = np.random.default_rng(0).standard_normal((batch, C, T)).astype(np.float32)
                if dev == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                s = timed(lambda e=enc, v=x: e.embed(v), n=30 if batch == 1 else 10, sync=torch.cuda.synchronize if dev == "cuda" else None)
                row = {"device": dev, "channels": C, "samples": T, "batch": batch, "seconds_per_call": s,
                       "ms_per_window": 1000 * s / batch}
                if dev == "cuda":
                    row["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
                res["runs"].append(row)
                print(row, flush=True)
    res["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
