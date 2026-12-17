"""Pretraining of Kabosu-0.6M from random weights. No labels, no CAFE recording, no weights of another model.

    python train.py --out runs/seed17

Every step draws new recordings (85% synthetic, 15% robot simulations) with 1 to 8 sensors. Half of the steps use
windows of 256 samples, the others 512. Three objectives act directly on the embedding that is released:
  contrast   two views of a window (crop, gain, noise) are recognised among all windows of the batch
  future     a summary of the next 64 samples: four means and the log spread, in units of the observed window
  spreading  embeddings keep a distance to their nearest neighbour (KoLeo)
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from corpus import load_episodes
from generator import synth_batch
from network import PATCH, Kabosu

OBSERVED, FUTURE = 512, 64              # samples
TOKENS = 32768                          # patches per batch


def draw_batch(episodes, rng, g):
    """-> raw values [recordings, OBSERVED + FUTURE, sensors]"""
    total = OBSERVED + FUTURE
    sensors = int(rng.choice([1, 2, 3, 4, 6, 8]))
    n = max(16, TOKENS // (sensors * OBSERVED // PATCH))
    real = np.empty((int(n * 0.15), total, sensors), np.float32)
    x = synth_batch(n - len(real), total, sensors, g, g.device)
    for i, k in enumerate(rng.integers(len(episodes), size=len(real))):
        start = rng.integers(len(episodes[k]) - total + 1)
        signals = rng.choice(episodes[k].shape[1], sensors, replace=False)
        real[i] = episodes[k][start:start + total, signals]
    x = torch.cat((x, torch.from_numpy(real).to(g.device)))
    sign = (torch.rand(n, 1, sensors, device=g.device, generator=g) < 0.5) * -2 + 1
    return (x * sign).float()


def second_view(x, g):
    """A crop of 60 to 100% resampled to full length, with a random gain per sensor and noise."""
    n, time_, sensors = x.shape

    def u(*shape):
        return torch.rand(*shape, device=g.device, generator=g)

    def pick(i):
        return torch.gather(x, 1, i[..., None].expand(-1, -1, sensors))

    length = (0.6 + 0.4 * u(n, 1)) * (time_ - 1)
    start = u(n, 1) * (time_ - 1 - length)
    at = start + torch.linspace(0, 1, time_, device=g.device)[None] * length
    low = at.floor().long().clamp(0, time_ - 1)
    high = (low + 1).clamp(max=time_ - 1)
    w = (at - low)[..., None]
    v = pick(low) * (1 - w) + pick(high) * w
    gain = torch.exp(0.1 * torch.randn(n, 1, sensors, device=g.device, generator=g))
    noise = torch.randn(v.shape, device=g.device, generator=g) * v.std(1, keepdim=True) * 0.1 * u(n, 1, 1)
    return v * gain + noise


def future_summary(x):
    """-> [recordings, sensors, 5]: means of four quarters and log spread of the next 64 samples"""
    past, future = x[:, :OBSERVED].transpose(1, 2), x[:, OBSERVED:].transpose(1, 2)
    var, mean = torch.var_mean(past, -1, unbiased=False, keepdim=True)
    sd = (var + 1e-8).sqrt()
    means = ((future - mean) / sd).unflatten(-1, (4, -1)).mean(-1)
    spread = torch.log(future.std(-1, unbiased=False, keepdim=True) / sd + 1e-3)
    return torch.cat((means, spread), -1).clamp(-20, 20)


def contrast(a, b, temperature=0.1):
    a, b = F.normalize(a.float(), dim=-1), F.normalize(b.float(), dim=-1)
    scores, target = a @ b.T / temperature, torch.arange(len(a), device=a.device)
    return (F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target)) / 2


def spreading(z):
    z = F.normalize(z.float(), dim=-1)
    with torch.no_grad():
        nearest = (z @ z.T).fill_diagonal_(-2).argmax(1)
    return -torch.log((z - z[nearest]).norm(dim=-1) + 1e-8).mean()


def learning_rate(step, steps, peak):
    """Linear warm-up over the first tenth of the training (at most 1,000 steps), then a cosine to zero."""
    warmup = min(1000, steps // 10)
    if step < warmup:
        return peak * step / warmup
    return 0.5 * peak * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))


def save(net, folder):
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().cpu() for k, v in net.state_dict().items()}, folder / "model.safetensors",
              metadata={"format": "pt"})
    size = dict(width=net.position.shape[1], depth=len(net.blocks), heads=net.blocks[0].heads,
                filters=net.filters.out_channels)
    count = sum(p.numel() for p in net.parameters())
    (folder / "config.json").write_text(json.dumps({"network": size, "parameters": count}, indent=1) + "\n")
    sums = [f"{hashlib.sha256((folder / f).read_bytes()).hexdigest()}  {f}\n" for f in ("model.safetensors", "config.json")]
    (folder / "SHA256SUMS").write_text("".join(sums))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=Path(__file__).resolve().parent / "corpus")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--rate", type=float, default=1e-3)
    a = p.parse_args()
    if (a.out / "model.safetensors").exists():
        raise SystemExit(f"{a.out} holds a finished network")
    device = torch.device("cuda")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    g, g_view = (torch.Generator(device=device).manual_seed(a.seed + i) for i in (0, 10 ** 6))
    episodes = load_episodes(a.corpus, a.seed, OBSERVED + FUTURE)

    net = Kabosu().to(device)
    width = net.position.shape[1]
    head_contrast, head_future = (
        nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, out)).to(device) for out in (128, 5))
    params = [q for part in (net, head_contrast, head_future) for q in part.parameters()]
    optimiser = torch.optim.AdamW(params, lr=a.rate, weight_decay=0.05, betas=(0.9, 0.98))

    started, log = time.time(), []
    for step in range(1, a.steps + 1):
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, a.steps, a.rate)
        x = draw_batch(episodes, rng, g)
        past = x[:, OBSERVED // 2 if rng.random() < 0.5 else 0:OBSERVED]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(past)
            rows = z.flatten(0, 1)
            view = net(second_view(past, g_view)).flatten(0, 1)
            losses = {"contrast": 0.5 * contrast(head_contrast(rows), head_contrast(view)),
                      "future": 0.5 * F.smooth_l1_loss(head_future(z).float(), future_summary(x)),
                      "spreading": 0.05 * spreading(rows)}
            loss = sum(losses.values())
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimiser.step()
        if step % 500 == 0 or step == a.steps:
            log.append({"step": step, **{k: round(v.item(), 4) for k, v in losses.items()},
                        "seconds": round(time.time() - started)})
            print(json.dumps(log[-1]), flush=True)
            if not math.isfinite(loss.item()):
                raise SystemExit("the loss is not finite")
    save(net, a.out)
    record = {"args": {k: str(v) for k, v in vars(a).items()}, "log": log}
    (a.out / "train.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
