"""Self-supervised pretraining of KabosuNet from scratch (no Saturn weights, no CAFE recordings).

Objectives on windows of 512 steps (plus a 64-step continuation that the model never sees):
  recon   masked patch reconstruction of the standardised signal (input space)
  latent  prediction of an EMA teacher's tokens at masked positions (feature space, data2vec / OTISv2 style)
  koleo   KoLeo spreading of per-channel embeddings (against feature collapse, OTISv2)
  future  from the unmasked view's per-channel mean token: the next 64 steps as 4 patch means and a log spread, in
          units of the window's own mean and standard deviation (forecasting-aware)
Data: diverse synthetic series (synth.py, 85% of each batch) and FactoryNet robot simulations (15%).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..checkpoint import count_parameters
from ..network import PATCH, KabosuNet
from .data import load_episodes
from .synth import synth_batch

FUTURE = 64
CONTEXT = 512


def koleo(z, eps=1e-8):
    """Kozachenko-Leonenko spreading term on L2-normalised rows (Sablayrolles et al. 2019)."""
    z = F.normalize(z.float(), dim=-1)
    with torch.no_grad():
        dots = z @ z.T
        dots.fill_diagonal_(-2)
        nn_idx = dots.argmax(1)
    dist = (z - z[nn_idx]).norm(dim=-1)
    return -torch.log(dist + eps).mean()


def cosine_schedule(step, total, warmup, peak):
    if step < warmup:
        return peak * step / warmup
    return 0.5 * peak * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def robot_episodes(args):
    """The simulation episodes long enough for a context and its continuation."""
    episodes, _ = load_episodes(args.shards, args.seed)
    kept = [e for e in episodes if len(e) >= CONTEXT + FUTURE]
    print(f"episodes before/after the length filter (>= {CONTEXT + FUTURE} steps): {len(episodes)}/{len(kept)}", flush=True)
    return kept


def slices(episodes, n, C, rng):
    out = np.empty((n, CONTEXT + FUTURE, C), np.float32)
    for i, k in enumerate(rng.integers(len(episodes), size=n)):
        e = episodes[k]
        s = rng.integers(len(e) - CONTEXT - FUTURE + 1)
        out[i] = e[s:s + CONTEXT + FUTURE, rng.choice(e.shape[1], C, replace=False)]
    return out


def batch(args, robot, rng, g, dev):
    C = int(rng.choice([1, 2, 3, 4, 6, 8]))
    B = max(16, args.tokens // (C * CONTEXT // PATCH))
    # half of --real-frac: the run that made the released weights drew nothing for the other half
    n_robot = int(B * args.real_frac / 2) if robot else 0
    parts = [synth_batch(B - n_robot, CONTEXT + FUTURE, C, g, dev)]
    if n_robot:
        parts.append(torch.from_numpy(slices(robot, n_robot, C, rng)).to(dev))
    x = torch.cat(parts)
    flip = (torch.rand(x.shape[0], 1, C, device=dev, generator=g) < 0.5) * -2 + 1      # random sign per channel
    return (x * flip).float()


def future_targets(x):
    """x [B, T+F, C] -> [B, C, 5]: 4 future patch means and log future spread, in window units."""
    ctx, fut = x[:, :CONTEXT].transpose(1, 2), x[:, CONTEXT:].transpose(1, 2)
    var, mean = torch.var_mean(ctx, -1, unbiased=False, keepdim=True)
    sd = (var + 1e-8).sqrt()
    zf = (fut - mean) / sd
    means = zf.reshape(*zf.shape[:2], 4, -1).mean(-1)
    spread = torch.log(fut.std(-1, unbiased=False, keepdim=True) / sd + 1e-3)
    return torch.cat((means, spread), -1).clamp(-20, 20)


def augment(ctx, g):
    """Second view: random resized crop (60-100 % of the window), per-channel gain and additive jitter."""
    B, T, C = ctx.shape
    dev = ctx.device
    L = (0.6 + 0.4 * torch.rand(B, 1, device=dev, generator=g)) * (T - 1)
    start = torch.rand(B, 1, device=dev, generator=g) * (T - 1 - L)
    pos = start + torch.linspace(0, 1, T, device=dev)[None] * L
    lo = pos.floor().long().clamp(0, T - 1)
    hi = (lo + 1).clamp(max=T - 1)
    w = (pos - lo)[..., None]
    v = torch.gather(ctx, 1, lo[..., None].expand(-1, -1, C)) * (1 - w) + torch.gather(ctx, 1, hi[..., None].expand(-1, -1, C)) * w
    sd = v.std(1, keepdim=True)
    gain = torch.exp(0.1 * torch.randn(B, 1, C, device=dev, generator=g))
    jitter = torch.randn(v.shape, device=dev, generator=g) * sd * 0.1 * torch.rand(B, 1, 1, device=dev, generator=g)
    return v * gain + jitter


def info_nce(a, b, tau=0.1):
    a, b = F.normalize(a.float(), dim=-1), F.normalize(b.float(), dim=-1)
    logits = a @ b.T / tau
    target = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--conv", type=int, default=32, help="channels of the 41-step convolutional tokenizer branch")
    p.add_argument("--w-contrast", type=float, default=0.5)
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--tokens", type=int, default=32768, help="tokens per batch (windows x channels x patches)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--mask", type=float, default=0.5)
    p.add_argument("--w-recon", type=float, default=1.0)
    p.add_argument("--w-latent", type=float, default=1.0)
    p.add_argument("--w-koleo", type=float, default=0.05)
    p.add_argument("--w-future", type=float, default=0.5)
    p.add_argument("--real-frac", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--corpus", type=Path, default=Path("corpus/raw"), help="folder with the two shards (scripts/fetch_corpus.py)")
    p.add_argument("--shards", type=Path, nargs="*", default=None)
    p.add_argument("--stop-after", type=int, default=0,
                   help="replay only: stop after this many steps of the full schedule, without saving a model")
    args = p.parse_args()
    if args.shards is None:
        args.shards = [args.corpus / "factorynet-sim-nominal-008.parquet",
                       args.corpus / "factorynet-sim-counterfactual-009.parquet"]
    for name in ("model.pt", "replay.json"):
        if (args.out / name).exists():
            raise SystemExit(f"{args.out / name} exists: refusing to overwrite a finished run")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    rng = np.random.default_rng(args.seed)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    robot = robot_episodes(args) if args.real_frac > 0 else []

    model = KabosuNet(args.width, args.depth, args.heads, conv=args.conv).to(dev)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    W = args.width
    recon_head = nn.Linear(W, 2 * PATCH).to(dev)
    latent_head = nn.Sequential(nn.Linear(W, W), nn.GELU(), nn.Linear(W, W)).to(dev)
    future_head = nn.Sequential(nn.Linear(W, W), nn.GELU(), nn.Linear(W, 5)).to(dev)
    contrast_head = nn.Sequential(nn.Linear(W, W), nn.GELU(), nn.Linear(W, 128)).to(dev)
    params = [*model.parameters(), *recon_head.parameters(), *latent_head.parameters(), *future_head.parameters(),
              *contrast_head.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05, betas=(0.9, 0.98))
    log = []
    started = time.time()
    for step in range(1, (args.stop_after or args.steps) + 1):
        for group in opt.param_groups:
            group["lr"] = cosine_schedule(step, args.steps, min(1000, args.steps // 10), args.lr)
        x = batch(args, robot, rng, g, dev)
        ctx = x[:, :CONTEXT]
        B, _, C = ctx.shape
        P = CONTEXT // PATCH
        mask = torch.rand(B, C, P, device=dev, generator=g) < args.mask
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                _, t_blocks = teacher(ctx, return_blocks=True)
                target = sum(F.layer_norm(b.float(), b.shape[-1:]) for b in t_blocks[-2:]) / 2
            final, s_blocks = model(ctx, mask=mask, return_blocks=True)
            feats, _, _ = KabosuNet.prepare(ctx)
            recon_target = feats[..., :2 * PATCH]
            loss_recon = F.mse_loss(recon_head(final[mask]).float(), recon_target[mask].float())
            loss_latent = F.smooth_l1_loss(latent_head(final[mask]).float(), target[mask], beta=1.0)
            # the readout CAFE uses: unmasked view, per-channel time mean of the middle block
            _, full_blocks = model(ctx, return_blocks=True)
            mid = full_blocks[args.depth // 2 - 1].mean(2)
            loss_koleo = koleo(mid.reshape(B * C, -1))
            pred_future = future_head(mid).float()
            loss_contrast = torch.zeros((), device=dev)
            if args.w_contrast:
                _, aug_blocks = model(augment(ctx, g), return_blocks=True)
                mid2 = aug_blocks[args.depth // 2 - 1].mean(2)
                loss_contrast = info_nce(contrast_head(mid.reshape(B * C, -1)), contrast_head(mid2.reshape(B * C, -1)))
            loss_future = F.smooth_l1_loss(pred_future, future_targets(x), beta=1.0)
            loss = (args.w_recon * loss_recon + args.w_latent * loss_latent + args.w_koleo * loss_koleo
                    + args.w_future * loss_future + args.w_contrast * loss_contrast)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        momentum = 1 - (1 - 0.996) * (math.cos(math.pi * step / args.steps) + 1) / 2
        with torch.no_grad():
            for pt, ps in zip(teacher.parameters(), model.parameters()):
                pt.lerp_(ps, 1 - momentum)
        if step % 200 == 0 or step == args.steps or step == args.stop_after:
            row = {"step": step, "loss": loss.item(), "recon": loss_recon.item(), "latent": loss_latent.item(),
                   "koleo": loss_koleo.item(), "future": loss_future.item(), "contrast": loss_contrast.item(), "seconds": round(time.time() - started, 1)}
            log.append(row)
            print(json.dumps(row), flush=True)
            if not all(math.isfinite(v) for v in row.values()):
                raise SystemExit("non-finite loss")
    if args.stop_after:
        (args.out / "replay.json").write_text(json.dumps(log, indent=1) + "\n")
        return
    torch.save({"config": {"width": args.width, "depth": args.depth, "heads": args.heads, "conv": args.conv},
                "model": model.state_dict(), "teacher": teacher.state_dict()}, args.out / "model.pt")
    meta = {"args": {k: str(v) for k, v in vars(args).items()}, "parameters": count_parameters(model),
            "seconds": round(time.time() - started, 1), "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() // 2**20,
            "log": log}
    (args.out / "train.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("parameters", count_parameters(model), "seconds", meta["seconds"])


if __name__ == "__main__":
    main()
