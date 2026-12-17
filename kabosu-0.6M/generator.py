"""Synthetic multichannel recordings, made on the GPU during training (the generator of Kabosu-0.8M, unchanged).

Hidden sources are sums of trends, periodic parts, coloured noise and events, or random walks. Sensors mix the sources
with delays, a response curve, noise, a scale over several orders of magnitude and an offset.

Known flaw: the coloured noise is made with a circular Fourier transform, so the end of a window joins its start and a
little of the future leaks into the observed part.
"""
from __future__ import annotations

import math

import torch


def _u(shape, g, dev, lo=0.0, hi=1.0):
    return lo + (hi - lo) * torch.rand(shape, generator=g, device=dev)


def _logu(shape, g, dev, lo, hi):
    return torch.exp(_u(shape, g, dev, math.log(lo), math.log(hi)))


def coloured_noise(B, S, T, g, dev):
    """Power-law noise 1/f^beta, beta in [0, 2.5], unit variance."""
    beta = _u((B, S, 1), g, dev, 0.0, 2.5)
    spec = torch.complex(torch.randn(B, S, T // 2 + 1, generator=g, device=dev),
                         torch.randn(B, S, T // 2 + 1, generator=g, device=dev))
    f = torch.fft.rfftfreq(T, device=dev).clamp_min(1.0 / T)
    x = torch.fft.irfft(spec * f.pow(-beta / 2), n=T)
    return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-8)


def periodic(B, S, T, g, dev, t):
    """0-3 sinusoids with log-uniform period 4..2T, random harmonics (square/saw-like), amplitude modulation."""
    out = torch.zeros(B, S, T, device=dev)
    for _ in range(3):
        on = (_u((B, S, 1), g, dev) < 0.6).float()
        period = _logu((B, S, 1), g, dev, 4.0, 2.0 * T)
        phase = _u((B, S, 1), g, dev, 0, 2 * math.pi)
        amp = _logu((B, S, 1), g, dev, 0.1, 1.0)
        harm = _u((B, S, 1), g, dev)
        base = torch.zeros(B, S, T, device=dev)
        for k in range(1, 6):
            weight = torch.where(harm < 0.5, (k == 1) * 1.0, 1.0 / k * ((k % 2 == 1) | (harm > 0.75)))
            base = base + weight * torch.sin(2 * math.pi * k * t / period + k * phase)
        mod = 1 + _u((B, S, 1), g, dev, 0, 0.8) * torch.sin(2 * math.pi * t / _logu((B, S, 1), g, dev, 32, 4 * T))
        out = out + on * amp * base * mod
    return out


def trend(B, S, T, g, dev, t):
    s = t / T
    kind = _u((B, S, 1), g, dev)
    a = torch.randn(B, S, 3, generator=g, device=dev)
    poly = a[..., :1] * s + a[..., 1:2] * s ** 2
    rate = _logu((B, S, 1), g, dev, 0.5, 20)
    expo = torch.exp(-rate * s) * a[..., 2:3]
    centre = _u((B, S, 1), g, dev, 0.1, 0.9)
    logistic = torch.sigmoid((s - centre) * rate * 3) * a[..., 2:3]
    return torch.where(kind < 0.4, poly, torch.where(kind < 0.7, expo, logistic)) * (kind < 0.85)


def events(B, S, T, g, dev, t):
    """Level shifts, variance changes, spikes, bursts and on/off cycling."""
    out = torch.zeros(B, S, T, device=dev)
    gain = torch.ones(B, S, T, device=dev)
    # level shifts
    for _ in range(2):
        on = (_u((B, S, 1), g, dev) < 0.3).float()
        at = _u((B, S, 1), g, dev, 0, T)
        width = _logu((B, S, 1), g, dev, 0.5, 40)
        out = out + on * torch.randn(B, S, 1, generator=g, device=dev) * torch.sigmoid((t - at) / width)
    # variance change
    on = (_u((B, S, 1), g, dev) < 0.25).float()
    at = _u((B, S, 1), g, dev, 0, T)
    gain = gain * (1 + on * (_logu((B, S, 1), g, dev, 0.2, 5) - 1) * torch.sigmoid((t - at) / 5))
    # spikes
    spikes = (_u((B, S, T), g, dev) < _logu((B, S, 1), g, dev, 1e-4, 0.03)) * (_u((B, S, 1), g, dev) < 0.3)
    out = out + spikes * torch.randn(B, S, T, generator=g, device=dev) * 4
    # bursts of oscillation with decay
    on = (_u((B, S, 1), g, dev) < 0.25).float()
    at = _u((B, S, 1), g, dev, 0, T)
    since = (t - at).clamp_min(0)
    burst = torch.exp(-since / _logu((B, S, 1), g, dev, 4, 128)) * torch.sin(since * _logu((B, S, 1), g, dev, 0.05, 2.5))
    out = out + on * (t >= at) * burst * 2
    # on/off cycling (duty cycle)
    on = (_u((B, S, 1), g, dev) < 0.2).float()
    period = _logu((B, S, 1), g, dev, 16, T)
    duty = _u((B, S, 1), g, dev, 0.1, 0.9)
    square = (((t / period) + _u((B, S, 1), g, dev)) % 1 < duty).float()
    out = out * (1 - on) + on * (out + square * 2)
    return out, gain


def warp(x, g, dev):
    """Random per-channel output nonlinearity: identity, saturation, exp, abs, rectification or quantisation."""
    B, C, T = x.shape
    k = _u((B, C, 1), g, dev)
    z = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-8)
    sat = torch.tanh(z * _u((B, C, 1), g, dev, 0.3, 2))
    ex = torch.exp(z * _u((B, C, 1), g, dev, 0.2, 0.8))
    rect = torch.relu(z - _u((B, C, 1), g, dev, -1, 1))
    step = _logu((B, C, 1), g, dev, 0.05, 0.5)
    quant = torch.round(z / step) * step
    out = torch.where(k < 0.55, z, torch.where(k < 0.68, sat, torch.where(k < 0.78, ex, torch.where(k < 0.86, z.abs(),
                      torch.where(k < 0.94, rect, quant)))))
    return out


def synth_batch(B, T, C, g, dev):
    """[B, T, C] raw-valued windows."""
    S = 3
    t = torch.arange(T, device=dev, dtype=torch.float32)[None, None]
    noise_amp = _logu((B, S, 1), g, dev, 0.02, 1.0)
    src = (periodic(B, S, T, g, dev, t) + trend(B, S, T, g, dev, t)
           + noise_amp * coloured_noise(B, S, T, g, dev))
    ev, gain = events(B, S, T, g, dev, t)
    src = (src + ev) * gain
    # random walk sources for some samples
    walk = (_u((B, S, 1), g, dev) < 0.2).float()
    src = src * (1 - walk) + walk * torch.cumsum(torch.randn(B, S, T, generator=g, device=dev), -1) / math.sqrt(T) * 3
    # channels mix sources (sparse-ish weights) with per-channel delays, plus channel noise
    w = torch.randn(B, C, S, generator=g, device=dev) * (_u((B, C, S), g, dev) < 0.7)
    w[..., 0] = w[..., 0] + (w.abs().sum(-1) == 0)
    mixed = torch.einsum("bcs,bst->bct", w, src)
    delay = (_u((B, C, 1), g, dev) * 24 * (_u((B, C, 1), g, dev) < 0.3)).long()
    idx = (torch.arange(T, device=dev)[None, None] - delay).clamp_min(0)
    mixed = torch.gather(mixed, 2, idx)
    mixed = mixed + _logu((B, C, 1), g, dev, 0.005, 0.3) * torch.randn(B, C, T, generator=g, device=dev) * mixed.std(-1, keepdim=True)
    x = warp(mixed, g, dev)
    scale = _logu((B, C, 1), g, dev, 1e-3, 1e4)
    offset = torch.randn(B, C, 1, generator=g, device=dev) * scale * _logu((B, C, 1), g, dev, 0.1, 30)
    x = x * scale + offset
    return x.transpose(1, 2).contiguous()
