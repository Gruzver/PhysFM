"""Parameter-free and fixed-kernel features of one window: 62 level statistics and a compact Hydra block."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

N_STATS = 62


def fill_missing(x):
    """NaN or inf -> the channel's finite mean in that window (0 if none), float64 [N, T]."""
    x = np.asarray(x, np.float64)
    bad = ~np.isfinite(x)
    if bad.any():
        x = np.where(bad, np.nan, x)
        count = (~bad).sum(-1, keepdims=True)
        mean = np.where(count > 0, np.nansum(x, axis=-1, keepdims=True) / np.maximum(count, 1), 0.0)
        x = np.where(np.isnan(x), mean, x)
    return x


def _slope(x):
    """Least-squares slope per row of x [N, k] (units per step)."""
    k = x.shape[1]
    t = np.arange(k) - (k - 1) / 2
    return (x * t).sum(1) / (t * t).sum()


def level_stats(x):
    """x float64 [N, T] -> float64 [N, 62]."""
    N, T = x.shape
    f = []
    last = x[:, -1]
    mean = x.mean(1)
    std = x.std(1)
    # level and recency, raw units
    f += [last] + [x[:, -k:].mean(1) for k in (4, 16, 64, 128, 256)] + [mean]
    f += [x[:, -k:].std(1) for k in (16, 64, 256)] + [std]
    q = np.percentile(x, [0, 5, 25, 50, 75, 95, 100], axis=1)
    f += list(q)
    f += [x[:, -64:].min(1), x[:, -64:].max(1)]
    f += [_slope(x[:, -k:]) for k in (16, 64)] + [_slope(x)]
    d = np.diff(x, axis=1)
    f += [np.abs(d).mean(1), d.std(1), d[:, -1], d[:, -16:].mean(1)]
    f += list(np.percentile(d, [5, 95], axis=1))
    # position of the latest values within the window
    rng = q[-1] - q[0]
    safe_rng = np.where(rng > 0, rng, 1.0)
    safe_std = np.where(std > 0, std, 1.0)
    f += [(last - q[0]) / safe_rng, (last - mean) / safe_std, (x[:, -16:].mean(1) - mean) / safe_std]
    f += [(T - 1 - x.argmax(1)) / T, (T - 1 - x.argmin(1)) / T]
    # shape of the standardised signal
    z = (x - mean[:, None]) / safe_std[:, None]
    f += [(z ** 3).mean(1), (z ** 4).mean(1)]
    spec = np.abs(np.fft.rfft(z, n=2 * T, axis=1)) ** 2
    acf = np.fft.irfft(spec, axis=1)[:, :T]
    acf = acf / np.where(acf[:, :1] > 0, acf[:, :1], 1.0)
    f += [acf[:, lag] if lag < T else np.zeros(N) for lag in (1, 2, 4, 8, 16, 32, 64)]
    sign = np.signbit(z)
    f += [(sign[:, 1:] != sign[:, :-1]).mean(1)]
    f += [((x[:, 1:-1] > x[:, :-2]) & (x[:, 1:-1] >= x[:, 2:])).mean(1)]
    f += [(z > 0).mean(1)]
    # relative power in 16 log-spaced bands of cycles per sample (length-agnostic)
    power = np.abs(np.fft.rfft(z, axis=1)) ** 2
    freq = np.fft.rfftfreq(T)
    power = power / np.maximum(power[:, 1:].sum(1, keepdims=True), 1e-12)
    edges = np.geomspace(1 / 512, 0.5 + 1e-9, 17)
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = (freq >= lo) & (freq < hi)
        f.append(np.log(power[:, band].sum(1) + 1e-6) if band.any() else np.full(N, np.log(1e-6)))
    out = np.stack(f, 1)
    assert out.shape[1] == N_STATS, out.shape
    return out


def make_kernels(groups, kernels, seed=17):
    """Fixed random kernels [2, groups * kernels, 1, 9] (zero mean, unit L1 norm): row 0 for the standardised signal,
    row 1 for its first difference. Nothing here is trained; the released weights file stores them."""
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(2, groups * kernels, 1, 9, generator=gen, dtype=torch.float64)
    w = w - w.mean(-1, keepdim=True)
    return (w / w.abs().sum(-1, keepdim=True)).float()


class Hydra:
    """Random dilated kernels in groups; per group and time step the kernel with the largest response collects that
    response (soft count). Applied to the standardised signal and to its first difference."""

    def __init__(self, groups=2, kernels=4, dilations=(1, 2, 4, 8), seed=17, w=None):
        self.w = make_kernels(groups, kernels, seed) if w is None else w.float().clone()
        self.groups, self.kernels, self.dilations = groups, kernels, dilations

    @property
    def width(self):
        return 2 * self.groups * self.kernels * len(self.dilations)

    @torch.inference_mode()
    def __call__(self, z):
        """z float64 [N, T] standardised -> float64 [N, width]."""
        feats = []
        N = z.shape[0]
        for i, s in enumerate((z, np.diff(z, axis=1, prepend=z[:, :1]))):
            s = torch.from_numpy(np.ascontiguousarray(s, np.float32)).unsqueeze(1)
            T = s.shape[-1]
            for d in self.dilations:
                out = F.conv1d(s, self.w[i], padding=4 * d, dilation=d).view(N, self.groups, self.kernels, T)
                mx, idx = out.max(2)
                counts = torch.zeros(N, self.groups, self.kernels).scatter_add_(2, idx, mx)
                feats.append(counts.view(N, -1) / T)
        out = torch.cat(feats, 1).double().numpy()
        return np.sign(out) * np.sqrt(np.abs(out))


def fixed_features(rows, hydra):
    """rows float64 [N, T], all finite -> [62 level statistics | Hydra counts], float64 [N, 62 + hydra.width]."""
    mean, std = rows.mean(1, keepdims=True), rows.std(1, keepdims=True)
    return np.concatenate((level_stats(rows), hydra((rows - mean) / np.where(std > 0, std, 1.0))), -1)
