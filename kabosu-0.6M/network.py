"""Kabosu: a small Transformer over all sensor x time patches of a recording, trained from scratch on synthetic signals.

One forward pass per recording. Every sensor is standardised and cut into patches of 16 samples. A patch becomes one
token from its samples, their differences, its mean and spread, and the mean and maximum of 32 learned filters; the level and
size of the sensor are added as an embedding. Every token attends to every token of the recording. The embedding of a
sensor is the mean and the maximum over time of the last block: two times the width of the network.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH = 16
PLACES = 32                # learned positions in time: one per patch of a window of 512 samples


class Block(nn.Module):
    """Pre-norm Transformer layer with attention over all tokens."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x):
        n, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, length, width))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Kabosu(nn.Module):
    def __init__(self, width=128, depth=3, heads=2, filters=32):
        super().__init__()
        self.filters = nn.Conv1d(2, filters, 41, padding=20)
        self.embed = nn.Linear(2 * PATCH + 2 + 2 * filters, width)
        self.level = nn.Sequential(nn.Linear(2, width), nn.LayerNorm(width))
        self.position = nn.Parameter(torch.randn(PLACES, width) * 0.02)
        self.offset = nn.Parameter(torch.randn(width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))

    def places(self, patches):
        """Positions of the patches. A recording longer than 512 samples spreads the 32 learned places over its length."""
        centre = torch.arange(patches, device=self.position.device) + 0.5
        if patches > PLACES:
            centre = centre * (PLACES / patches)
        q = (centre - 0.5).clamp(0, PLACES - 1)
        low = q.floor().long()
        high = (low + 1).clamp(max=PLACES - 1)
        w = (q - low)[:, None]
        return self.position[low] * (1 - w) + self.position[high] * w

    def tokens(self, x):
        """x [recordings, time, sensors] -> [recordings, sensors, patches, width]"""
        n, time, sensors = x.shape
        time -= time % PATCH
        s = x[:, :time].transpose(1, 2).float().reshape(n * sensors, time)
        var, mean = torch.var_mean(s, -1, unbiased=False, keepdim=True)
        z = (s - mean) * (var + 1e-8).rsqrt()
        d = torch.diff(z, dim=-1, prepend=z[:, :1])
        level = torch.cat((mean.sign() * mean.abs().log1p(), var.sqrt().log1p()), -1)
        h = F.gelu(self.filters(torch.stack((z, d), 1))).unflatten(-1, (-1, PATCH))
        zp, dp = z.unflatten(-1, (-1, PATCH)), d.unflatten(-1, (-1, PATCH))
        m = zp.mean(-1, keepdim=True)
        f = torch.cat((zp - m, dp, m, zp.std(-1, keepdim=True, unbiased=False),
                       h.mean(-1).transpose(1, 2), h.amax(-1).transpose(1, 2)), -1)
        t = self.embed(f) + 0.5 * self.level(level)[:, None] + self.places(f.shape[1]) + self.offset
        return t.view(n, sensors, f.shape[1], -1)

    def forward(self, x):
        """x [recordings, time, sensors], raw values -> embedding [recordings, sensors, 2 * width]"""
        t = self.tokens(x)
        n, sensors, patches, width = t.shape
        y = t.reshape(n, sensors * patches, width)
        for block in self.blocks:
            y = block(y)
        y = y.view(n, sensors, patches, width)
        return torch.cat((y.mean(2), y.amax(2)), -1)
