"""KabosuNet: a small patch Transformer over all channel x time tokens, trained from scratch without any Saturn weights.

Front end per channel: the window is standardised; each 16-step patch of the standardised signal and of its first
difference, plus the patch mean and spread, becomes one token; a convolution branch over the same two signals adds the
per-patch mean and maximum of its channels; the window level (signed log mean, log std) is added back as an embedding.
Blocks attend across time and channels. Readout: per channel, the time mean of the middle block; the blocks after it
and the final norm take part in pretraining only and do not affect the embedding.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH = 16


class Block(nn.Module):
    """One pre-norm Transformer layer. The attribute name ``layer`` is part of the weight keys."""

    def __init__(self, width, heads):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, activation="gelu",
                                                batch_first=True, norm_first=True)

    def forward(self, x):
        return self.layer(x)


class KabosuNet(nn.Module):
    """Tokens are (channel, patch) pairs. ``mask`` in ``forward`` serves pretraining."""

    def __init__(self, width=128, depth=4, heads=2, max_patches=32, conv=0):
        super().__init__()
        self.width, self.depth, self.conv = width, depth, conv
        self.embed = nn.Linear(2 * PATCH + 2 + 2 * conv, width)
        if conv:   # Mantis-style branch: kernels of 41 steps over the signal and its difference, pooled per patch
            self.convs = nn.Conv1d(2, conv, 41, padding=20)
        self.level = nn.Sequential(nn.Linear(2, width), nn.LayerNorm(width))
        self.position = nn.Parameter(torch.randn(max_patches, width) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)

    @staticmethod
    def prepare(x):
        """x [B, T, C] raw -> patch features [B, C, P, 34], level stats [B, C, 2], standardised signal [B, C, T]."""
        B, T, C = x.shape
        T = T - T % PATCH
        s = x[:, :T].transpose(1, 2).float()
        var, mean = torch.var_mean(s, dim=-1, unbiased=False, keepdim=True)
        z = (s - mean) * (var + 1e-8).rsqrt()
        d = torch.diff(z, dim=-1, prepend=z[..., :1])
        zp = z.reshape(B, C, -1, PATCH)
        dp = d.reshape(B, C, -1, PATCH)
        pm, ps = zp.mean(-1, keepdim=True), zp.std(-1, keepdim=True, unbiased=False)
        feats = torch.cat((zp - pm, dp, pm, ps), -1)
        level = torch.cat((mean.sign() * mean.abs().log1p(), var.sqrt().log1p()), -1)
        return feats, level, z

    def forward(self, x, mask=None, return_blocks=False):
        """mask [B, C, P] bool (True = hidden). Returns final tokens [B, C, P, W] (and every block's output)."""
        feats, level, z = self.prepare(x)
        B, C, P, _ = feats.shape
        if self.conv:
            d = torch.diff(z, dim=-1, prepend=z[..., :1])
            h = F.gelu(self.convs(torch.stack((z, d), 2).reshape(B * C, 2, -1).to(self.convs.weight.dtype)))
            h = h.reshape(B, C, self.conv, P, PATCH)
            feats = torch.cat((feats, h.mean(-1).transpose(2, 3), h.amax(-1).transpose(2, 3)), -1)
        tok = self.embed(feats)
        if mask is not None:
            tok = torch.where(mask[..., None], self.mask_token.to(tok.dtype), tok)
        tok = tok + 0.5 * self.level(level)[:, :, None] + self.position[:P]
        tok = tok.reshape(B, C * P, -1)
        outs = []
        for block in self.blocks:
            tok = block(tok)
            outs.append(tok.reshape(B, C, P, -1))
        final = self.norm(tok).reshape(B, C, P, -1)
        return (final, outs) if return_blocks else final

    def readout(self, x):
        """Per-channel time mean of the middle block (block depth / 2): [B, T, C] -> [B, C, width]."""
        _, blocks = self.forward(x, return_blocks=True)
        return blocks[self.depth // 2 - 1].mean(2)
