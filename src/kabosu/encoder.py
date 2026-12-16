"""The encoder: network readout, 62 level statistics and a compact Hydra block, per channel, with fixed settings.

Per channel the embedding is [network mid-block time mean (128) | statistics (62) | Hydra (64)], 254 values; the
embedding of a recording is the channels side by side. The network reads recordings longer than 512 samples as
512-sample chunks taken from the end and averages its readout over them; statistics and Hydra read the whole
recording.
"""
from __future__ import annotations

import numpy as np
import torch

from .features import N_STATS, Hydra, fill_missing, fixed_features
from .network import PATCH
from .weights import load_weights

CHUNK = 512                # samples the network reads at once
TOKENS_PER_PASS = 65536    # bounds recordings x channels x patches in one network pass


class KabosuEncoder:
    """The released encoder has all three blocks; ``network=None`` leaves the first out (statistics and Hydra only)."""

    def __init__(self, network, kernels, hydra, device=None):
        """network: an KabosuNet or None; kernels: the fixed Hydra kernels; hydra: the "hydra" entry of config.json."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.network = None if network is None else network.to(self.device).eval()
        self.hydra = Hydra(hydra["groups"], hydra["kernels"], tuple(hydra["dilations"]), w=kernels)

    @classmethod
    def from_pretrained(cls, folder, device=None, digests=None):
        """Load the released files from ``folder``. Their SHA-256 is checked against ``digests``, or else against the
        folder's ``SHA256SUMS`` if it has one."""
        network, kernels, config = load_weights(folder, digests)
        return cls(network, kernels, config["hydra"], device)

    @property
    def width_per_channel(self):
        return (0 if self.network is None else self.network.width) + N_STATS + self.hydra.width

    def _network(self, clean):
        """clean float64 [n, C, T] -> [n, C, width], the mean of the readout over the chunks (the earliest chunk
        overlaps the next one when T is not a multiple of CHUNK)."""
        n, C, T = clean.shape
        starts = sorted(max(0, s) for s in range(T - CHUNK, -CHUNK, -CHUNK))      # at most one start is clipped to 0
        total = 0.0
        for start in starts:
            values = torch.from_numpy(clean[:, :, start:start + CHUNK].astype(np.float32)).transpose(1, 2)
            batch = max(1, TOKENS_PER_PASS // (C * max(1, values.shape[1] // PATCH)))
            parts = [self.network.readout(v.to(self.device)).float().cpu() for v in values.split(batch)]
            total = total + torch.cat(parts).numpy().astype(np.float64)
        return total / len(starts)

    @torch.inference_mode()
    def embed(self, x):
        """[n, C, T] -> float32 [n, C * width_per_channel]. NaN and inf are replaced by the channel's mean. The network
        reads whole patches: for T < CHUNK it leaves out the last T % PATCH samples (statistics and Hydra do not)."""
        x = np.asarray(x)
        n, C, T = x.shape
        if self.network is not None and T < PATCH:
            raise ValueError(f"the network needs at least {PATCH} samples per recording, got {T}")
        rows = fill_missing(x.reshape(n * C, T))
        parts = [] if self.network is None else [self._network(rows.reshape(n, C, T))]
        parts.append(fixed_features(rows, self.hydra).reshape(n, C, -1))
        z = np.concatenate(parts, -1).reshape(n, -1)
        return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
