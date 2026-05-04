# SPDX-License-Identifier: CC-BY-NC-4.0
"""1D U-Net for ECG R-peak segmentation.

Frames R-peak detection as binary dense prediction: given a (B, C, L)
ECG window, predict (B, 1, L) sigmoid logits whose values peak at
R-peak positions. Training target = Gaussian-blurred binary mask
(blur σ ≈ 2 samples ≈ 16 ms @ 128 Hz). Inference: sigmoid → threshold +
non-max suppression to recover discrete peaks.

Architecture:
- Encoder: 4 downsampling blocks (Conv-BN-ReLU x2, MaxPool), channels
  32 → 64 → 128 → 256.
- Bottleneck: 1 block at 256.
- Decoder: 4 upsampling blocks (TransposedConv, concat skip, Conv-BN-ReLU x2),
  back to 32.
- Output head: 1×1 Conv → 1 channel logit.

~500K params at the default config.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 7, dropout: float = 0.0):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=pad, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv1d(out_ch, out_ch, kernel_size=kernel, padding=pad, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x): return self.net(x)


class _Down(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=7, dropout=0.0):
        super().__init__()
        self.pool = nn.MaxPool1d(2)
        self.conv = _DoubleConv(in_ch, out_ch, kernel=kernel, dropout=dropout)

    def forward(self, x): return self.conv(self.pool(x))


class _Up(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=7, dropout=0.0):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = _DoubleConv(in_ch, out_ch, kernel=kernel, dropout=dropout)

    def forward(self, x_low, x_skip):
        x = self.up(x_low)
        # Pad if needed (odd lengths after pool).
        diff = x_skip.shape[-1] - x.shape[-1]
        if diff != 0:
            x = F.pad(x, (diff // 2, diff - diff // 2))
        x = torch.cat([x_skip, x], dim=1)
        return self.conv(x)


class RPeakUNet(nn.Module):
    """1D U-Net for binary R-peak segmentation.

    Args:
        n_channels: ECG leads (default 2 for our 2-lead pipeline).
        base_channels: width of the first stage. Total params scale ~ base^2.
        depth: number of down/up stages (default 4 → 16× total downsampling).
        kernel: conv kernel size.
        dropout: dropout in conv blocks.
    """

    def __init__(
        self,
        n_channels: int = 2,
        base_channels: int = 32,
        depth: int = 4,
        kernel: int = 7,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.base_channels = base_channels
        self.depth = depth
        self.kernel = kernel

        # Stem.
        self.stem = _DoubleConv(n_channels, base_channels, kernel=kernel, dropout=dropout)
        # Encoder.
        downs = []
        ch = base_channels
        for _ in range(depth):
            downs.append(_Down(ch, ch * 2, kernel=kernel, dropout=dropout))
            ch *= 2
        self.downs = nn.ModuleList(downs)
        # Decoder.
        ups = []
        for _ in range(depth):
            ups.append(_Up(ch, ch // 2, kernel=kernel, dropout=dropout))
            ch //= 2
        self.ups = nn.ModuleList(ups)
        # Output head.
        self.out = nn.Conv1d(base_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, 1, L) logits."""
        skips = []
        h = self.stem(x); skips.append(h)
        for d in self.downs[:-1]:
            h = d(h); skips.append(h)
        h = self.downs[-1](h)  # bottleneck
        for u, sk in zip(self.ups, reversed(skips)):
            h = u(h, sk)
        return self.out(h)

    def predict_peaks(
        self,
        sig: np.ndarray,
        threshold: float = 0.5,
        nms_radius: int = 19,  # 150 ms at 128 Hz
        device: str = "cuda",
        chunk_samples: int = 128 * 60,  # process in 60s windows
    ) -> np.ndarray:
        """Run inference on a long signal and return R-peak sample indices.

        sig: (C, L) float32.
        Returns: (n_peaks,) int64 sample indices.
        """
        self.eval()
        if sig.ndim != 2 or sig.shape[0] != self.n_channels:
            raise ValueError(f"expected ({self.n_channels}, L), got {sig.shape}")
        L = sig.shape[1]
        # Chunk inference with overlap.
        overlap = nms_radius * 2
        probs = np.zeros(L, dtype=np.float32)
        with torch.no_grad():
            for start in range(0, L, chunk_samples - overlap):
                end = min(L, start + chunk_samples)
                chunk = sig[:, start:end]
                # Pad to multiple of 2^depth so U-Net length math works.
                stride = 2 ** self.depth
                pad = (stride - (chunk.shape[1] % stride)) % stride
                if pad:
                    chunk = np.pad(chunk, ((0, 0), (0, pad)))
                t = torch.from_numpy(chunk).float().unsqueeze(0).to(device)
                logits = self.forward(t)
                p = torch.sigmoid(logits)[0, 0].cpu().numpy()
                if pad: p = p[:-pad]
                # Take max in overlap region.
                if start == 0:
                    probs[start:end] = p
                else:
                    probs[start: start + overlap] = np.maximum(
                        probs[start: start + overlap], p[:overlap])
                    probs[start + overlap: end] = p[overlap:]
                if end == L: break
        # NMS: greedy peak picking with min-distance constraint.
        candidates = np.where(probs > threshold)[0]
        if candidates.size == 0:
            return np.array([], dtype=np.int64)
        order = np.argsort(-probs[candidates])
        kept = []
        taken = np.zeros(L, dtype=bool)
        for idx in candidates[order]:
            if not taken[idx]:
                kept.append(idx)
                lo = max(0, idx - nms_radius)
                hi = min(L, idx + nms_radius + 1)
                taken[lo:hi] = True
        return np.array(sorted(kept), dtype=np.int64)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "arch": "RPeakUNet",
            "n_channels": self.n_channels,
            "base_channels": self.base_channels,
            "depth": self.depth,
            "kernel": self.kernel,
            "state_dict": self.state_dict(),
        }, path)

    @classmethod
    def load(cls, path, device: str = "cpu") -> "RPeakUNet":
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
        m = cls(
            n_channels=ckpt["n_channels"],
            base_channels=ckpt["base_channels"],
            depth=ckpt["depth"],
            kernel=ckpt["kernel"],
        )
        m.load_state_dict(ckpt["state_dict"])
        m.to(device).eval()
        return m
