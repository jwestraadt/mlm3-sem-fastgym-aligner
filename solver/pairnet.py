"""PairNet: where the optimum is, from two frames that differ along one control axis.

The two frames A and B show the same field; B is ``s`` lattice steps from A along one axis (focus, stigmator X or
stigmator Y). The network works on power spectra, like the Gaussian pair fit it is meant to stand in for, and its
three outputs (one per control axis: focus, stigmator X, stigmator Y) are dimensionless, so the pair itself sets
the scale:

* along the pair's own axis: ``r = (optimum - A) / (B - A)``. 0 means A is at the optimum, 1 means B is,
  0.5 means the optimum is midway.
* for the other two axes: ``u = (A - optimum, in DAC) / (B - A, in DAC)``.

With ``axes=False`` the network only knows focus pairs: outputs are ``r, ux, uy``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralFrontEnd(nn.Module):
    """Two micrograph crops -> block-averaged log power spectra, their difference, and frequency coordinates."""

    def __init__(self, crop: int = 256, blk: int = 4):
        super().__init__()
        self.crop, self.blk = crop, blk
        w = torch.hann_window(crop, periodic=False)
        self.register_buffer("win", w[:, None] * w[None, :], persistent=False)
        n = crop // blk
        k = (torch.arange(n) * blk + (blk - 1) / 2 - crop // 2) / crop  # cycles per pixel at block centres
        ky, kx = torch.meshgrid(k, k, indexing="ij")
        self.register_buffer("coords", torch.stack([kx, ky, torch.hypot(kx, ky)]) * 2.0, persistent=False)

    def log_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - x.mean(dim=(-2, -1), keepdim=True)) * self.win
        p = torch.fft.fftshift(torch.fft.fft2(x).abs().square(), dim=(-2, -1))
        return torch.log(F.avg_pool2d(p[:, None], self.blk)[:, 0] + 1.0)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        la, lb = self.log_spectrum(a), self.log_spectrum(b)
        level = 0.5 * (la + lb).mean(dim=(-2, -1), keepdim=True)  # common brightness/contrast level is arbitrary
        feats = torch.stack([(la - level) / 4.0, (lb - level) / 4.0, la - lb], dim=1)
        return torch.cat([feats, self.coords.expand(len(a), -1, -1, -1)], dim=1)


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
    )


class PairNet(nn.Module):
    """``forward(a, b, axis)``: two ``(B, crop, crop)`` float tensors in grey levels, and for ``axes=True`` the pair
    axis per sample (0 focus, 1 stigmator X, 2 stigmator Y). Returns ``(B, 3)``, one output per control axis."""

    def __init__(self, crop: int = 256, blk: int = 4, width: int = 32, axes: bool = False):
        super().__init__()
        self.crop, self.axes = crop, axes
        self.front = SpectralFrontEnd(crop, blk)
        w = width
        chans = [6 + (3 if axes else 0), w, 2 * w, 4 * w, 8 * w, 8 * w]
        self.stages = nn.ModuleList(_block(chans[i], chans[i + 1]) for i in range(5))
        side = crop // blk // 16
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(8 * w * side * side, 256), nn.GELU(), nn.Linear(256, 3))

    def forward(self, a: torch.Tensor, b: torch.Tensor, axis: torch.Tensor | None = None) -> torch.Tensor:
        x = self.front(a, b)
        if self.axes:
            if axis is None:
                axis = torch.zeros(len(a), dtype=torch.long, device=a.device)
            planes = F.one_hot(axis, 3).float()[:, :, None, None].expand(-1, -1, x.shape[-2], x.shape[-1])
            x = torch.cat([x, planes], dim=1)
        for i, stage in enumerate(self.stages):
            if i:
                x = F.avg_pool2d(x, 2)
            x = stage(x)
        return self.head(x)


def load_pairnet(path, device: str | None = None) -> PairNet:
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = PairNet(crop=a["crop"], width=a["width"], axes=bool(a.get("axes", False))).to(device).eval()
    model.load_state_dict(ck["state_dict"])
    return model
