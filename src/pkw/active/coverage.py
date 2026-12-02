"""How much of a frame the glimpses have seen.

Two numbers per scene, both in the frame's own pixels (the square center crop the encoder sees,
before any upsampling to ``scene_px``):

- ``coverage``: fraction of pixels inside at least one glimpse box. The first C2F glimpse is the
  full scene, so this is 1.0 from t = 1 for C2F and EG-C2F.
- ``pixels_seen``: resolution-weighted coverage. A glimpse of ``g`` px over a crop of ``c`` frame
  pixels samples each pixel with density ``min(1, (g / c)^2)``; each pixel keeps the best density
  any glimpse gave it, and the frame mean is reported. It reaches 1.0 only once every pixel was
  inside a glimpse at native resolution or finer. This is the number H4 ("under 50% of the
  pixels") is checked against.

Both are non-decreasing while glimpses of the same frame are added.
"""

from __future__ import annotations

import torch
from torch import Tensor


def boxes_px(centers: Tensor, scales: Tensor, side: int) -> Tensor:
    """[B, 4] (top, left, bottom, right) in pixels of a ``side`` x ``side`` frame."""
    lo = (centers - scales.unsqueeze(1) + 1) * (side / 2)
    hi = (centers + scales.unsqueeze(1) + 1) * (side / 2)
    return torch.cat([lo, hi], dim=1)


class Coverage:
    """Per-scene best sampling density for every frame pixel, updated glimpse by glimpse."""

    def __init__(self, batch: int, side: int, glimpse_px: int):
        self.side = side
        self.glimpse_px = glimpse_px
        self.density = torch.zeros(batch, side, side)
        self._px = torch.arange(side, dtype=torch.float32) + 0.5  # pixel centers

    def reset(self) -> None:
        self.density.zero_()

    def add(self, centers: Tensor, scales: Tensor) -> None:
        box = boxes_px(centers.float().cpu(), scales.float().cpu(), self.side)
        inside_r = (self._px >= box[:, 0:1]) & (self._px < box[:, 2:3])  # [B, side]
        inside_c = (self._px >= box[:, 1:2]) & (self._px < box[:, 3:4])
        inside = inside_r.unsqueeze(2) & inside_c.unsqueeze(1)
        crop_px = (scales.float().cpu() * self.side).clamp(min=1e-6)
        dens = (self.glimpse_px / crop_px).pow(2).clamp(max=1.0)  # [B]
        self.density = torch.maximum(self.density, inside.float() * dens.view(-1, 1, 1))

    def coverage(self) -> Tensor:
        """[B] fraction of pixels inside any glimpse."""
        return (self.density > 0).float().mean(dim=(1, 2))

    def pixels_seen(self) -> Tensor:
        """[B] resolution-weighted fraction of pixels seen."""
        return self.density.mean(dim=(1, 2))
