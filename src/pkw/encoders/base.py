"""Shared pieces for encoder wrappers: preprocessing, layer selection, grid matching.

Layer convention (all wrappers):
- ``-1`` is the model's standard final output, after its final norm. For the recipient this is
  exactly the tensor DINO-WM consumes (``x_norm_patchtokens``).
- ``0 .. depth-1`` is the raw residual stream after transformer block ``i`` (0-indexed), with no
  final norm applied.
Any other value raises ``ValueError``.

Grid convention: every wrapper returns tokens on the recipient patch grid ``[B, H, W, D]``. The
input resolution is chosen as ``grid * patch_size`` so the native grid matches; if the native grid
still differs (an explicit ``input_size`` override, or a model with a fixed grid), the token map is
bilinearly resized to the recipient grid and a warning is logged once per encoder.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import Tensor

from pkw.types import TokenGrid

log = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HALF_MEAN = (0.5, 0.5, 0.5)
HALF_STD = (0.5, 0.5, 0.5)

# S1's reading of DINO-WM (see docs/STATUS.md, S1 block). Used only while configs/recipient.yaml
# still has TODO fields; S3 replaces those from the checkpoint config in E0.
DINO_WM_READING = {
    "model_id": "dinov2_vits14",
    "feature_dim": 384,
    "input_resolution": 196,
    "patch_size": 14,
    "patch_grid": [14, 14],
}

_REPO_ROOT = Path(__file__).resolve().parents[3]


def recipient_grid(path: str | Path | None = None) -> tuple[int, int]:
    """Recipient grid (H, W) from configs/recipient.yaml, or S1's reading if not frozen."""
    path = Path(path) if path is not None else _REPO_ROOT / "configs" / "recipient.yaml"
    grid = None
    if path.exists():
        spec = yaml.safe_load(path.read_text()) or {}
        grid = spec.get("patch_grid")
    if isinstance(grid, list | tuple) and len(grid) == 2 and all(isinstance(g, int) for g in grid):
        return int(grid[0]), int(grid[1])
    log.warning(
        "configs/recipient.yaml has no frozen patch_grid; using S1's reading of DINO-WM %s",
        DINO_WM_READING["patch_grid"],
    )
    gh, gw = DINO_WM_READING["patch_grid"]
    return gh, gw


def check_frames(frames: Tensor) -> None:
    if frames.dtype != torch.uint8:
        raise TypeError(f"frames must be uint8 RGB, got {frames.dtype}")
    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError(f"frames must be [B, 3, H, W], got {tuple(frames.shape)}")


def resize(x: Tensor, size: tuple[int, int]) -> Tensor:
    """Bilinear, antialiased resize of [B, C, H, W]; matches torchvision's tensor Resize."""
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)


def resize_short_side(x: Tensor, size: int) -> Tensor:
    """torchvision ``Resize(size)`` on a tensor: short side to ``size``, aspect kept."""
    h, w = x.shape[-2:]
    if min(h, w) == size:
        return x
    if h <= w:
        new = (size, int(size * w / h))
    else:
        new = (int(size * h / w), size)
    return resize(x, new)


def center_crop(x: Tensor, size: int) -> Tensor:
    """torchvision ``CenterCrop(size)`` for inputs at least ``size`` on both sides."""
    h, w = x.shape[-2:]
    top = int(round((h - size) / 2.0))
    left = int(round((w - size) / 2.0))
    return x[..., top : top + size, left : left + size]


def normalize(x: Tensor, mean: tuple[float, ...], std: tuple[float, ...]) -> Tensor:
    m = x.new_tensor(mean).view(1, -1, 1, 1)
    s = x.new_tensor(std).view(1, -1, 1, 1)
    return (x - m) / s


def standard_preprocess(
    frames: Tensor,
    size: tuple[int, int],
    mean: tuple[float, ...],
    std: tuple[float, ...],
) -> Tensor:
    """uint8 [B,3,H,W] -> float: to [0,1], square center crop, resize to ``size``, normalize."""
    check_frames(frames)
    x = frames.float() / 255.0
    side = min(x.shape[-2:])
    x = center_crop(x, side)
    x = resize(x, size)
    return normalize(x, mean, std)


def check_layers(layers: list[int], depth: int) -> None:
    if not layers:
        raise ValueError("layers must be non-empty")
    for L in layers:
        if L != -1 and not 0 <= L < depth:
            raise ValueError(f"layer {L} out of range: use -1 or 0..{depth - 1}")


class GridMatcher:
    """Reshapes flat patch tokens to [B, h, w, D] and resizes to the target grid if needed."""

    def __init__(self, model_id: str, target: tuple[int, int]):
        self.model_id = model_id
        self.target = (int(target[0]), int(target[1]))
        self.resized = False
        self._warned = False

    def __call__(self, tokens: Tensor, native: tuple[int, int]) -> Tensor:
        b, n, d = tokens.shape
        h, w = native
        if n != h * w:
            raise ValueError(f"{self.model_id}: {n} patch tokens do not form a {h}x{w} grid")
        grid = tokens.reshape(b, h, w, d)
        if (h, w) == self.target:
            return grid
        self.resized = True
        if not self._warned:
            log.warning(
                "%s: native grid %dx%d differs from recipient grid %dx%d; "
                "bilinearly resizing tokens",
                self.model_id,
                h,
                w,
                *self.target,
            )
            self._warned = True
        g = grid.permute(0, 3, 1, 2)
        g = F.interpolate(g, size=self.target, mode="bilinear", align_corners=False)
        return g.permute(0, 2, 3, 1).contiguous()


def make_grid(
    tokens: Tensor, cls: Tensor | None, native: tuple[int, int], matcher: GridMatcher, layer: int
) -> TokenGrid:
    grid = matcher(tokens.float(), native)
    return TokenGrid(
        tokens=grid,
        cls=None if cls is None else cls.float(),
        model_id=matcher.model_id,
        layer=layer,
    )


def resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)
