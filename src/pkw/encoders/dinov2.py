"""DINOv2 recipient encoder, loaded exactly as DINO-WM loads it (torch.hub facebookresearch/dinov2).

DINO-WM's encoding path (models/dino.py, models/visual_world_model.py, datasets/img_transforms.py):

1. frames / 255, then ``Resize(224)``, ``CenterCrop(224)``, ``Normalize(0.5, 0.5)``
2. ``Resize(num_side_patches * patch_size)`` with ``num_side_patches = 224 // 16 = 14``, so 196 px
3. ``forward_features(x)["x_norm_patchtokens"]``: 14 x 14 = 196 tokens of 384 dims (ViT-S/14)

Layer ``-1`` reproduces step 3. Layers ``0..depth-1`` are raw block outputs, captured with forward
hooks in the same pass. CLS is returned in ``cls`` (``x_norm_clstoken`` for -1); registers, if the
variant has any, are dropped.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from pkw.encoders.base import (
    HALF_MEAN,
    HALF_STD,
    GridMatcher,
    center_crop,
    check_frames,
    check_layers,
    make_grid,
    normalize,
    recipient_grid,
    resize_short_side,
    resolve_device,
)
from pkw.types import TokenGrid

DINO_WM_IMG_SIZE = 224
DINO_WM_DECODER_SCALE = 16


def load_hub_dinov2(name: str) -> nn.Module:
    torch.hub._validate_not_a_forked_repo = lambda a, b, c: True  # same workaround as DINO-WM
    return torch.hub.load("facebookresearch/dinov2", name)


class DINOv2Encoder:
    """Recipient encoder. ``model`` may be injected (tests); otherwise loaded from torch.hub."""

    def __init__(
        self,
        name: str = "dinov2_vits14",
        model: nn.Module | None = None,
        grid: tuple[int, int] | None = None,
        img_size: int = DINO_WM_IMG_SIZE,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.model_id = name
        self.device = resolve_device(device)
        self.dtype = dtype
        self.model = (model if model is not None else load_hub_dinov2(name)).eval()
        self.model.to(device=self.device, dtype=dtype)
        self.dim = int(self.model.num_features)
        self.patch_size = int(self.model.patch_size)
        self.depth = len(self.model.blocks)
        self.n_prefix = 1 + int(getattr(self.model, "num_register_tokens", 0))
        self.img_size = img_size
        side = img_size // DINO_WM_DECODER_SCALE
        self.encoder_size = side * self.patch_size
        self.native_grid = (side, side)
        self.grid = tuple(grid) if grid is not None else recipient_grid()
        self.matcher = GridMatcher(self.model_id, self.grid)

    def preprocess(self, frames: Tensor) -> Tensor:
        """DINO-WM's dataset transform followed by its encoder transform."""
        check_frames(frames)
        x = frames.float() / 255.0
        x = resize_short_side(x, self.img_size)
        x = center_crop(x, self.img_size)
        x = normalize(x, HALF_MEAN, HALF_STD)
        return resize_short_side(x, self.encoder_size)

    @torch.no_grad()
    def encode(self, frames: Tensor, layers: list[int]) -> dict[int, TokenGrid]:
        check_layers(layers, self.depth)
        x = self.preprocess(frames).to(device=self.device, dtype=self.dtype)
        wanted = sorted({L for L in layers if L != -1})
        captured: dict[int, Tensor] = {}
        handles = [
            self.model.blocks[i].register_forward_hook(
                lambda _m, _i, out, i=i: captured.__setitem__(i, out)
            )
            for i in wanted
        ]
        try:
            feats = self.model.forward_features(x)
        finally:
            for h in handles:
                h.remove()
        out: dict[int, TokenGrid] = {}
        for L in layers:
            if L == -1:
                patches, cls = feats["x_norm_patchtokens"], feats["x_norm_clstoken"]
            else:
                h = captured[L]
                patches, cls = h[:, self.n_prefix :], h[:, 0]
            out[L] = make_grid(patches, cls, self.native_grid, self.matcher, L)
        return out
