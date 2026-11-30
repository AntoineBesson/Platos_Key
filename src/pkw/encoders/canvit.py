"""CanViT-B donor (canvit-pytorch): one full-scene glimpse, canvas as output.

The canvas grid is set to the recipient grid, so no token resizing is needed. The frame is center
cropped to a square scene, ImageNet-normalized, and sampled at the full-scene viewpoint into a
``glimpse_px`` glimpse (128 px, as in pretraining). The canvas is read after that single glimpse.

``readout="canvas"`` returns raw canvas patches (canvas_dim, 1024 for CanViT-B; the handoff's
"canvas as output"). ``readout="teacher"`` applies the pretrained linear readout to DINOv3 ViT-B
space (768), still standardized: its destandardizer is tied to the 32x32 pretraining
grid, so it is not applied. Only layer -1 exists. CLS is the teacher-space CLS for
``readout="teacher"``, else None.

``step`` exposes the recurrent update so S4 can add glimpses to a kept state.

canvit-pytorch needs Python >= 3.12; it is imported lazily (see docs/STATUS.md, S1 block).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from pkw.encoders.base import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    GridMatcher,
    center_crop,
    check_frames,
    check_layers,
    make_grid,
    normalize,
    recipient_grid,
    resize,
    resolve_device,
)
from pkw.types import TokenGrid

DEFAULT_REPO = "canvit/canvitb16-add-vpe-pretrain-g128px-s512px-in21k-dv3b16-2026-02-02"


class CanViTEncoder:
    model_id = "canvit_vitb16"

    def __init__(
        self,
        model: nn.Module | None = None,
        repo: str = DEFAULT_REPO,
        grid: tuple[int, int] | None = None,
        glimpse_px: int = 128,
        scene_px: int | None = None,
        readout: str = "canvas",
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        if readout not in ("canvas", "teacher"):
            raise ValueError(f"readout must be 'canvas' or 'teacher', got {readout!r}")
        if model is None:
            from canvit_pytorch import CanViTForPretraining

            model = CanViTForPretraining.from_pretrained(repo)
        self.device = resolve_device(device)
        self.dtype = dtype
        self.model = model.eval().to(device=self.device, dtype=dtype)
        self.readout = readout
        self.glimpse_px = glimpse_px
        self.scene_px = scene_px
        self.grid = tuple(grid) if grid is not None else recipient_grid()
        if self.grid[0] != self.grid[1]:
            raise ValueError(f"CanViT canvases are square; recipient grid is {self.grid}")
        canvit = self.model.canvit
        self.dim = int(canvit.canvas_dim if readout == "canvas" else self.model.teacher_dim)
        self.matcher = GridMatcher(self.model_id, self.grid)

    # -- recurrent API (for S4) ---------------------------------------------------------------
    def preprocess(self, frames: Tensor) -> Tensor:
        """uint8 frames -> ImageNet-normalized square scene [B, 3, S, S]."""
        check_frames(frames)
        x = frames.float() / 255.0
        x = center_crop(x, min(x.shape[-2:]))
        if self.scene_px is not None:
            x = resize(x, (self.scene_px, self.scene_px))
        return normalize(x, IMAGENET_MEAN, IMAGENET_STD)

    def init_state(self, batch_size: int):
        return self.model.init_state(batch_size=batch_size, canvas_grid_size=self.grid[0])

    def step(self, scene: Tensor, state, viewpoint):
        """One glimpse of a preprocessed scene at ``viewpoint``; returns the canvit output."""
        from canvit_pytorch import sample_at_viewpoint

        glimpse = sample_at_viewpoint(
            spatial=scene, viewpoint=viewpoint, glimpse_size_px=self.glimpse_px
        )
        return self.model(glimpse=glimpse, state=state, viewpoint=viewpoint)

    def read_canvas(self, state, layer: int = -1) -> TokenGrid:
        canvas = state.canvas
        if self.readout == "canvas":
            patches = self.model.canvit.canvas_patches(canvas)
            cls = None
        else:
            patches = self.model.predict_teacher_patches(canvas)
            cls = self.model.predict_teacher_cls(state.recurrent_cls).reshape(canvas.shape[0], -1)
        return make_grid(patches, cls, self.grid, self.matcher, layer)

    # -- Encoder protocol ---------------------------------------------------------------------
    @torch.no_grad()
    def encode(self, frames: Tensor, layers: list[int]) -> dict[int, TokenGrid]:
        from canvit_pytorch import Viewpoint

        check_layers(layers, 0)
        scene = self.preprocess(frames).to(device=self.device, dtype=self.dtype)
        b = scene.shape[0]
        vp = Viewpoint.full_scene(batch_size=b, device=self.device)
        out = self.step(scene, self.init_state(b), vp)
        grid = self.read_canvas(out.state)
        return {-1: grid}
