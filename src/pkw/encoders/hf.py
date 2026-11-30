"""Base wrapper for Hugging Face transformers ViTs that expose ``output_hidden_states``.

``hidden_states[0]`` is the embedding output and ``hidden_states[i + 1]`` is the output of block
``i``; ``last_hidden_state`` is the final output after the model's final norm (layer ``-1``).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from pkw.encoders.base import (
    GridMatcher,
    check_layers,
    make_grid,
    recipient_grid,
    resolve_device,
    standard_preprocess,
)
from pkw.types import TokenGrid


class HFViTEncoder:
    """Subclasses set model_id, default_repo, mean, std and implement _load, _forward."""

    model_id: str
    default_repo: str
    mean: tuple[float, ...]
    std: tuple[float, ...]

    def __init__(
        self,
        model: nn.Module | None = None,
        repo: str | None = None,
        grid: tuple[int, int] | None = None,
        input_size: int | tuple[int, int] | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.repo = repo or self.default_repo
        self.device = resolve_device(device)
        self.dtype = dtype
        self.model = (model if model is not None else self._load(self.repo)).eval()
        self.model.to(device=self.device, dtype=dtype)
        cfg = self._vision_config()
        self.dim = int(cfg.hidden_size)
        self.depth = int(cfg.num_hidden_layers)
        self.patch_size = int(cfg.patch_size)
        self.grid = tuple(grid) if grid is not None else recipient_grid()
        if input_size is None:
            self.input_size = (self.grid[0] * self.patch_size, self.grid[1] * self.patch_size)
        elif isinstance(input_size, int):
            self.input_size = (input_size, input_size)
        else:
            self.input_size = tuple(input_size)
        self.native_grid = (
            self.input_size[0] // self.patch_size,
            self.input_size[1] // self.patch_size,
        )
        self.matcher = GridMatcher(self.model_id, self.grid)

    # -- subclass hooks -------------------------------------------------------------------------
    def _load(self, repo: str) -> nn.Module:
        raise NotImplementedError

    def _vision_config(self):
        return self.model.config

    def _forward(self, x: Tensor):
        """Return (last_hidden_state, hidden_states) for preprocessed images x [B,3,H,W]."""
        raise NotImplementedError

    def _split(self, h: Tensor) -> tuple[Tensor | None, Tensor]:
        """Split [B, N, D] into (cls or None, patch tokens). Default: no prefix tokens."""
        return None, h

    # -- Encoder protocol -----------------------------------------------------------------------
    def preprocess(self, frames: Tensor) -> Tensor:
        return standard_preprocess(frames, self.input_size, self.mean, self.std)

    @torch.no_grad()
    def encode(self, frames: Tensor, layers: list[int]) -> dict[int, TokenGrid]:
        check_layers(layers, self.depth)
        x = self.preprocess(frames).to(device=self.device, dtype=self.dtype)
        last, hidden = self._forward(x)
        out: dict[int, TokenGrid] = {}
        for L in layers:
            h = last if L == -1 else hidden[L + 1]
            cls, patches = self._split(h)
            out[L] = make_grid(patches, cls, self.native_grid, self.matcher, L)
        return out
