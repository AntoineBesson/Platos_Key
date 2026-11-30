"""Interface contract between sessions. Frozen after S0: change only through an approved PR.

See docs/HANDOFF.md, "Repo structure and interface contracts".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from torch import Tensor


@dataclass
class TokenGrid:
    tokens: Tensor  # [B, H, W, D], float32 in memory, fp16 in cache
    cls: Tensor | None  # [B, D] or None
    model_id: str  # e.g. "dinov3_vitb16"
    layer: int  # -1 = final layer


@runtime_checkable
class Encoder(Protocol):
    model_id: str
    dim: int

    def encode(self, frames: Tensor, layers: list[int]) -> dict[int, TokenGrid]: ...

    # frames: [B, 3, H, W] uint8 RGB; the encoder does its own preprocessing


@runtime_checkable
class LatentMap(Protocol):
    name: str

    def fit(self, X: Tensor, Y: Tensor) -> LatentMap: ...  # X [n, d_s], Y [n, d_t]

    def __call__(self, X: Tensor) -> Tensor: ...  # [..., d_s] -> [..., d_t]

    def state_dict(self) -> dict: ...


@runtime_checkable
class WorldModel(Protocol):
    def encode_native(self, frames: Tensor) -> TokenGrid: ...

    def rollout(self, z0: TokenGrid, actions: Tensor) -> list[TokenGrid]: ...

    def plan(self, z0: TokenGrid, z_goal: TokenGrid, cfg: dict) -> dict: ...
