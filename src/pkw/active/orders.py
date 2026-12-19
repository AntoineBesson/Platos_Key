"""Glimpse orders for E2: where CanViT looks next.

Three orders from the CanViT paper (Section 6, Appendix D.1), rebuilt here so that every random
draw comes from a seeded ``torch.Generator`` (canvit-pytorch's own policies use the global RNG) and
so that they keep going across MPC steps:

- ``c2f``: a quadtree from coarse to fine. Level l tiles the scene with 2^l x 2^l crops of scale
  2^-l; levels are visited in order (full scene, 4 quadrants, 16 sixteenths, ...), each level's
  tiles in an independent random order per scene. Tiles are enumerated in canvit-pytorch's Z-order.
- ``eg_c2f``: C2F's levels; within a level, the unvisited tile whose canvas cells have the highest
  mean predictive entropy under a segmentation probe decoded from the current canvas.
  Deterministic. canvit-pytorch only supports power-of-two canvas grids for it, because tile
  edges then fall on cell edges; here each cell is weighted by the fraction of its area inside the
  tile, so the 14 x 14 recipient grid works.
- ``random``: CanViT's pretraining distribution (R-IID): scale s with density proportional to
  1 - s on [0.05, 1], center uniform among crops that fit in the scene.
- ``full_then_random`` (F-IID, extra): the full scene, then ``random``.

Per-sample viewpoints (audit BUG-02, 17 Dec 2026): pass ``sample_seeds`` (one int per scene) and
each scene draws its C2F tile order and random viewpoints from its own generator, so a scene's
glimpses do not depend on the batch it is encoded in or on its slot. ``GlimpseCanvas`` derives the
seeds from the frame pixels and the glimpse seed (``frame_seeds``). Without ``sample_seeds`` one
generator serves the whole batch (the S5 behaviour, kept for old caches).

When a quadtree order runs past its last level (``max_level``), it starts again at level 0, so a
closed-loop canvas keeps receiving glimpses of new frames.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import torch
from torch import Tensor

ORDERS = ("c2f", "eg_c2f", "random", "full_then_random")
MIN_SCALE = 0.05

# Canvas patch grid [B, G, G, D] -> segmentation logits [B, C, G, G].
CanvasLogits = Callable[[Tensor], Tensor]


class Viewpoints(Protocol):
    centers: Tensor  # [B, 2] (row, col) in [-1, 1]
    scales: Tensor  # [B]


def quadtree_level(level: int) -> Tensor:
    """[4^level, 3] tiles (row, col, scale), row-major."""
    n = 2**level
    s = 1.0 / n
    return torch.tensor(
        [[(2 * r + 1) * s - 1.0, (2 * c + 1) * s - 1.0, s] for r in range(n) for c in range(n)],
        dtype=torch.float32,
    )


def quadtree_level_z_order(level: int) -> Tensor:
    """The level's tiles in Z-order (canvit-pytorch's enumeration for C2F)."""
    n = 2**level

    def z_index(i: int) -> int:
        r, c = divmod(i, n)
        bits = range(level)
        return sum((((r >> b) & 1) << (2 * b + 1)) | (((c >> b) & 1) << (2 * b)) for b in bits)

    order = sorted(range(n * n), key=z_index)
    return quadtree_level(level)[order]


def tile_cell_weights(tiles: Tensor, grid: int) -> Tensor:
    """[n_tiles, G, G]: fraction of each canvas cell's area inside each tile (scene [-1, 1]^2)."""
    edges = torch.linspace(-1.0, 1.0, grid + 1)
    lo, hi = edges[:-1], edges[1:]  # [G]
    t_lo = (tiles[:, :2] - tiles[:, 2:3]).unsqueeze(-1)  # [n, 2, 1]
    t_hi = (tiles[:, :2] + tiles[:, 2:3]).unsqueeze(-1)
    overlap = (torch.minimum(hi, t_hi) - torch.maximum(lo, t_lo)).clamp(min=0) / (
        hi - lo
    )  # [n, 2, G]
    return overlap[:, 0, :, None] * overlap[:, 1, None, :]


def predictive_entropy(logits: Tensor) -> Tensor:
    """[B, C, G, G] logits -> [B, G, G] entropy of each cell's class distribution, in nats."""
    logp = torch.log_softmax(logits.float(), dim=1)
    return -(logp.exp() * logp).sum(dim=1)


def random_viewpoints(
    batch: int, gen: torch.Generator | list[torch.Generator], min_scale: float = MIN_SCALE
):
    """CanViT's pretraining viewpoint distribution, drawn from ``gen``: (centers, scales).

    ``gen`` may be a list of one generator per scene (batch-independent draws)."""
    if isinstance(gen, list):
        parts = [random_viewpoints(1, g, min_scale) for g in gen]
        return torch.cat([c for c, _ in parts]), torch.cat([s for _, s in parts])
    half = torch.sqrt(torch.rand(batch, generator=gen) * (1 - min_scale) ** 2)
    centers = (torch.rand(batch, 2, generator=gen) * 2 - 1) * half.unsqueeze(1)
    return centers, 1 - half


class GlimpseOrder:
    """Stateful viewpoint schedule for a batch of scenes.

    ``next(canvas_grid)`` returns (centers [B, 2], scales [B]) on CPU, float32, for the next
    glimpse. ``canvas_grid`` is the current canvas patch grid [B, G, G, D]; only ``eg_c2f``
    reads it.
    """

    def __init__(
        self,
        name: str,
        batch: int,
        seed: int = 0,
        max_level: int = 2,
        canvas_logits: CanvasLogits | None = None,
        grid: int | None = None,
        sample_seeds: list[int] | None = None,
    ):
        if name not in ORDERS:
            raise ValueError(f"unknown glimpse order {name!r}; choose from {ORDERS}")
        if name == "eg_c2f" and (canvas_logits is None or grid is None):
            raise ValueError("eg_c2f decodes the canvas: pass canvas_logits and grid")
        self.name = name
        self.batch = batch
        self.seed = seed
        self.max_level = max_level
        self.canvas_logits = canvas_logits
        self.grid = grid
        self.gen = torch.Generator().manual_seed(seed)
        if sample_seeds is not None and len(sample_seeds) != batch:
            raise ValueError(f"sample_seeds has {len(sample_seeds)} seeds for batch {batch}")
        self.sample_gens = (
            None
            if sample_seeds is None
            else [torch.Generator().manual_seed(int(s)) for s in sample_seeds]
        )
        self.t = 0
        self._level = -1
        self._pos = 0
        self._tiles: Tensor | None = None
        self._perm: Tensor | None = None  # [B, n_tiles] (c2f)
        self._visited: Tensor | None = None  # [B, n_tiles] (eg_c2f)
        self._weights: Tensor | None = None  # [n_tiles, G, G] (eg_c2f)

    @property
    def deterministic(self) -> bool:
        return self.name == "eg_c2f"

    def _enter_level(self, level: int) -> None:
        self._level, self._pos = level, 0
        if self.name == "c2f":
            self._tiles = quadtree_level_z_order(level)
            n = len(self._tiles)
            self._perm = (
                torch.zeros(self.batch, 1, dtype=torch.long)
                if n == 1
                else torch.stack(
                    [
                        torch.randperm(n, generator=g)
                        for g in (self.sample_gens or [self.gen] * self.batch)
                    ]
                )
            )
        else:
            self._tiles = quadtree_level(level)
            self._visited = torch.zeros(self.batch, len(self._tiles), dtype=torch.bool)
            self._weights = tile_cell_weights(self._tiles, self.grid)

    def _quadtree_next(self, canvas_grid: Tensor | None) -> tuple[Tensor, Tensor]:
        if self._tiles is None or self._pos >= len(self._tiles):
            nxt = self._level + 1
            self._enter_level(0 if nxt > self.max_level else nxt)
        assert self._tiles is not None
        if self.name == "c2f":
            chosen = self._tiles[self._perm[:, self._pos]]
        elif len(self._tiles) == 1:
            chosen = self._tiles.expand(self.batch, -1)
        else:
            if canvas_grid is None:
                raise ValueError("eg_c2f needs the current canvas grid")
            with torch.no_grad():
                ent = predictive_entropy(self.canvas_logits(canvas_grid)).cpu()  # [B, G, G]
            w = self._weights
            score = (ent.unsqueeze(1) * w.unsqueeze(0)).sum(dim=(2, 3)) / w.sum(dim=(1, 2))
            idx = score.masked_fill(self._visited, float("-inf")).argmax(dim=1)
            self._visited[torch.arange(self.batch), idx] = True
            chosen = self._tiles[idx]
        self._pos += 1
        return chosen[:, :2].contiguous(), chosen[:, 2].contiguous()

    def next(self, canvas_grid: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if self.name in ("c2f", "eg_c2f"):
            out = self._quadtree_next(canvas_grid)
        elif self.name == "full_then_random" and self.t == 0:
            out = torch.zeros(self.batch, 2), torch.ones(self.batch)
        else:
            out = random_viewpoints(self.batch, self.sample_gens or self.gen)
        self.t += 1
        return out
