"""TokenGrid <-> paired token matrices."""

from __future__ import annotations

from torch import Tensor

from pkw.types import LatentMap, TokenGrid


def grid_to_pairs(donor: TokenGrid, recipient: TokenGrid) -> tuple[Tensor, Tensor]:
    """Flatten two grids of the same frames into X [B*H*W, d_s], Y [B*H*W, d_t].

    Rows pair the same frame and the same patch position. CLS tokens are dropped: the
    recipient's predictor consumes patch tokens only (HANDOFF, Alignment map).
    """
    if donor.tokens.shape[:3] != recipient.tokens.shape[:3]:
        raise ValueError(
            f"grids differ: donor {tuple(donor.tokens.shape[:3])} vs "
            f"recipient {tuple(recipient.tokens.shape[:3])} (B, H, W). Resize the donor grid first."
        )
    return (
        donor.tokens.reshape(-1, donor.tokens.shape[-1]),
        recipient.tokens.reshape(-1, recipient.tokens.shape[-1]),
    )


def apply_to_grid(m: LatentMap, grid: TokenGrid) -> TokenGrid:
    """Map every patch token; the result lives in recipient space, CLS dropped."""
    return TokenGrid(
        tokens=m(grid.tokens), cls=None, model_id=f"{grid.model_id}->{m.name}", layer=grid.layer
    )
