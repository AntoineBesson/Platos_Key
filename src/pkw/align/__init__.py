"""align (S2): latent maps from a donor encoder's token space into the recipient's.

Every map follows pkw.types.LatentMap: fit(X [n, d_s], Y [n, d_t]), __call__([..., d_s]),
state_dict(). Closed-form maps fit from streamed float64 statistics, so n can exceed 1M tokens.
"""

from pkw.align.base import AffineMap
from pkw.align.controls import (
    RandomOrthogonal,
    ShuffledProcrustes,
    random_semi_orthogonal,
    shuffle_index,
)
from pkw.align.learned import MLP, LearnedLinear
from pkw.align.pairs import apply_to_grid, grid_to_pairs
from pkw.align.procrustes import PCAProcrustes, ProcrustesScale
from pkw.align.registry import MAPS, build_map, load_map
from pkw.align.ridge import Ridge, select_ridge_alpha
from pkw.align.stats import CrossStats

__all__ = [
    "AffineMap",
    "CrossStats",
    "LearnedLinear",
    "MAPS",
    "MLP",
    "PCAProcrustes",
    "ProcrustesScale",
    "RandomOrthogonal",
    "Ridge",
    "ShuffledProcrustes",
    "apply_to_grid",
    "build_map",
    "grid_to_pairs",
    "load_map",
    "random_semi_orthogonal",
    "select_ridge_alpha",
    "shuffle_index",
]
