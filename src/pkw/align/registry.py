"""Rebuild a map from its state_dict (checkpoints in results/maps/)."""

from __future__ import annotations

from pkw.align.controls import RandomOrthogonal, ShuffledProcrustes
from pkw.align.learned import MLP, LearnedLinear
from pkw.align.procrustes import PCAProcrustes, ProcrustesScale
from pkw.align.ridge import Ridge

MAPS = {
    c.name: c
    for c in (
        ProcrustesScale,
        PCAProcrustes,
        Ridge,
        LearnedLinear,
        MLP,
        RandomOrthogonal,
        ShuffledProcrustes,
    )
}


def build_map(name: str, **config):
    """MAPS[name](**config), e.g. build_map("pca_procrustes", k=128)."""
    return MAPS[name](**config)


def load_map(state: dict):
    return build_map(state["name"], **state["config"]).load_state_dict(state)
