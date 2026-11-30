"""Open-loop rollout errors per horizon, swapped vs native."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from pkw.types import TokenGrid


def _t(z) -> Tensor:
    return (z.tokens if isinstance(z, TokenGrid) else z).to(torch.float64)


@torch.no_grad()
def rollout_errors(pred: Sequence, target: Sequence) -> dict:
    """pred[k-1], target[k-1]: [B, H, W, D] (Tensor or TokenGrid) at horizon k.

    target is the native encoding of the true future frame. Per horizon: token cosine and MSE,
    each averaged over tokens then over the B samples. `*_per_sample` keeps the B values per
    horizon so S6 can bootstrap over episodes.
    """
    if len(pred) != len(target):
        raise ValueError(f"{len(pred)} predicted steps vs {len(target)} targets")
    cos_s, mse_s = [], []
    for p, t in zip(pred, target, strict=True):
        p, t = _t(p), _t(t)
        if p.shape != t.shape:
            raise ValueError(f"shape mismatch {tuple(p.shape)} vs {tuple(t.shape)}")
        B = p.shape[0]
        cos = torch.nn.functional.cosine_similarity(p, t, dim=-1).reshape(B, -1).mean(1)
        mse = ((p - t) ** 2).reshape(B, -1).mean(1)
        cos_s.append(cos.tolist())
        mse_s.append(mse.tolist())
    return {
        "horizon": list(range(1, len(pred) + 1)),
        "cos": [sum(c) / len(c) for c in cos_s],
        "mse": [sum(m) / len(m) for m in mse_s],
        "cos_per_sample": cos_s,
        "mse_per_sample": mse_s,
    }
