"""Small statistics helpers: rank correlations, bootstrap intervals, retention."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def rankdata(x: Tensor) -> Tensor:
    """Average ranks (1-based) along the last dim; ties share their mean rank. O(K^2)."""
    x = torch.as_tensor(x, dtype=torch.float64)
    less = (x[..., None, :] < x[..., :, None]).sum(-1)
    equal = (x[..., None, :] == x[..., :, None]).sum(-1)
    return less + (equal + 1) / 2


def _pearson_last(a: Tensor, b: Tensor) -> Tensor:
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    den = a.norm(dim=-1) * b.norm(dim=-1)
    return torch.where(den > 0, (a * b).sum(-1) / den.clamp_min(1e-300), torch.nan)


def spearman(a: Tensor, b: Tensor) -> float | Tensor:
    """Spearman rho along the last dim (NaN if one side is constant). Scalar for 1-D input."""
    r = _pearson_last(rankdata(a), rankdata(b))
    return float(r) if r.dim() == 0 else r


def kendall_tau(a: Tensor, b: Tensor) -> float | Tensor:
    """Kendall tau-b along the last dim. O(K^2) per row, fine for K up to a few hundred."""
    a = torch.as_tensor(a, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64)
    da = torch.sign(a[..., :, None] - a[..., None, :])
    db = torch.sign(b[..., :, None] - b[..., None, :])
    num = (da * db).sum((-1, -2))
    den = ((da != 0).sum((-1, -2)) * (db != 0).sum((-1, -2))).double().sqrt()
    t = torch.where(den > 0, num / den.clamp_min(1e-300), torch.nan)
    return float(t) if t.dim() == 0 else t


def bootstrap_ci(values, n_boot: int = 10_000, ci: float = 0.95, seed: int = 0) -> dict:
    """Percentile bootstrap of the mean over items (episodes). Returns mean, lo, hi, n."""
    v = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    v = v[~torch.isnan(v)]
    n = v.numel()
    if n == 0:
        return {"mean": math.nan, "lo": math.nan, "hi": math.nan, "n": 0}
    g = torch.Generator().manual_seed(seed)
    means = v[torch.randint(n, (n_boot, n), generator=g)].mean(1)
    q = torch.tensor([(1 - ci) / 2, (1 + ci) / 2], dtype=torch.float64)
    lo, hi = torch.quantile(means, q).tolist()
    return {"mean": float(v.mean()), "lo": lo, "hi": hi, "n": n}


def retention(swapped: float, native: float) -> float:
    """Swapped metric divided by native metric (glossary). NaN when native is 0."""
    return swapped / native if native != 0 else math.nan
