"""Small statistics helpers: rank correlations, bootstrap intervals, retention."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def rankdata(x: Tensor) -> Tensor:
    """Average ranks (1-based) along the last dim; ties share their mean rank. O(K^2).

    A row with any NaN gets NaN ranks (audit BUG-06: a NaN used to rank 0.5, ahead of the
    minimum), so ``spearman`` is NaN for it and ``nanmean`` skips it."""
    x = torch.as_tensor(x, dtype=torch.float64)
    less = (x[..., None, :] < x[..., :, None]).sum(-1)
    equal = (x[..., None, :] == x[..., :, None]).sum(-1)
    r = less + (equal + 1) / 2
    bad = torch.isnan(x).any(-1, keepdim=True)
    return torch.where(bad, torch.nan, r)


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
    v = torch.as_tensor(values, dtype=torch.float64).reshape(-1).cpu()
    v = v[torch.isfinite(v)]  # NaN and inf (e.g. a ratio over a zero error) are dropped
    n = v.numel()
    if n == 0:
        return {"mean": math.nan, "lo": math.nan, "hi": math.nan, "n": 0}
    g = torch.Generator().manual_seed(seed)
    means = v[torch.randint(n, (n_boot, n), generator=g)].mean(1)
    q = torch.tensor([(1 - ci) / 2, (1 + ci) / 2], dtype=torch.float64)
    lo, hi = torch.quantile(means, q).tolist()
    return {"mean": float(v.mean()), "lo": lo, "hi": hi, "n": n}


def ratio_of_means_ci(num, den, n_boot: int = 10_000, ci: float = 0.95, seed: int = 0) -> dict:
    """mean(num) / mean(den) over paired items, with a paired percentile bootstrap.

    The robust alternative to the mean of per-item ratios, which small denominators skew
    (audit RSN-04)."""
    a = torch.as_tensor(num, dtype=torch.float64).reshape(-1).cpu()
    b = torch.as_tensor(den, dtype=torch.float64).reshape(-1).cpu()
    if a.shape != b.shape:
        raise ValueError("num and den must be paired")
    ok = torch.isfinite(a) & torch.isfinite(b)
    a, b = a[ok], b[ok]
    n = a.numel()
    if n == 0 or float(b.mean()) == 0:
        return {"mean": math.nan, "lo": math.nan, "hi": math.nan, "n": n}
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(n, (n_boot, n), generator=g)
    r = a[idx].mean(1) / b[idx].mean(1)
    r = r[torch.isfinite(r)]
    q = torch.tensor([(1 - ci) / 2, (1 + ci) / 2], dtype=torch.float64)
    lo, hi = torch.quantile(r, q).tolist()
    return {"mean": float(a.mean() / b.mean()), "lo": lo, "hi": hi, "n": n}


def retention(swapped: float, native: float) -> float:
    """Swapped metric divided by native metric (glossary). NaN when native is 0."""
    return swapped / native if native != 0 else math.nan
