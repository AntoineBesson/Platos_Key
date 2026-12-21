"""Geometry metrics: retrieval top-1, mutual kNN, linear CKA, relative residual.

Inputs are [N, d] with one row per item. Pooling (token vs frame-mean) is the caller's choice
and must be reported with the number.
"""

from __future__ import annotations

import torch
from torch import Tensor

from pkw.align.stats import DEFAULT_CHUNK, CrossStats


def _unit(x: Tensor) -> Tensor:
    x = x.to(torch.float64) if x.dtype == torch.float64 else x.float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def retrieval_top1(query: Tensor, gallery: Tensor, chunk: int = 4096) -> dict:
    """Fraction of queries whose most cosine-similar gallery row is their own pair (row i).

    Returns {"top1", "gallery", "chance"}; always report the gallery size with the number.
    """
    if query.shape[0] != gallery.shape[0]:
        raise ValueError("query and gallery must be paired row by row")
    dt = torch.promote_types(query.dtype, gallery.dtype)
    q, g = _unit(query.to(dt)), _unit(gallery.to(dt))
    n = q.shape[0]
    hits = 0
    for i in range(0, n, chunk):
        sim = q[i : i + chunk] @ g.T
        hits += int((sim.argmax(1) == torch.arange(i, i + sim.shape[0], device=sim.device)).sum())
    return {"top1": hits / n, "gallery": n, "chance": 1 / n}


@torch.no_grad()
def _knn(x: Tensor, k: int, chunk: int) -> Tensor:
    u = _unit(x)
    n = u.shape[0]
    out = []
    for i in range(0, n, chunk):
        sim = u[i : i + chunk] @ u.T
        rows = torch.arange(i, i + sim.shape[0], device=sim.device)
        sim[torch.arange(sim.shape[0], device=sim.device), rows] = -torch.inf  # exclude self
        out.append(sim.topk(k, dim=1).indices)
    return torch.cat(out)


@torch.no_grad()
def mknn(A: Tensor, B: Tensor, k: int = 10, chunk: int = 4096) -> float:
    """Mutual k-nearest-neighbour alignment (Huh et al. 2024): mean over items of
    |kNN_A(i) intersect kNN_B(i)| / k, cosine neighbours, self excluded.
    Chance is about k / (N - 1)."""
    if A.shape[0] != B.shape[0]:
        raise ValueError("A and B must be paired row by row")
    na, nb = _knn(A, k, chunk).cpu(), _knn(B, k, chunk).cpu()
    n = A.shape[0]
    ma = torch.zeros(n, n, dtype=torch.bool) if n <= 4_096 else None  # <= 16 MB
    if ma is not None:
        ma[torch.arange(n)[:, None], na.cpu()] = True
        overlap = ma[torch.arange(n)[:, None], nb.cpu()].sum(1)
    else:  # memory-light path
        overlap = (na[:, :, None] == nb[:, None, :]).any(-1).sum(1)
    return float(overlap.double().mean() / k)


@torch.no_grad()
def linear_cka(X: Tensor, Y: Tensor, chunk: int = DEFAULT_CHUNK) -> float:
    """Linear CKA = ||X~^T Y~||_F^2 / (||X~^T X~||_F ||Y~^T Y~||_F), streamed in feature space,
    so N can be millions of tokens. Invariant to rotation and isotropic scale of either side."""
    st = CrossStats.from_tensors(X, Y, chunk=chunk)
    hsic = (st.cross() ** 2).sum()
    return float(hsic / (st.gram_x().norm() * st.gram_y().norm()))


@torch.no_grad()
def relative_residual(pred: Tensor, target: Tensor) -> float:
    """||pred - target||_F / ||target - mean(target)||_F.

    0 is perfect; 1 is what predicting the target mean scores. Means are over rows ([N, d]
    or any [..., d], flattened)."""
    if pred.shape != target.shape:
        raise ValueError(f"pred {tuple(pred.shape)} and target {tuple(target.shape)} differ")
    d = target.shape[-1]
    p = pred.reshape(-1, d).to(torch.float64)
    t = target.reshape(-1, d).to(torch.float64)
    return float((p - t).norm() / (t - t.mean(0)).norm())
