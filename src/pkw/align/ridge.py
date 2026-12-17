"""Affine ridge regression in closed form, with alpha chosen on val."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from pkw.align.base import AffineMap
from pkw.align.stats import DEFAULT_CHUNK, CrossStats


class Ridge(AffineMap):
    """W = (X~^T X~ + alpha * n * I)^-1 X~^T Y~, intercept through the means.

    alpha is per sample (scaled by n), so one grid works for any fit size. The intercept is not
    penalised.
    """

    name = "ridge"

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def config(self):
        return {"alpha": self.alpha}

    def fit_stats(self, st: CrossStats) -> Ridge:
        G = st.gram_x()
        A = G + self.alpha * st.n * torch.eye(st.d_s, dtype=G.dtype, device=G.device)
        if self.alpha > 0:
            W = torch.linalg.solve(A, st.cross())
        else:  # minimum-norm least squares; safe on a rank-deficient Gram
            W = torch.linalg.lstsq(A, st.cross(), driver="gelsd").solution
        self.diag["alpha"] = self.alpha
        self._set(W, st)
        return self


def select_ridge_alpha(
    X: Tensor,
    Y: Tensor,
    X_val: Tensor,
    Y_val: Tensor,
    alphas: Sequence[float],
    chunk: int = DEFAULT_CHUNK,
) -> tuple[Ridge, dict[float, float]]:
    """Fit on (X, Y), pick the alpha with the lowest val relative residual, return the fit.

    One eigendecomposition of X~^T X~ serves every alpha. Val error is accumulated in chunks.
    Returns (fitted Ridge, {alpha: val relative residual}).
    """
    st = CrossStats.from_tensors(X, Y, chunk=chunk)
    evals, Q = torch.linalg.eigh(st.gram_x())
    evals = evals.clamp_min(0)  # tiny negative round-off on rank-deficient X (audit BUG-10)
    QtC = Q.T @ st.cross()
    vst = CrossStats.from_tensors(X_val, Y_val, chunk=chunk)  # val Grams give residuals exactly
    scores = {}
    for a in alphas:
        W = Q @ (QtC / (evals + a * st.n)[:, None])
        scores[float(a)] = _val_residual(W, st, vst)
    finite = {a: v for a, v in scores.items() if math.isfinite(v)}
    if not finite:
        raise ValueError(f"every ridge alpha gave a non-finite val residual: {scores}")
    best = min(finite, key=finite.get)
    m = Ridge(alpha=best).fit_stats(st)
    m.diag["val_residual"] = scores
    return m, scores


def _val_residual(W: Tensor, fit: CrossStats, val: CrossStats) -> float:
    """||(X_v - mu_x) W + mu_y - Y_v||_F / ||Y_v - mean(Y_v)||_F from val sufficient stats."""
    # E = (X_v - 1 mu_x^T) W + 1 mu_y^T - Y_v = X_v W - Y_v + 1 c^T, c = mu_y - W^T mu_x
    c = fit.mu_y - W.T @ fit.mu_x
    n = val.n
    sq = (
        torch.einsum("ij,ik,kj->", W, val.xtx, W)
        - 2 * torch.einsum("ij,ij->", W, val.xty)
        + val.sqy
        + 2 * (val.sx @ W - val.sy) @ c
        + n * (c @ c)
    )
    return float((sq.clamp_min(0) / val.fro2_y()).sqrt())
