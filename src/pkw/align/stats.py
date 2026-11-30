"""Streaming sufficient statistics for closed-form maps.

n can exceed a million tokens, so no map ever forms the centered n x d matrices. We accumulate
sums, Grams and the cross Gram in float64, chunk by chunk, and center analytically:

    X~^T Y~ = X^T Y - n mu_X^T mu_Y
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch
from torch import Tensor

DEFAULT_CHUNK = 65_536


def iter_chunks(
    X: Tensor, Y: Tensor, chunk: int = DEFAULT_CHUNK
) -> Iterator[tuple[Tensor, Tensor]]:
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"X and Y need the same number of rows, got {X.shape[0]} and {Y.shape[0]}")
    for i in range(0, X.shape[0], chunk):
        yield X[i : i + chunk], Y[i : i + chunk]


class CrossStats:
    """Accumulates n, column sums, X^T X, Y^T Y and X^T Y in float64."""

    def __init__(self, d_s: int, d_t: int, device: torch.device | str = "cpu", grams: bool = True):
        kw = dict(dtype=torch.float64, device=device)
        self.d_s, self.d_t, self.grams = d_s, d_t, grams
        self.n = 0
        self.sx = torch.zeros(d_s, **kw)
        self.sy = torch.zeros(d_t, **kw)
        self.xty = torch.zeros(d_s, d_t, **kw)
        self.sqx = torch.zeros((), **kw)  # sum of squared entries
        self.sqy = torch.zeros((), **kw)
        self.xtx = torch.zeros(d_s, d_s, **kw) if grams else None
        self.yty = torch.zeros(d_t, d_t, **kw) if grams else None

    @classmethod
    def from_tensors(cls, X: Tensor, Y: Tensor, chunk: int = DEFAULT_CHUNK, grams: bool = True):
        return cls.from_chunks(iter_chunks(X, Y, chunk), grams=grams)

    @classmethod
    def from_chunks(cls, chunks: Iterable[tuple[Tensor, Tensor]], grams: bool = True):
        st = None
        for x, y in chunks:
            if st is None:
                st = cls(x.shape[1], y.shape[1], device=x.device, grams=grams)
            st.update(x, y)
        if st is None:
            raise ValueError("no data")
        return st

    def update(self, x: Tensor, y: Tensor) -> CrossStats:
        x = x.reshape(-1, self.d_s).to(torch.float64)
        y = y.reshape(-1, self.d_t).to(torch.float64)
        if x.shape[0] != y.shape[0]:
            raise ValueError("chunk row counts differ")
        self.n += x.shape[0]
        self.sx += x.sum(0)
        self.sy += y.sum(0)
        self.xty += x.T @ y
        self.sqx += (x * x).sum()
        self.sqy += (y * y).sum()
        if self.grams:
            self.xtx += x.T @ x
            self.yty += y.T @ y
        return self

    # centered quantities
    @property
    def mu_x(self) -> Tensor:
        return self.sx / self.n

    @property
    def mu_y(self) -> Tensor:
        return self.sy / self.n

    def cross(self) -> Tensor:
        """X~^T Y~, [d_s, d_t]."""
        return self.xty - self.n * torch.outer(self.mu_x, self.mu_y)

    def gram_x(self) -> Tensor:
        """X~^T X~, [d_s, d_s]."""
        self._need_grams()
        return self.xtx - self.n * torch.outer(self.mu_x, self.mu_x)

    def gram_y(self) -> Tensor:
        """Y~^T Y~, [d_t, d_t]."""
        self._need_grams()
        return self.yty - self.n * torch.outer(self.mu_y, self.mu_y)

    def fro2_x(self) -> Tensor:
        """||X~||_F^2."""
        return self.sqx - self.n * (self.mu_x @ self.mu_x)

    def fro2_y(self) -> Tensor:
        return self.sqy - self.n * (self.mu_y @ self.mu_y)

    def _need_grams(self):
        if not self.grams:
            raise RuntimeError("CrossStats built with grams=False")
