"""Shared base for maps of the form f(x) = (x - mu_X) W + mu_Y."""

from __future__ import annotations

import torch
from torch import Tensor

from pkw.align.stats import DEFAULT_CHUNK, CrossStats


class AffineMap:
    """f(x) = (x - mu_x) W + mu_y. Subclasses set W in fit_stats.

    Parameters live in float32 (what the world model consumes); fits run in float64.
    `diag` holds scalar diagnostics that are saved with the map (scales, ranks, alpha).
    """

    name = "affine"

    def __init__(self):
        self.W: Tensor | None = None
        self.mu_x: Tensor | None = None
        self.mu_y: Tensor | None = None
        self.diag: dict = {}

    # --- LatentMap contract
    def fit(self, X: Tensor, Y: Tensor, chunk: int = DEFAULT_CHUNK) -> AffineMap:
        return self.fit_stats(CrossStats.from_tensors(X, Y, chunk=chunk, grams=self._needs_grams))

    def __call__(self, X: Tensor) -> Tensor:
        if self.W is None:
            raise RuntimeError(f"{self.name} map is not fitted")
        x = X.to(self.W.device, torch.float32)
        return (x - self.mu_x) @ self.W + self.mu_y

    def state_dict(self) -> dict:
        return {
            "name": self.name,
            "config": self.config(),
            "W": self.W,
            "mu_x": self.mu_x,
            "mu_y": self.mu_y,
            "diag": dict(self.diag),
        }

    # --- subclass hooks
    _needs_grams = True

    def fit_stats(self, st: CrossStats) -> AffineMap:  # pragma: no cover - abstract
        raise NotImplementedError

    def config(self) -> dict:
        return {}

    def load_state_dict(self, sd: dict) -> AffineMap:
        self.W, self.mu_x, self.mu_y = sd["W"], sd["mu_x"], sd["mu_y"]
        self.diag = dict(sd.get("diag", {}))
        return self

    def _set(self, W: Tensor, st: CrossStats) -> None:
        self.W = W.to(torch.float32)
        self.mu_x = st.mu_x.to(torch.float32)
        self.mu_y = st.mu_y.to(torch.float32)
        self.diag["n_fit"] = st.n


def procrustes_rotation(C: Tensor) -> tuple[Tensor, Tensor]:
    """R = U V^T from the thin SVD of C = X~^T Y~. Returns (R, singular values).

    R is d_s x d_t with orthonormal columns if d_s >= d_t, orthonormal rows otherwise.
    """
    U, S, Vh = torch.linalg.svd(C, full_matrices=False)
    return U @ Vh, S
