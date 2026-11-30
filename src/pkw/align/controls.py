"""Floor controls: a random semi-orthogonal map and Procrustes on shuffled pairs."""

from __future__ import annotations

import torch
from torch import Tensor

from pkw.align.procrustes import ProcrustesScale, _scales
from pkw.align.stats import DEFAULT_CHUNK, CrossStats


def random_semi_orthogonal(d_s: int, d_t: int, seed: int) -> Tensor:
    """Haar-random d_s x d_t matrix with orthonormal columns (d_s >= d_t) or rows."""
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(max(d_s, d_t), min(d_s, d_t), generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    q = q * torch.sign(torch.diagonal(r))  # sign fix makes the draw Haar
    return q if d_s >= d_t else q.T


class RandomOrthogonal(ProcrustesScale):
    """Same means and the same scale rule as ProcrustesScale, but R is random (seeded)."""

    name = "random_orthogonal"

    def __init__(self, seed: int = 0, scale: str = "projected"):
        super().__init__(scale=scale)
        self.seed = seed

    def config(self):
        return {"seed": self.seed, "scale": self.scale_mode}

    def fit_stats(self, st: CrossStats) -> RandomOrthogonal:
        # Same scale rule as ProcrustesScale, applied to the random R, so the output norm matches
        # ||Y~|| like the Procrustes and shuffled fits do and only the direction differs.
        ref = ProcrustesScale(scale=self.scale_mode).fit_stats(st)
        R = random_semi_orthogonal(st.d_s, st.d_t, self.seed).to(st.xty.device)
        fro2_xr = torch.einsum("ij,ik,kj->", R, st.gram_x(), R)
        sc = _scales(st.fro2_y(), st.fro2_x(), fro2_xr, (R * st.cross()).sum())
        self.diag["scale_procrustes_fit"] = ref.scale
        self._finish(R, sc, st)
        return self


def shuffle_index(n: int, seed: int, group_size: int | None = None) -> Tensor:
    """Row permutation for ShuffledProcrustes. With group_size=T, whole blocks of T rows move
    together and keep their internal order: perm[f*T + j] = frames[f]*T + j."""
    g = torch.Generator().manual_seed(seed)
    if group_size is None:
        return torch.randperm(n, generator=g)
    T = group_size
    if n % T:
        raise ValueError(f"n={n} is not a multiple of group_size={T}")
    frames = torch.randperm(n // T, generator=g)
    return (frames[:, None] * T + torch.arange(T)).reshape(-1)


class ShuffledProcrustes(ProcrustesScale):
    """ProcrustesScale fit after permuting the rows of Y (seeded).

    group_size=None shuffles single tokens. group_size=T (tokens per frame) shuffles whole
    frames, so patch (i, j) of frame a pairs with patch (i, j) of frame b: only positional
    structure survives.
    """

    name = "shuffled_procrustes"

    def __init__(self, seed: int = 0, group_size: int | None = None, scale: str = "projected"):
        super().__init__(scale=scale)
        self.seed, self.group_size = seed, group_size

    def config(self):
        return {"seed": self.seed, "group_size": self.group_size, "scale": self.scale_mode}

    def fit(self, X: Tensor, Y: Tensor, chunk: int = DEFAULT_CHUNK) -> ShuffledProcrustes:
        n = Y.shape[0]
        perm = shuffle_index(n, self.seed, self.group_size)
        st = CrossStats(X.shape[1], Y.shape[1], device=X.device)
        for i in range(0, n, chunk):
            st.update(X[i : i + chunk], Y[perm[i : i + chunk].to(Y.device)])
        self.diag["group_size"] = self.group_size
        return self.fit_stats(st)
