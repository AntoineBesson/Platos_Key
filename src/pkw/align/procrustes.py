"""Plato's Key map: rotation + scale, and its PCA-k variant. See docs/HANDOFF.md, Method spec."""

from __future__ import annotations

import torch

from pkw.align.base import AffineMap, procrustes_rotation
from pkw.align.stats import CrossStats

SCALES = ("projected", "hazy", "lstsq")


def _scales(st_fro2_y, fro2_x, fro2_xr, trace_cs):
    return {
        # ||Y~|| / ||X~ R||. Equals the Hazy ratio when d_s <= d_t (R has orthonormal rows).
        "projected": float((st_fro2_y / fro2_xr).sqrt()),
        # Hazy post: ||Y~|| / ||X~||.
        "hazy": float((st_fro2_y / fro2_x).sqrt()),
        # argmin_s ||s X~ R - Y~||^2 = tr(R^T X~^T Y~) / ||X~ R||^2.
        "lstsq": float(trace_cs / fro2_xr),
    }


class ProcrustesScale(AffineMap):
    """f(x) = s (x - mu_X) R + mu_Y with R = U V^T from svd(X~^T Y~).

    scale="projected" (default) uses ||Y~||_F / ||X~ R||_F. It is the Hazy ratio
    ||Y~||_F / ||X~||_F whenever d_s <= d_t, and stays correct when d_s > d_t, where the Hazy
    ratio shrinks the map, by up to sqrt(d_t / d_s) (reached for isotropic donors; much less for
    the anisotropic spectra of real ViT features). All three scales are logged in `diag`; report
    scale_hazy / scale_projected per donor. The norm-matched scale is not MSE-optimal under
    noise: scale_lstsq is smaller.

    R is the orthogonal-Procrustes (thin SVD) solution. It minimises ||X~ R - Y~|| over
    semi-orthogonal R when d_s <= d_t, where ||X~ R|| does not depend on R. When d_s > d_t and
    X~ is anisotropic, ||X~ R|| does depend on R and the best semi-orthogonal map (a Stiefel
    problem with no closed form) can do much better (audit RSN-01; test_align has a 2 -> 1
    example where it is exact and this R leaves a residual of about 0.74).
    """

    name = "procrustes"

    def __init__(self, scale: str = "projected"):
        super().__init__()
        if scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES}")
        self.scale_mode = scale
        self.R = None
        self.scale = None

    def config(self):
        return {"scale": self.scale_mode}

    @property
    def _needs_grams(self):
        return True  # ||X~ R||^2 = tr(R^T X~^T X~ R)

    def fit_stats(self, st: CrossStats) -> ProcrustesScale:
        C = st.cross()
        R, S = procrustes_rotation(C)
        fro2_xr = torch.einsum("ij,ik,kj->", R, st.gram_x(), R)
        sc = _scales(st.fro2_y(), st.fro2_x(), fro2_xr, S.sum())
        self._finish(R, sc, st)
        return self

    def _finish(self, R, sc, st):
        self.scale = sc[self.scale_mode]
        self.R = R.to(torch.float32)
        self.diag.update({f"scale_{k}": v for k, v in sc.items()})
        self.diag["rank"] = min(R.shape)
        self._set(self.scale * R, st)

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.scale = self.diag[f"scale_{self.scale_mode}"]
        self.R = self.W / self.scale
        return self


def top_components(gram: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k eigenvectors [d, k] and eigenvalues of a symmetric PSD matrix, descending."""
    evals, evecs = torch.linalg.eigh(gram)
    idx = torch.argsort(evals, descending=True)[:k]
    return evecs[:, idx], evals[idx]


class PCAProcrustes(ProcrustesScale):
    """Project both sides to their top-k principal components, fit rotation + scale there.

    f(x) = s (x - mu_X) P_X R_k P_Y^T + mu_Y, with P_X [d_s, k], P_Y [d_t, k] from the fit split.
    """

    name = "pca_procrustes"

    def __init__(self, k: int, scale: str = "projected"):
        super().__init__(scale=scale)
        self.k = k

    def config(self):
        return {"k": self.k, "scale": self.scale_mode}

    def fit_stats(self, st: CrossStats) -> PCAProcrustes:
        k = min(self.k, st.d_s, st.d_t)
        Px, ex = top_components(st.gram_x(), k)
        Py, ey = top_components(st.gram_y(), k)
        Ck = Px.T @ st.cross() @ Py
        Rk, S = procrustes_rotation(Ck)
        Gk = Px.T @ st.gram_x() @ Px
        fro2_xr = torch.einsum("ij,ik,kj->", Rk, Gk, Rk)
        sc = _scales(ey.sum(), ex.sum(), fro2_xr, S.sum())  # norms inside the k-subspaces
        self.diag["var_kept_x"] = float(ex.sum() / st.fro2_x())
        self.diag["var_kept_y"] = float(ey.sum() / st.fro2_y())
        self.diag["k"] = k
        self._finish(Px @ Rk @ Py.T, sc, st)
        self.diag["rank"] = k
        return self
