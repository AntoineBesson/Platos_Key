"""Fit (on the fit split) or load (from results/maps/) one donor -> recipient map.

Map checkpoints live at ``results/maps/{env}/{donor}_L{layer}_{map}.pt``. The handoff's path has
no env; maps are fitted on one env's frames, so the env is a folder level (docs/DECISIONS.md).
E1 and E2 load the same file.

Hyperparameters are chosen on the val split only (rule 4): ridge alpha and PCA k by val relative
residual; learned maps log their val residual per epoch. Every checkpoint also stores the val
geometry scores of its (donor, layer) pair, which are the x axis of the RQ2 scatter:

- ``retrieval_top1``: mapped donor frame vectors (token mean) retrieving the recipient vector of
  the same frame among all val frames (gallery size stored with it);
- ``mknn`` and ``cka``: raw donor vs recipient frame vectors (map-free, rotation invariant);
- ``val_residual``: relative residual of the map on val tokens.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor

from pkw.align import (
    CrossStats,
    PCAProcrustes,
    ProcrustesScale,
    build_map,
    select_ridge_alpha,
)
from pkw.metrics import linear_cka, mknn, relative_residual, retrieval_top1
from pkw.run.common import CACHE, MODEL_IDS, RECIPIENT, RESULTS
from pkw.wm.adapter import IdentityMap

log = logging.getLogger("pkw.run.maps")

MAP_NAMES = (
    "identity",  # native self-swap: recipient as donor, no map
    "procrustes",
    "pca_procrustes",
    "ridge",
    "learned_linear",
    "mlp",
    "random_orthogonal",
    "shuffled_procrustes",
)
FLOORS = ("random_orthogonal", "shuffled_procrustes")
RIDGE_ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
PCA_KS = (64, 128, 256)


def map_path(
    env: str, donor: str, layer: int, map_name: str, root: Path = RESULTS / "maps"
) -> Path:
    return Path(root) / env / f"{donor}_L{layer}_{map_name}.pt"


def cache_file(donor: str, layer: int, env: str, split: str, root: Path = CACHE) -> Path:
    from pkw.run.controls import model_id

    mid = MODEL_IDS.get(donor) or model_id(donor)
    return Path(root) / mid / f"layer{layer}" / env / f"{split}.safetensors"


def load_cached(
    donor: str, layer: int, env: str, split: str, root: Path = CACHE
) -> tuple[Tensor, Tensor]:
    """(tokens [N, H, W, D] fp16, frame_ids [N, 2]) from scripts/cache_features.py output."""
    p = cache_file(donor, layer, env, split, root)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} missing: run scripts/cache_features.py --env {env} --split {split} "
            f"--encoders {donor} (layer {layer})"
        )
    with safe_open(str(p), "pt") as f:
        return f.get_tensor("tokens"), f.get_tensor("frame_ids")


def load_split_pairs(
    donor: str, layer: int, env: str, split: str, root: Path = CACHE
) -> tuple[Tensor, Tensor, tuple[int, int]]:
    """Paired donor / recipient tokens of one split: X [N*H*W, d_s], Y [N*H*W, d_t], (N, HW).

    Both caches must hold the same frames in the same order (they share the split file).
    """
    xt, xid = load_cached(donor, layer, env, split, root)
    yt, yid = load_cached(RECIPIENT, -1, env, split, root)
    if not torch.equal(xid, yid):
        raise ValueError(f"{donor} and {RECIPIENT} caches of {env}/{split} hold different frames")
    if xt.shape[:3] != yt.shape[:3]:
        raise ValueError(f"grid mismatch {tuple(xt.shape[:3])} vs {tuple(yt.shape[:3])}")
    n, h, w = xt.shape[:3]
    return xt.reshape(n * h * w, -1), yt.reshape(n * h * w, -1), (n, h * w)


@torch.no_grad()
def _apply(m, X: Tensor, chunk: int = 65_536) -> Tensor:
    """Map output on the CPU: trained maps (learned_linear, mlp) fit and stay on the GPU, while
    the val features they are scored against are CPU tensors."""
    return torch.cat(
        [m(X[i : i + chunk].float()).float().cpu() for i in range(0, X.shape[0], chunk)]
    )


@torch.no_grad()
def val_geometry(m, Xv: Tensor, Yv: Tensor, n_frames: int, k: int = 10) -> dict:
    """Geometry of one (donor, layer, map) on val. Frame vectors are token means."""
    pred = _apply(m, Xv)
    fx = Xv.float().reshape(n_frames, -1, Xv.shape[-1]).mean(1)
    fy = Yv.float().reshape(n_frames, -1, Yv.shape[-1]).mean(1)
    fp = pred.reshape(n_frames, -1, pred.shape[-1]).mean(1)
    r = retrieval_top1(fp, fy)
    return {
        "val_residual": relative_residual(pred, Yv.float()),
        "retrieval_top1": r["top1"],
        "retrieval_gallery": r["gallery"],
        "retrieval_chance": r["chance"],
        "mknn": mknn(fx, fy, k=min(k, n_frames - 1)),
        "mknn_k": min(k, n_frames - 1),
        "cka": linear_cka(fx, fy),
        "pooling": "token mean per frame",
        "val_frames": n_frames,
    }


def fit_map(
    map_name: str,
    X: Tensor,
    Y: Tensor,
    Xv: Tensor,
    Yv: Tensor,
    tokens_per_frame: int,
    seed: int = 0,
    **kw,
):
    """Fit one map on the fit split, choosing its hyperparameter on val. Returns (map, info)."""
    info: dict = {}
    if map_name == "procrustes":
        m = ProcrustesScale().fit(X, Y)
    elif map_name == "pca_procrustes":
        st = CrossStats.from_tensors(X, Y)
        scores = {}
        best = None
        for k in kw.get("ks", PCA_KS):
            if k > min(X.shape[1], Y.shape[1]):
                continue
            cand = PCAProcrustes(k=k).fit_stats(st)
            scores[k] = relative_residual(_apply(cand, Xv), Yv.float())
            if best is None or scores[k] < scores[best[0]]:
                best = (k, cand)
        m = best[1]
        info["val_residual_by_k"] = scores
        info["k"] = best[0]
    elif map_name == "ridge":
        m, scores = select_ridge_alpha(X, Y, Xv, Yv, kw.get("alphas", RIDGE_ALPHAS))
        info["val_residual_by_alpha"] = scores
        info["alpha"] = m.alpha
    elif map_name in ("learned_linear", "mlp"):
        m = build_map(map_name, seed=seed, **kw.get("train", {})).fit(X, Y, val=(Xv, Yv))
    elif map_name == "random_orthogonal":
        m = build_map(map_name, seed=seed).fit(X, Y)
    elif map_name == "shuffled_procrustes":
        # Whole frames are shuffled, so only positional structure survives (S2 note).
        m = build_map(map_name, seed=seed, group_size=tokens_per_frame).fit(X, Y)
    else:
        raise KeyError(f"unknown map {map_name!r}; choose from {MAP_NAMES}")
    return m, info


def get_map(
    env: str,
    donor: str,
    layer: int,
    map_name: str,
    *,
    seed: int = 0,
    cache_root: Path = CACHE,
    maps_root: Path = RESULTS / "maps",
    refit: bool = False,
    **kw,
):
    """Load ``results/maps/{env}/{donor}_L{layer}_{map}.pt`` or fit and save it. Returns
    (map, meta) where meta holds the fit and val diagnostics."""
    from pkw.run.controls import fit_noise_map, is_native_view, load_any_map, parse_noise

    if map_name == "identity":
        if not is_native_view(donor):
            raise ValueError("the identity map only makes sense with the recipient as donor")
        return IdentityMap(), {"map": "identity", "donor": donor}
    path = map_path(env, donor, layer, map_name, maps_root)
    if path.exists() and not refit:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if donor == "vjepa2" and ck["meta"].get("model_id") != MODEL_IDS["vjepa2"]:
            # Audit BUG-01: an S5 V-JEPA 2 map was fitted on tokens with the wrong RoPE grid.
            log.warning("%s was fitted on the S5 V-JEPA 2 cache (RoPE bug); refitting", path)
        else:
            return load_any_map(ck["state"]), ck["meta"]
    if map_name == "wm_linear":  # control (d): needs the world model, fitted by pkw.run.wm_map
        raise FileNotFoundError(
            f"{path} missing: train it with `python -m pkw.run.wm_map --task {env} "
            f"--donor {donor} --layer {layer} --ckpt-base $CKPT --data-dir $DATASET_DIR`"
        )
    if "@" in map_name:  # cross-domain map (control (i)): fitted by pkw.run.xdomain, never here
        raise FileNotFoundError(
            f"{path} missing: fit it with `python -m pkw.run.xdomain --donors {donor} "
            f"--maps {map_name.split('@')[0]} --tasks {env} --ade-root $ADE`"
        )
    if parse_noise(map_name):
        if donor != RECIPIENT or layer != -1:
            raise ValueError("noise maps act on the recipient's own tokens (donor dinov2, L-1)")
        m, info = fit_noise_map(env, map_name, cache_root, maps_root)
        Xv, Yv, (nv, tpf) = load_split_pairs(RECIPIENT, -1, env, "val", cache_root)
        meta = {
            "env": env,
            "donor": donor,
            "layer": layer,
            "map": map_name,
            "seed": seed,
            "tokens_per_frame": tpf,
            **info,
            "diag": m.diag,
            "geometry": val_geometry(m, Xv, Yv, nv),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": m.state_dict(), "meta": meta}, path)
        return m, meta
    X, Y, (_, tpf) = load_split_pairs(donor, layer, env, "fit", cache_root)
    Xv, Yv, (nv, _) = load_split_pairs(donor, layer, env, "val", cache_root)
    log.info(
        "fitting %s %s L%d on %s: %d fit tokens, %d val tokens",
        map_name,
        donor,
        layer,
        env,
        X.shape[0],
        Xv.shape[0],
    )
    m, info = fit_map(map_name, X, Y, Xv, Yv, tpf, seed=seed, **kw)
    meta = {
        "env": env,
        "donor": donor,
        "model_id": MODEL_IDS.get(donor, donor),
        "layer": layer,
        "map": map_name,
        "seed": seed,
        "n_fit_tokens": int(X.shape[0]),
        "n_val_tokens": int(Xv.shape[0]),
        "tokens_per_frame": tpf,
        **info,
        "diag": {
            k: v
            for k, v in getattr(m, "diag", {}).items()
            if isinstance(v, (int, float, str, list, dict))
        },
        "geometry": val_geometry(m, Xv, Yv, nv),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": m.state_dict(), "meta": meta}, path)
    return m, meta
