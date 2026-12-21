"""Control (d): a linear map trained *through* the frozen world model (map name ``wm_linear``).

    uv run python -m pkw.run.wm_map --task pusht --donor dinov3 \
        --ckpt-base $CKPT --data-dir $DATASET_DIR [--device cuda]

Every other map is fitted on token error. This one is trained on what the planner uses: the
frozen DINO-WM predictor's output. For a window of ``num_hist`` history frames and the true
actions, the loss is the MSE between the predictor's visual predictions for the next ``horizon``
steps from the mapped donor history and from the native history (function matching), plus a
small token term (``token_weight``) that keeps the mapped tokens near DINOv2's:

    L(W, b) = mean_k || P_k(X W + b) - P_k(Y) ||^2 + token_weight * || X W + b - Y ||^2

W, b start from the ridge map (fit split, alpha on val). Training windows come from the fit
episodes of DINO-WM's *training* trajectories, early stopping and the learning rate from the val
episodes (rule 4); held-out trajectories are never seen. The map is saved as
``results/maps/{task}/{donor}_L{layer}_wm_linear.pt`` with the val geometry of the task caches
when they exist, and then plans like any other map (``e1_plan --map wm_linear``).
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import torch
from torch import Tensor

from pkw.run.common import CACHE, RESULTS, TASKS

log = logging.getLogger("pkw.run.wm_map")
MAP_NAME = "wm_linear"


class WMLinear:
    """f(x) = x W + b; trained by ``train_wm_map``."""

    name = MAP_NAME

    def __init__(self, W: Tensor | None = None, b: Tensor | None = None):
        self.W, self.b, self.diag = W, b, {}

    @classmethod
    def from_affine(cls, m) -> WMLinear:
        """From an ``AffineMap`` ((x - mu_x) W + mu_y) such as the ridge map."""
        W = m.W.float().clone()
        return cls(W, (m.mu_y - m.mu_x @ m.W).float().clone())

    def __call__(self, X: Tensor) -> Tensor:
        return X.to(self.W.device, torch.float32) @ self.W + self.b

    def fit(self, X, Y):  # LatentMap contract; trained by train_wm_map
        return self

    def state_dict(self) -> dict:
        return {
            "name": self.name,
            "config": {},
            "W": self.W.detach().cpu(),
            "b": self.b.detach().cpu(),
            "diag": dict(self.diag),
        }

    def load_state_dict(self, sd: dict) -> WMLinear:
        self.W, self.b, self.diag = sd["W"], sd["b"], dict(sd.get("diag", {}))
        return self


def predict_visual(wm, z_hist: Tensor, proprio_hist: Tensor, acts: Tensor) -> Tensor:
    """``rollout_from_tokens`` with gradients: visual predictions [B, H, N, D]."""
    from einops import rearrange

    from pkw.wm.adapter import _FixedTokens, swap_encoder

    b, n = z_hist.shape[:2]
    fixed = _FixedTokens(rearrange(z_hist, "b t p d -> (b t) p d"))
    obs0 = {"visual": torch.zeros(b, n, 3, 1, 1, device=z_hist.device), "proprio": proprio_hist}
    with swap_encoder(wm, fixed):
        z_obses, _ = wm.rollout(obs0, acts)
    return z_obses["visual"][:, n:]


def train_wm_map(
    wm,
    init: WMLinear,
    train: dict,
    val: dict,
    epochs: int = 20,
    lrs=(1e-4, 3e-5),
    batch: int = 16,
    token_weight: float = 0.1,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[WMLinear, dict]:
    """train / val: {"x": donor tokens [N, n, P, ds], "y": native [N, n, P, dt], "proprio":
    [N, n, Pp], "acts": [N, n + H - 1, A]}. Returns the best map over (lr, epoch) by val loss."""
    for p in wm.parameters():
        p.requires_grad_(False)

    def loss_on(W, b, d, idx, with_grad):
        x = d["x"][idx].to(device).float()
        y = d["y"][idx].to(device).float()
        ph, ac = d["proprio"][idx].to(device).float(), d["acts"][idx].to(device).float()
        with torch.no_grad():
            target = predict_visual(wm, y, ph, ac)
        ctx = torch.enable_grad() if with_grad else torch.no_grad()
        with ctx:
            z = x @ W + b
            pred = predict_visual(wm, z, ph, ac)
            return ((pred - target) ** 2).mean() + token_weight * ((z - y) ** 2).mean()

    def val_loss(W, b):
        n = len(val["x"])
        tot = sum(
            float(loss_on(W, b, val, list(range(i, min(n, i + batch))), False))
            * (min(n, i + batch) - i)
            for i in range(0, n, batch)
        )
        return tot / n

    start = val_loss(init.W.to(device), init.b.to(device))
    best = {"val_loss": start, "lr": None, "epoch": 0, "W": init.W, "b": init.b}
    history = {}
    g = torch.Generator().manual_seed(seed)
    n = len(train["x"])
    for lr in lrs:
        W = init.W.clone().to(device).requires_grad_(True)
        b = init.b.clone().to(device).requires_grad_(True)
        opt = torch.optim.Adam([W, b], lr=lr)
        curve = []
        for ep in range(1, epochs + 1):
            perm = torch.randperm(n, generator=g).tolist()
            for i in range(0, n, batch):
                opt.zero_grad()
                loss = loss_on(W, b, train, perm[i : i + batch], True)
                loss.backward()
                opt.step()
            v = val_loss(W.detach(), b.detach())
            curve.append(v)
            if v < best["val_loss"]:
                best = {
                    "val_loss": v,
                    "lr": lr,
                    "epoch": ep,
                    "W": W.detach().cpu().clone(),
                    "b": b.detach().cpu().clone(),
                }
        history[str(lr)] = curve
    m = WMLinear(best["W"].cpu(), best["b"].cpu())
    info = {
        "val_loss_init": start,
        "val_loss_best": best["val_loss"],
        "lr": best["lr"],
        "epoch": best["epoch"],
        "val_loss_by_lr": history,
        "token_weight": token_weight,
        "epochs": epochs,
        "batch": batch,
    }
    m.diag = {k: v for k, v in info.items() if k != "val_loss_by_lr"}
    return m, info


def window_set(data, episodes, n, num_hist, frameskip, horizon, seed, donor_fn, native_fn):
    """Windows from the given episodes, with donor and native tokens of their history frames."""
    from pkw.run.e1_rollout import build_batch, sample_windows

    lengths = data.seq_lengths
    sub = [lengths[e] if e in set(episodes) else 0 for e in range(len(lengths))]
    wins = sample_windows(sub, n, num_hist, frameskip, horizon, seed)
    out = {"x": [], "y": [], "proprio": [], "acts": []}
    for i in range(0, len(wins), 16):
        b = build_batch(data, wins[i : i + 16], num_hist, frameskip, horizon)
        out["x"].append(donor_fn(b["visual_hist"]).half().cpu())
        out["y"].append(native_fn(b["visual_hist"]).half().cpu())
        out["proprio"].append(b["proprio_hist"])
        out["acts"].append(b["acts"])
    return {k: torch.cat(v) for k, v in out.items()}


def fit_and_save(
    task: str,
    donor: str,
    layer: int,
    ckpt_base,
    data_dir,
    device: str = "cuda",
    n_train: int = 2000,
    n_val: int = 400,
    horizon: int = 2,
    seed: int = 0,
    maps_root=RESULTS / "maps",
    cache_root=CACHE,
    **train_kw,
):
    from pathlib import Path

    from einops import rearrange

    from pkw.run.common import cached_encoder
    from pkw.run.data import DinoWMTrajectories
    from pkw.run.e1_rollout import encode_visual
    from pkw.run.e1_state_probe import split_episodes
    from pkw.run.maps import get_map, load_split_pairs, map_path, val_geometry
    from pkw.wm.adapter import DinoWM, to_uint8_frames

    t0 = time.time()
    ck = Path(ckpt_base) / "outputs" / TASKS[task][0]
    dwm = DinoWM.load(ck, device=device)
    data = DinoWMTrajectories(ck, data_dir, "train")
    fit_eps, val_eps = split_episodes(len(data), 0.15, seed)
    enc = cached_encoder(donor, device)

    @torch.no_grad()
    def donor_fn(v):  # [B, n, 3, H, W] normalized -> [B, n, P, ds]
        b = v.shape[0]
        flat = to_uint8_frames(rearrange(v, "b t ... -> (b t) ..."))
        tok = enc.encode(flat.to(device), [layer])[layer].tokens
        return rearrange(tok, "(b t) h w d -> b t (h w) d", b=b)

    @torch.no_grad()
    def native_fn(v):
        return encode_visual(dwm.wm, v.to(device))

    nh, fs = dwm.num_hist, dwm.frameskip
    tr = window_set(data, fit_eps, n_train, nh, fs, horizon, seed, donor_fn, native_fn)
    va = window_set(data, val_eps, n_val, nh, fs, horizon, seed + 1, donor_fn, native_fn)
    ridge, ridge_meta = get_map(
        task, donor, layer, "ridge", maps_root=maps_root, cache_root=cache_root
    )
    m, info = train_wm_map(
        dwm.wm, WMLinear.from_affine(ridge), tr, va, device=device, seed=seed, **train_kw
    )
    try:
        Xv, Yv, (nv, _) = load_split_pairs(donor, layer, task, "val", cache_root)
        geo = val_geometry(m, Xv, Yv, nv)
    except FileNotFoundError:
        geo = None
    meta = {
        "env": task,
        "donor": donor,
        "layer": layer,
        "map": MAP_NAME,
        "seed": seed,
        "init": "ridge",
        "ridge_geometry": ridge_meta.get("geometry"),
        "n_train_windows": len(tr["x"]),
        "n_val_windows": len(va["x"]),
        "horizon": horizon,
        "num_hist": nh,
        "frameskip": fs,
        **info,
        "geometry": geo,
        "seconds": time.time() - t0,
    }
    p = map_path(task, donor, layer, MAP_NAME, maps_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": m.state_dict(), "meta": meta}, p)
    return m, meta, p


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--donor", required=True)
    p.add_argument("--layer", type=int, default=-1)
    p.add_argument("--ckpt-base", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-val", type=int, default=400)
    p.add_argument("--horizon", type=int, default=2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    _, meta, path = fit_and_save(
        a.task,
        a.donor,
        a.layer,
        a.ckpt_base,
        a.data_dir,
        a.device,
        a.n_train,
        a.n_val,
        a.horizon,
        a.seed,
        epochs=a.epochs,
    )
    print(json.dumps({k: meta[k] for k in ("val_loss_init", "val_loss_best", "lr", "epoch")}))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
