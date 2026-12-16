"""Control (h): a same-domain *geometric* readout. Where are the agent and the T in PushT?

    uv run python -m pkw.run.e1_mask_probe --ckpt-base $CKPT --data-dir $DATA \
        --donors dinov3 siglip2 --maps procrustes ridge mlp random_orthogonal [--device cuda]

The segmentation test (e1_probe) is geometric but out of domain (ADE20K, maps refit there); the
planning test is in domain but functional. This readout is both geometric and in domain: the
same PushT frames, the same 14 x 14 grid and the *same E1 maps* the planner uses, so the only
difference with planning is the kind of task.

Protocol (rule 4), frames and splits as in ``e1_state_probe`` (fit and val from disjoint train
episodes, test from DINO-WM's held-out part, run once):

- Targets per patch: the fraction of the patch covered by the agent and by the block, from the
  frame's state through DINO-WM's own PushT geometry (``PushTEnv._set_state`` then
  ``pymunk_to_shapely``), on the 512 px window the frame is rendered from (the 224 px frame is a
  resize of the whole window, so patch (i, j) covers window rows i and columns j in 1/14 steps).
- Readout: one linear ridge map per token (384 -> 2) on native DINOv2 tokens, strength chosen
  on val; the same readout reads the mapped donor tokens. Upper bound: a readout trained on the
  donor's own tokens.
- Metric: soft IoU per class and frame, sum(min(p, y)) / sum(max(p, y)) over the 196 patches
  with p clipped to [0, 1] (the agent covers about half a patch, so hard masks would be empty);
  mIoU = mean over agent and block. Retention = mapped mIoU / native, bootstrap over frames.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence

import torch
from torch import Tensor

from pkw.run.common import git_sha, guard_test_once, job_key, make_run_dir, write_metrics
from pkw.run.e1_state_probe import featurize, ratio_ci, sample_frames, split_episodes

WINDOW = 512  # PushT's pygame window; frames are this window resized to 224 px
CLASSES = ("agent", "block")


def patch_fractions(geoms: Sequence[tuple], grid: int = 14, window: int = WINDOW) -> Tensor:
    """[(agent geometry, block geometry)] in window pixels -> [N, grid * grid, 2] coverage
    fractions; patches in row-major order (row = y, column = x), as the token grid."""
    import numpy as np
    import shapely

    step = window / grid
    ys, xs = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
    boxes = shapely.box(
        xs.ravel() * step, ys.ravel() * step, (xs.ravel() + 1) * step, (ys.ravel() + 1) * step
    )
    area = step * step
    out = np.zeros((len(geoms), grid * grid, 2), dtype=np.float32)
    for n, gs in enumerate(geoms):
        for c, g in enumerate(gs):
            out[n, :, c] = shapely.area(shapely.intersection(boxes, g)) / area
    return torch.from_numpy(out)


def pusht_geometries(states: Tensor) -> list[tuple]:
    """Agent disc and block polygon of each PushT state (x, y, block x, y, angle, ...)."""
    from shapely.geometry import Point

    from pkw.wm.dinowm import setup

    setup(hub=False)
    from env.pusht.pusht_env import PushTEnv, pymunk_to_shapely

    env = PushTEnv()
    env.reset()
    radius = float(next(iter(env.agent.shapes)).radius)
    out = []
    for s in states.double().numpy():
        env._set_state(s[:5])
        agent = Point(float(env.agent.position[0]), float(env.agent.position[1])).buffer(radius)
        out.append((agent, pymunk_to_shapely(env.block, env.block.shapes)))
    return out


class TokenRidge:
    """Per-token linear readout Y ~ X W + b (primal ridge; D is small)."""

    def __init__(self, lam: float):
        self.lam = lam

    def fit(self, X: Tensor, Y: Tensor) -> TokenRidge:
        X, Y = X.reshape(-1, X.shape[-1]).double(), Y.reshape(-1, Y.shape[-1]).double()
        self.mx, self.my = X.mean(0), Y.mean(0)
        Xc = X - self.mx
        G = Xc.T @ Xc
        reg = self.lam * G.diagonal().mean()
        self.W = torch.linalg.solve(
            G + reg * torch.eye(len(G), dtype=G.dtype), Xc.T @ (Y - self.my)
        )
        return self

    def predict(self, X: Tensor) -> Tensor:
        shp = X.shape[:-1]
        x = X.reshape(-1, X.shape[-1]).double()
        return ((x - self.mx) @ self.W + self.my).float().reshape(*shp, -1)


def soft_iou(pred: Tensor, true: Tensor) -> Tensor:
    """[N, P, C] -> [N, C] soft IoU per frame and class."""
    p = pred.clamp(0, 1)
    inter = torch.minimum(p, true).sum(1)
    union = torch.maximum(p, true).sum(1).clamp_min(1e-8)
    return inter / union


def select(Xf, Yf, Xv, Yv, lams) -> tuple[TokenRidge, dict]:
    scores, best = {}, None
    for lam in lams:
        r = TokenRidge(lam).fit(Xf, Yf)
        scores[lam] = float(soft_iou(r.predict(Xv), Yv).mean())
        if best is None or scores[lam] > scores[best.lam]:
            best = r
    return best, {"lam": best.lam, "val_miou_by_lam": scores}


def _tokens_of(fn, frames: Tensor, n_patches: int = 196) -> Tensor:
    z = featurize(fn, frames)  # [N, P * D]
    return z.reshape(z.shape[0], n_patches, -1)


def run(
    native, mapped: dict, own: dict, splits: dict, lams=(1e-6, 1e-4, 1e-2, 1.0), seed: int = 0
) -> dict:
    """splits: {"fit"|"val"|"test": (frames [N, 3, H, W] normalized, targets [N, P, 2])}."""
    (ff, yf), (fv, yv), (ft, yt) = splits["fit"], splits["val"], splits["test"]
    P = yf.shape[1]

    def _tokens(fn, x):
        return _tokens_of(fn, x, P)

    Nf, Nv, Nt = (_tokens(native, x) for x in (ff, fv, ft))
    head, info = select(Nf, yf, Nv, yv, lams)
    nat = soft_iou(head.predict(Nt), yt)  # [N, 2]

    def row(config, iou, extra=None):
        r = {
            "config": config,
            "miou": float(iou.mean()),
            **{f"iou_{c}": float(iou[:, i].mean()) for i, c in enumerate(CLASSES)},
            "n_test": int(iou.shape[0]),
        }
        if config != "native":
            ret = ratio_ci(iou.mean(1), nat.mean(1), seed=seed)
            r.update(retention=ret[0], retention_lo=ret[1], retention_hi=ret[2])
        return {**r, **(extra or {})}

    rows = [row("native", nat, {"probe": info})]
    for name, fn in mapped.items():
        rows.append(row(name, soft_iou(head.predict(_tokens(fn, ft)), yt)))
    for name, fn in own.items():
        Of, Ov, Ot = (_tokens(fn, x) for x in (ff, fv, ft))
        h, inf = select(Of, yf, Ov, yv, lams)
        rows.append(row(f"{name}/own_probe", soft_iou(h.predict(Ot), yt), {"probe": inf}))
    return {"rows": rows, "n_fit": len(ff), "n_val": len(fv), "n_test": len(ft)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt-base", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--donors", nargs="+", default=["dinov3", "siglip2"])
    p.add_argument("--maps", nargs="+", default=["procrustes", "ridge", "mlp", "random_orthogonal"])
    p.add_argument("--layer", type=int, default=-1)
    p.add_argument("--n-fit", type=int, default=3000)
    p.add_argument("--n-val", type=int, default=600)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--run-id", default=None)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)

    job = {
        "exp": "e1_mask_probe",
        "task": "pusht",
        "donors": a.donors,
        "maps": a.maps,
        "layer": a.layer,
        "n_fit": a.n_fit,
        "n_val": a.n_val,
        "n_test": a.n_test,
        "seed": a.seed,
    }
    job["key"] = job_key(job)
    guard_test_once(job, force=a.force)

    from pathlib import Path

    from pkw.run.common import TASKS, cached_encoder
    from pkw.run.data import DinoWMTrajectories
    from pkw.run.e1_rollout import encode_visual
    from pkw.run.e1_state_probe import _load_split
    from pkw.run.maps import get_map
    from pkw.wm.adapter import DinoWM, SwappedEncoder, to_uint8_frames

    t0 = time.time()
    ck = Path(a.ckpt_base) / "outputs" / TASKS["pusht"][0]
    dwm = DinoWM.load(ck, device=a.device)
    train = DinoWMTrajectories(ck, a.data_dir, "train")
    test = DinoWMTrajectories(ck, a.data_dir, "valid")
    fit_eps, val_eps = split_episodes(len(train), 0.15, a.seed)
    pairs = {
        "fit": (train, sample_frames(train.seq_lengths, fit_eps, a.n_fit, a.seed)),
        "val": (train, sample_frames(train.seq_lengths, val_eps, a.n_val, a.seed + 1)),
        "test": (
            test,
            sample_frames(test.seq_lengths, list(range(len(test))), a.n_test, a.seed + 2),
        ),
    }
    splits = {}
    for k, (data, pr) in pairs.items():
        fr, st = _load_split(data, pr)
        splits[k] = (fr, patch_fractions(pusht_geometries(st)))

    def dev(fn):
        return lambda x: fn(x.to(a.device))

    native = dev(lambda x: encode_visual(dwm.wm, x[:, None])[:, 0])
    mapped, own, map_meta = {}, {}, {}
    for d in a.donors:
        enc = cached_encoder(d, a.device)
        for m in a.maps:
            lm, meta = get_map("pusht", d, a.layer, m)
            map_meta[f"{d}/{m}"] = meta
            mapped[f"{d}/{m}"] = dev(SwappedEncoder(enc, lm, layer=a.layer))
        own[d] = dev(lambda x, enc=enc: enc.encode(to_uint8_frames(x), [a.layer])[a.layer].tokens)

    out = make_run_dir(
        {**job, "git_sha": git_sha()},
        run_id=a.run_id or f"pusht_s{a.seed}_{time.strftime('%Y%m%d-%H%M%S')}",
    )
    res = run(native, mapped, own, splits, seed=a.seed)
    res.update(map_meta=map_meta, seconds=time.time() - t0)
    write_metrics(out, res)
    for r in res["rows"]:
        ret = (
            f"  retention {r['retention']:.2f} [{r['retention_lo']:.2f}, {r['retention_hi']:.2f}]"
            if "retention" in r
            else ""
        )
        print(
            f"{r['config']:30s} mIoU {r['miou']:.3f} (agent {r['iou_agent']:.3f}, "
            f"block {r['iou_block']:.3f}){ret}"
        )
    print(json.dumps({"out": str(out), "n_test": res["n_test"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
