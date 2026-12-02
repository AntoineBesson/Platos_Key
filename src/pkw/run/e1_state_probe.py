"""E1 side test: does a map into DINOv2 space keep the scene's exact *state*? (PushT pose)

    uv run python -m pkw.run.e1_state_probe --ckpt-base $CKPT --data-dir $DATA \
        --donors dinov3 siglip2 --maps procrustes ridge random_orthogonal [--device cuda]

The segmentation probe (e1_probe) showed that a rotation keeps most of what a linear class
readout needs, while planning on PushT fails with the same map type. One explanation: planning
needs the exact pose of the agent and the T (PushT success is ||agent xy, block xy|| < 20 and
block angle < 20 degrees), and the map loses it. This test reads the pose directly.

Protocol (rule 4):
- Frames come from DINO-WM's own PushT trajectories (``DinoWMTrajectories``), on the frames the
  world model sees (224 px, 14 x 14 grid). fit and val frames come from disjoint episodes of the
  train part; test frames from the held-out part, run once.
- Targets: agent xy, block xy, cos and sin of the block angle (``pose_targets``).
- Probe: linear ridge on the flattened patch tokens of DINOv2 (196 x 384), standardized targets,
  ridge strength chosen on val. The *same* probe then reads the mapped donor tokens.
- Reported per (donor, map): position error (the eval_state norm over agent and block xy),
  angle error in degrees, and the fraction of test frames inside PushT's success tolerance;
  retention = mapped in-tolerance fraction / native, with a bootstrap interval over frames.
  Upper bound: a probe trained on the donor's own tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from pkw.run.common import git_sha, guard_test_once, job_key, make_run_dir, write_metrics

POS_TOL = 20.0  # PushT eval_state: ||(agent xy, block xy) - goal|| < 20
ANGLE_TOL_DEG = 20.0  # and |block angle - goal| < pi / 9


def pose_targets(state: Tensor) -> Tensor:
    """PushT state [N, >=5] (agent x, y, block x, y, angle, ...) -> [N, 6] with cos, sin angle."""
    a = state[:, 4]
    return torch.cat([state[:, :4], torch.cos(a)[:, None], torch.sin(a)[:, None]], 1).float()


class RidgeProbe:
    """Linear ridge Y ~ X W + b, solved in the dual (N << F). Targets standardized."""

    def __init__(self, lam: float):
        self.lam = lam

    def fit(self, X: Tensor, Y: Tensor) -> RidgeProbe:
        X, Y = X.double(), Y.double()
        self.mx, self.my = X.mean(0), Y.mean(0)
        self.sy = Y.std(0).clamp_min(1e-8)
        Xc, Yc = X - self.mx, (Y - self.my) / self.sy
        K = Xc @ Xc.T
        scale = K.diagonal().mean()  # lam is relative to the mean squared feature norm
        a = torch.linalg.solve(K + self.lam * scale * torch.eye(len(K), dtype=K.dtype), Yc)
        self.W = Xc.T @ a
        return self

    def predict(self, X: Tensor) -> Tensor:
        return (((X.double() - self.mx) @ self.W) * self.sy + self.my).float()


def select_probe(
    Xf: Tensor, Yf: Tensor, Xv: Tensor, Yv: Tensor, lams: Sequence[float]
) -> tuple[RidgeProbe, dict]:
    """Ridge strength by val MSE on standardized targets."""
    scores, best = {}, None
    sy = Yf.std(0).clamp_min(1e-8)
    for lam in lams:
        p = RidgeProbe(lam).fit(Xf, Yf)
        scores[lam] = float((((p.predict(Xv) - Yv) / sy) ** 2).mean())
        if best is None or scores[lam] < scores[best.lam]:
            best = p
    return best, {"lam": best.lam, "val_mse_by_lam": scores}


def pose_errors(pred: Tensor, true: Tensor) -> dict[str, Tensor]:
    """Per frame: position error (norm over agent and block xy), angle error in degrees, ok."""
    pos = (pred[:, :4] - true[:, :4]).norm(dim=1)
    ang_p = torch.atan2(pred[:, 5], pred[:, 4])
    ang_t = torch.atan2(true[:, 5], true[:, 4])
    d = (ang_p - ang_t).abs() % (2 * math.pi)
    ang = torch.rad2deg(torch.minimum(d, 2 * math.pi - d))
    return {"pos": pos, "angle_deg": ang, "ok": ((pos < POS_TOL) & (ang < ANGLE_TOL_DEG)).float()}


def ratio_ci(num: Tensor, den: Tensor, n_boot: int = 2000, seed: int = 0) -> tuple[float, ...]:
    """mean(num) / mean(den) over paired frames, 95% percentile bootstrap."""
    g = torch.Generator().manual_seed(seed)
    n = len(num)
    idx = torch.randint(0, n, (n_boot, n), generator=g)
    r = num[idx].mean(1) / den[idx].mean(1).clamp_min(1e-12)
    point = float(num.mean() / den.mean().clamp_min(1e-12))
    return point, float(r.quantile(0.025)), float(r.quantile(0.975))


def split_episodes(n: int, frac_val: float, seed: int) -> tuple[list[int], list[int]]:
    ids = list(range(n))
    random.Random(seed).shuffle(ids)
    k = max(1, int(round(n * frac_val)))
    return sorted(ids[k:]), sorted(ids[:k])


def sample_frames(seq_lengths: list[int], episodes: list[int], n: int, seed: int):
    """n (episode, t) pairs drawn uniformly over the frames of the given episodes."""
    rng = random.Random(seed)
    pool = [(e, t) for e in episodes for t in range(seq_lengths[e])]
    return sorted(rng.sample(pool, min(n, len(pool))))


Featurizer = Callable[[Tensor], Tensor]  # normalized frames [B, 3, H, W] -> tokens [B, N, D]


@torch.no_grad()
def featurize(fn: Featurizer, frames: Tensor, batch: int = 64) -> Tensor:
    out = [fn(frames[i : i + batch]).flatten(1).float().cpu() for i in range(0, len(frames), batch)]
    return torch.cat(out)


def run(
    native: Featurizer,
    mapped: dict[str, Featurizer],
    own: dict[str, Featurizer],
    splits: dict[str, tuple[Tensor, Tensor]],
    lams: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    seed: int = 0,
    mapped_own: bool = False,
) -> dict:
    """splits: {"fit"|"val"|"test": (frames [N, 3, H, W] normalized, state [N, >=5])}.
    mapped_own: also train a readout on each map's output (is the pose still in the mapped
    tokens, only not where the DINOv2 readout looks?)."""
    (ff, sf), (fv, sv), (ft, st) = splits["fit"], splits["val"], splits["test"]
    Yf, Yv, Yt = pose_targets(sf), pose_targets(sv), pose_targets(st)
    Nf, Nv, Nt = (featurize(native, x) for x in (ff, fv, ft))
    probe, info = select_probe(Nf, Yf, Nv, Yv, lams)
    nat = pose_errors(probe.predict(Nt), Yt)

    def row(config: str, e: dict, extra: dict | None = None) -> dict:
        r = {
            "config": config,
            "pos_err_median": float(e["pos"].median()),
            "angle_err_median_deg": float(e["angle_deg"].median()),
            "in_tolerance": float(e["ok"].mean()),
            "n_test": len(e["ok"]),
        }
        if config != "native":
            ret = ratio_ci(e["ok"], nat["ok"], seed=seed)
            r.update(retention=ret[0], retention_lo=ret[1], retention_hi=ret[2])
        return {**r, **(extra or {})}

    rows = [row("native", nat, {"probe": info})]
    for name, fn in mapped.items():
        Mt = featurize(fn, ft)
        rows.append(row(name, pose_errors(probe.predict(Mt), Yt)))
        if mapped_own:
            p, inf = select_probe(featurize(fn, ff), Yf, featurize(fn, fv), Yv, lams)
            rows.append(
                row(f"{name}/retrained_probe", pose_errors(p.predict(Mt), Yt), {"probe": inf})
            )
    for name, fn in own.items():
        Of, Ov, Ot = (featurize(fn, x) for x in (ff, fv, ft))
        p, inf = select_probe(Of, Yf, Ov, Yv, lams)
        rows.append(row(f"{name}/own_probe", pose_errors(p.predict(Ot), Yt), {"probe": inf}))
    return {"rows": rows, "n_fit": len(ff), "n_val": len(fv), "n_test": len(ft)}


def _load_split(data, pairs) -> tuple[Tensor, Tensor]:
    fr, st = [], []
    for e, t in pairs:
        obs, _act, state, _info = data.base.get_frames(data.indices[e], [t])
        fr.append(obs["visual"][0].float())
        st.append(state[0].float())
    return torch.stack(fr), torch.stack(st)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt-base", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--task", default="pusht", choices=["pusht"])
    p.add_argument("--donors", nargs="+", default=["dinov3", "siglip2"])
    p.add_argument("--maps", nargs="+", default=["procrustes", "ridge", "random_orthogonal"])
    p.add_argument("--layer", type=int, default=-1)
    p.add_argument("--n-fit", type=int, default=3000)
    p.add_argument("--n-val", type=int, default=600)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--run-id", default=None)
    p.add_argument("--force", action="store_true", help="replace an existing test run")
    p.add_argument(
        "--mapped-own", action="store_true", help="also train a readout on each map's output"
    )
    a = p.parse_args(argv)

    job = {
        "exp": "e1_state_probe",
        "task": a.task,
        "donors": a.donors,
        "maps": a.maps,
        "layer": a.layer,
        "n_fit": a.n_fit,
        "n_val": a.n_val,
        "n_test": a.n_test,
        "seed": a.seed,
    }
    if a.mapped_own:  # only when set, so the key of the first run (without it) is unchanged
        job["mapped_own"] = True
    job["key"] = job_key(job)
    guard_test_once(job, force=a.force)

    from pathlib import Path

    from pkw.run.common import TASKS, cached_encoder
    from pkw.run.data import DinoWMTrajectories
    from pkw.run.e1_rollout import encode_visual
    from pkw.run.maps import get_map
    from pkw.wm.adapter import DinoWM, SwappedEncoder, to_uint8_frames

    ck = Path(a.ckpt_base) / "outputs" / TASKS[a.task][0]
    dwm = DinoWM.load(ck, device=a.device)
    train = DinoWMTrajectories(ck, a.data_dir, "train")
    test = DinoWMTrajectories(ck, a.data_dir, "valid")
    fit_eps, val_eps = split_episodes(len(train), 0.15, a.seed)
    splits = {
        "fit": _load_split(train, sample_frames(train.seq_lengths, fit_eps, a.n_fit, a.seed)),
        "val": _load_split(train, sample_frames(train.seq_lengths, val_eps, a.n_val, a.seed + 1)),
        "test": _load_split(
            test, sample_frames(test.seq_lengths, list(range(len(test))), a.n_test, a.seed + 2)
        ),
    }

    def dev(fn):
        return lambda x: fn(x.to(a.device))

    native = dev(lambda x: encode_visual(dwm.wm, x[:, None])[:, 0])
    mapped, own, map_meta = {}, {}, {}
    for d in a.donors:
        enc = cached_encoder(d, a.device)
        for m in a.maps:
            lm, meta = get_map(a.task, d, a.layer, m)
            map_meta[f"{d}/{m}"] = meta
            mapped[f"{d}/{m}"] = dev(SwappedEncoder(enc, lm, layer=a.layer))
        own[d] = dev(lambda x, enc=enc: enc.encode(to_uint8_frames(x), [a.layer])[a.layer].tokens)

    out = make_run_dir(
        {**job, "git_sha": git_sha()},
        run_id=a.run_id or (f"{a.task}_s{a.seed}_{time.strftime('%Y%m%d-%H%M%S')}"),
    )
    res = run(native, mapped, own, splits, seed=a.seed, mapped_own=a.mapped_own)
    res["map_meta"] = map_meta
    write_metrics(out, res)
    for r in res["rows"]:
        ret = (
            f"  retention {r['retention']:.2f} [{r['retention_lo']:.2f}, {r['retention_hi']:.2f}]"
            if "retention" in r
            else ""
        )
        print(
            f"{r['config']:30s} pos {r['pos_err_median']:6.1f}  angle "
            f"{r['angle_err_median_deg']:5.1f} deg  in tol {r['in_tolerance']:.3f}{ret}"
        )
    print(json.dumps({"out": str(out), "n_test": res["n_test"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
