"""E1 run 1: open-loop rollouts from a swapped start on held-out trajectories (RQ3).

    uv run python -m pkw.run.e1_rollout --task pusht --donor dinov3 --map procrustes \
        --ckpt-base $CKPT --data-dir $DATASET_DIR [--layer -1] [--n-windows 200] [--horizon 10]

For each window (one per held-out trajectory, start drawn with the seed), the world model gets
``num_hist`` history frames, either natively encoded or encoded by the donor and mapped, and the
true actions. It predicts ``horizon`` steps (each ``frameskip`` env steps). Targets are the native
encodings of the true future frames. Written to ``results/e1_rollout/{run_id}/metrics.json``:

- ``swapped`` and ``native``: token cosine and MSE to the target per horizon k = 1..H, with the
  per-window values for bootstrapping (``pkw.metrics.rollout_errors``);
- ``swap_vs_native``: the same errors between the two predictions;
- ``start``: map error on the history frames (relative residual, cosine);
- ``ranking``: ``pkw.metrics.action_ranking`` of K candidate action sequences per window, scored
  by latent goal cost (visual MSE of the last prediction to the goal frame's latent, each side
  with its own encoder, as the planner does), swapped vs native. Candidate 0 is the true action
  sequence, the others add Gaussian noise of growing scale to the actions that shape the future.

Added 15 Dec 2026 (S6 review, control (g); job field ``metrics: v2`` marks the runs that have
them, so they do not collide with the earlier keys):

- ``swapped_mapped_target`` and ``mse_ratio_mapped_by_horizon``: the swapped prediction against
  the *mapped* encoding of the true future, f(E_s(o_k)), the target the planner actually compares
  with, and its paired MSE ratio to the native prediction's error (rho tilde of the paper);
- ``ranking_full`` and ``ranking_proprio``: the ranking under DINO-WM's full planning cost
  (visual + alpha * proprio, alpha from the task's plan config) and under the proprio term alone,
  next to ``ranking`` (visual term only).

Held-out = DINO-WM's own validation trajectories (test in our splits). Maps come from
``pkw.run.maps.get_map`` (fit split, hyperparameters on val).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from einops import rearrange
from torch import Tensor

from pkw.metrics import action_ranking, bootstrap_ci, rollout_errors
from pkw.run.common import (
    TASKS,
    cached_encoder,
    guard_test_once,
    job_key,
    make_run_dir,
    write_metrics,
)
from pkw.wm.adapter import _FixedTokens, swap_encoder


@dataclass
class Window:
    traj: int
    t0: int  # time of the last history frame


def window_times(w: Window, num_hist: int, frameskip: int, horizon: int):
    """History frame times, future frame times, and the action start times.

    Actions: one per history frame and one per future step but the last, each the concatenation
    of ``frameskip`` env actions starting at that time (DINO-WM's ``concat`` processing).
    """
    hist = [w.t0 - (num_hist - 1 - i) * frameskip for i in range(num_hist)]
    fut = [w.t0 + k * frameskip for k in range(1, horizon + 1)]
    act = hist + fut[:-1]
    return hist, fut, act


def sample_windows(
    seq_lengths: list[int], n: int, num_hist: int, frameskip: int, horizon: int, seed: int
) -> list[Window]:
    """One window per trajectory (cycling if n > number of trajectories), seeded start time."""
    lo = (num_hist - 1) * frameskip
    ok = [i for i, T in enumerate(seq_lengths) if T - 1 - horizon * frameskip >= lo]
    if not ok:
        raise ValueError(f"no trajectory is long enough for horizon {horizon}")
    rng = random.Random(seed)
    order = ok[:]
    rng.shuffle(order)
    out = []
    for j in range(n):
        i = order[j % len(order)]
        hi = seq_lengths[i] - 1 - horizon * frameskip
        out.append(Window(i, rng.randint(lo, hi)))
    return out


def max_horizon(seq_lengths: list[int], num_hist: int, frameskip: int) -> int:
    lo = (num_hist - 1) * frameskip
    return max((T - 1 - lo) // frameskip for T in seq_lengths)


def build_batch(data, windows: list[Window], num_hist: int, frameskip: int, horizon: int) -> dict:
    """Stack windows: visual_hist [B, n, 3, h, w], proprio_hist [B, n, P],
    acts [B, n + H - 1, frameskip * a], visual_future [B, H, 3, h, w]."""
    vh, ph, vf, pf, acts = [], [], [], [], []
    for w in windows:
        hist, fut, act_t = window_times(w, num_hist, frameskip, horizon)
        d = data.get(w.traj, hist + fut)
        vh.append(d["visual"][:num_hist])
        vf.append(d["visual"][num_hist:])
        ph.append(d["proprio"][:num_hist])
        pf.append(d["proprio"][num_hist:])
        a = data.all_actions(w.traj)
        acts.append(torch.stack([a[t : t + frameskip].reshape(-1) for t in act_t]).float())
    return {
        "visual_hist": torch.stack(vh),
        "proprio_hist": torch.stack(ph),
        "acts": torch.stack(acts),
        "visual_future": torch.stack(vf),
        "proprio_future": torch.stack(pf),
    }


@torch.no_grad()
def encode_visual(wm, x: Tensor, encoder=None) -> Tensor:
    """[B, T, 3, h, w] normalized -> [B, T, N, D] with the native path or a swapped encoder."""
    b = x.shape[0]
    flat = rearrange(x, "b t ... -> (b t) ...")
    z = encoder(flat) if encoder is not None else wm.encoder(wm.encoder_transform(flat))
    return rearrange(z, "(b t) p d -> b t p d", b=b)


# Weight of the proprio term in DINO-WM's planning objective (conf/plan_*.yaml ``alpha``).
PLAN_ALPHA = {"pusht": 1.0, "wall": 1.0, "point_maze": 0.0}


@torch.no_grad()
def rollout_from_tokens(
    wm, z_hist: Tensor, proprio_hist: Tensor, acts: Tensor, with_proprio: bool = False
):
    """VWorldModel.rollout from given history tokens. Returns predicted visual latents
    [B, H, N, D] for the H = acts.shape[1] - n + 1 future steps (and the predicted proprio
    embeddings [B, H, P] if ``with_proprio``)."""
    b, n = z_hist.shape[:2]
    fixed = _FixedTokens(rearrange(z_hist, "b t p d -> (b t) p d"))
    obs0 = {"visual": torch.zeros(b, n, 3, 1, 1, device=z_hist.device), "proprio": proprio_hist}
    with swap_encoder(wm, fixed):
        z_obses, _ = wm.rollout(obs0, acts)
    if with_proprio:
        return z_obses["visual"][:, n:], z_obses["proprio"][:, n:]
    return z_obses["visual"][:, n:]


def candidate_actions(
    acts: Tensor, n_hist: int, k: int, sigmas: Tensor, gen: torch.Generator
) -> Tensor:
    """[B, L, A] -> [B, K, L, A]: candidate 0 is the truth, candidate j adds sigma_j noise to
    the actions from the last history frame on (those shape the predicted future)."""
    b, L, A = acts.shape
    c = acts[:, None].repeat(1, k, 1, 1)
    noise = torch.randn(b, k - 1, L - n_hist + 1, A, generator=gen).to(acts)
    c[:, 1:, n_hist - 1 :] += sigmas[: k - 1].to(acts)[None, :, None, None] * noise
    return c


@torch.no_grad()
def compare_batch(
    wm, swapped, batch: dict, n_candidates: int = 16, gen=None, device="cpu", alpha: float = 1.0
) -> dict:
    """Native vs swapped rollouts and candidate costs for one batch of windows."""
    gen = gen or torch.Generator().manual_seed(0)
    vh = batch["visual_hist"].to(device)
    ph = batch["proprio_hist"].to(device)
    acts = batch["acts"].to(device)
    vf = batch["visual_future"].to(device)
    n = vh.shape[1]
    zn_hist = encode_visual(wm, vh)
    zs_hist = encode_visual(wm, vh, swapped)
    target = encode_visual(wm, vf)  # native latents of the true future frames
    target_m = encode_visual(wm, vf, swapped)  # mapped latents: what the planner compares with
    goal_sw = target_m[:, -1]
    pred_n = rollout_from_tokens(wm, zn_hist, ph, acts)
    pred_s = rollout_from_tokens(wm, zs_hist, ph, acts)
    out = {
        "pred_native": pred_n,
        "pred_swapped": pred_s,
        "target": target,
        "target_mapped": target_m,
        "z_hist_native": zn_hist,
        "z_hist_swapped": zs_hist,
    }
    if n_candidates > 1:
        b = vh.shape[0]
        sig = torch.linspace(0.1, 2.0, n_candidates - 1)
        cand = candidate_actions(acts.cpu(), n, n_candidates, sig, gen).to(device)
        flat = rearrange(cand, "b k l a -> (b k) l a")

        def rep(x):
            return x.repeat_interleave(n_candidates, 0)

        fn, qn = rollout_from_tokens(wm, rep(zn_hist), rep(ph), flat, with_proprio=True)
        fs, qs = rollout_from_tokens(wm, rep(zs_hist), rep(ph), flat, with_proprio=True)
        fn, fs, qn, qs = fn[:, -1], fs[:, -1], qn[:, -1], qs[:, -1]
        gn, gs = rep(target[:, -1]), rep(goal_sw)
        # Goal proprio as the planner embeds it (the same on both sides: no image involved).
        gq = rep(wm.encode_proprio(batch["proprio_future"][:, -1:].to(device))[:, 0])

        def mse(a, g):
            return ((a.double() - g.double()) ** 2).reshape(b * n_candidates, -1).mean(1)

        def shaped(x):
            return x.reshape(b, n_candidates).cpu()

        cn, cs = mse(fn, gn), mse(fs, gs)
        pn, ps = mse(qn, gq), mse(qs, gq)
        out["cost_native"], out["cost_swapped"] = shaped(cn), shaped(cs)
        out["cost_proprio_native"], out["cost_proprio_swapped"] = shaped(pn), shaped(ps)
        out["cost_full_native"] = shaped(cn + alpha * pn)
        out["cost_full_swapped"] = shaped(cs + alpha * ps)
    return out


def _steps(x: Tensor) -> list[Tensor]:
    return [x[:, k].cpu() for k in range(x.shape[1])]


def summarize(parts: list[dict]) -> dict:
    """Merge per-batch outputs into the metrics of one run."""
    cat = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    pn, ps, tg = cat["pred_native"], cat["pred_swapped"], cat["target"]
    tm = cat.get("target_mapped")
    sw = rollout_errors(_steps(ps), _steps(tg))
    nat = rollout_errors(_steps(pn), _steps(tg))
    div = rollout_errors(_steps(ps), _steps(pn))
    zn, zs = cat["z_hist_native"].double(), cat["z_hist_swapped"].double()
    start = {
        "rel_residual": float(
            (zs - zn).norm() / (zn - zn.reshape(-1, zn.shape[-1]).mean(0)).norm()
        ),
        "cos": float(torch.nn.functional.cosine_similarity(zs, zn, dim=-1).mean()),
    }
    # Paired per-window MSE ratio at each horizon: H3 asks whether it grows with k.
    ratio = []
    for k in range(len(sw["horizon"])):
        r = torch.tensor(sw["mse_per_sample"][k]) / torch.tensor(nat["mse_per_sample"][k])
        ci = bootstrap_ci(r)
        ratio.append({"horizon": k + 1, "mse_ratio": ci["mean"], "ci95": [ci["lo"], ci["hi"]]})
    m = {
        "n_windows": int(pn.shape[0]),
        "swapped": sw,
        "native": nat,
        "swap_vs_native": div,
        "start": start,
        "mse_ratio_by_horizon": ratio,
    }
    if tm is not None:
        swm = rollout_errors(_steps(ps), _steps(tm))
        m["swapped_mapped_target"] = swm
        ratio_m = []
        for k in range(len(swm["horizon"])):
            r = torch.tensor(swm["mse_per_sample"][k]) / torch.tensor(nat["mse_per_sample"][k])
            ci = bootstrap_ci(r)
            ratio_m.append(
                {"horizon": k + 1, "mse_ratio": ci["mean"], "ci95": [ci["lo"], ci["hi"]]}
            )
        m["mse_ratio_mapped_by_horizon"] = ratio_m
    for name, d in (("swapped", sw), ("native", nat)):
        m[f"{name}_cos_ci95"] = [bootstrap_ci(torch.tensor(v)) for v in d["cos_per_sample"]]
    if "cost_native" in cat:
        m["ranking"] = action_ranking(cat["cost_swapped"], cat["cost_native"])
        # Does each latent still prefer the true actions? (candidate 0)
        for name in ("native", "swapped"):
            c = cat[f"cost_{name}"]
            m["ranking"][f"true_is_best_{name}"] = float((c.argmin(1) == 0).double().mean())
    for term in ("full", "proprio"):
        if f"cost_{term}_native" not in cat:
            continue
        r = action_ranking(cat[f"cost_{term}_swapped"], cat[f"cost_{term}_native"])
        for name in ("native", "swapped"):
            c = cat[f"cost_{term}_{name}"]
            r[f"true_is_best_{name}"] = float((c.argmin(1) == 0).double().mean())
        m[f"ranking_{term}"] = r
    return m


def run(job: dict, wm, swapped, data, out: Path, device: str = "cpu", batch_size: int = 8) -> dict:
    """Core loop, independent of how the world model, encoder and data were built."""
    nh, fs = int(job["num_hist"]), int(job["frameskip"])
    lengths = data.seq_lengths
    H = min(int(job["horizon"]), max_horizon(lengths, nh, fs))
    wins = sample_windows(lengths, int(job["n_windows"]), nh, fs, H, int(job["seed"]))
    gen = torch.Generator().manual_seed(int(job["seed"]))
    t0 = time.time()
    parts = []
    for i in range(0, len(wins), batch_size):
        b = build_batch(data, wins[i : i + batch_size], nh, fs, H)
        r = compare_batch(
            wm,
            swapped,
            b,
            int(job.get("n_candidates", 16)),
            gen,
            device,
            alpha=PLAN_ALPHA.get(job.get("task"), 1.0),
        )
        parts.append({k: v.cpu() for k, v in r.items()})
    m = summarize(parts)
    m.update(
        {
            "horizon": H,
            "horizon_requested": int(job["horizon"]),
            "n_trajectories": len({w.traj for w in wins}),
            "seconds": time.time() - t0,
            "windows": [[w.traj, w.t0] for w in wins],
            "seed": int(job["seed"]),
            "key": job.get("key"),
        }
    )
    write_metrics(out, m)
    return m


_LOADED: dict = {}


def _load_task(model: str, ckpt_base, data_dir, device):
    """World model and held-out trajectories, kept across jobs of one array task."""
    k = ("task", model, str(ckpt_base), str(data_dir), device)
    if k not in _LOADED:
        from pkw.run.data import DinoWMTrajectories
        from pkw.wm.adapter import DinoWM

        ck = Path(ckpt_base) / "outputs" / model
        _LOADED[k] = (DinoWM.load(ck, device=device), DinoWMTrajectories(ck, data_dir, "valid"))
    return _LOADED[k]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--donor", required=True)
    p.add_argument("--layer", type=int, default=-1)
    p.add_argument("--map", required=True)
    p.add_argument("--ckpt-base", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--n-windows", type=int, default=200)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--n-candidates", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument(
        "--metrics",
        default=None,
        help="v2: the runs with mapped targets and full-cost ranking (keys apart from v1)",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--run-id", default=None)
    p.add_argument("--force", action="store_true", help="replace an existing test run")
    a = p.parse_args(argv)

    model = TASKS[a.task][0]
    job = {
        "exp": "e1_rollout",
        "task": a.task,
        "donor": a.donor,
        "layer": a.layer,
        "map": a.map,
        "n_windows": a.n_windows,
        "horizon": a.horizon,
        "n_candidates": a.n_candidates,
        "seed": a.seed,
    }
    if a.metrics:
        job["metrics"] = a.metrics
    job["key"] = job_key(job)
    guard_test_once(job, force=a.force)  # before loading anything
    from pkw.run.maps import get_map
    from pkw.wm.adapter import SwappedEncoder

    dwm, data = _load_task(model, a.ckpt_base, a.data_dir, a.device)
    job.update(num_hist=dwm.num_hist, frameskip=dwm.frameskip)  # read from the checkpoint
    m, meta = get_map(a.task, a.donor, a.layer, a.map)
    sw = SwappedEncoder(cached_encoder(a.donor, a.device), m, layer=a.layer)
    out = make_run_dir({**job, "map_meta": meta}, run_id=a.run_id)
    res = run(job, dwm.wm, sw, data, out, a.device, a.batch_size)
    print(
        json.dumps(
            {k: res[k] for k in ("n_windows", "horizon", "start", "mse_ratio_by_horizon")}, indent=2
        )
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
