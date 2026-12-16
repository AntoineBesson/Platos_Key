"""E3: intuitive physics through a map (paper 4.6). V-JEPA 2 is the recipient; image donors are
mapped into its encoder space and scored by its frozen predictor's surprise on IntPhys.

    uv run python -m pkw.run.e3_intphys --intphys-root $INTPHYS/dev \
        --donors dinov3 siglip2 dinov2 --maps procrustes ridge random_orthogonal \
        shuffled_procrustes [--device cuda] [--max-sets 4 for a smoke run]

Protocol (after Garrido et al., arXiv 2502.11831; rule 4):

- Data: the IntPhys *dev* set (blocks O1 object permanence, O2 shape constancy, O3
  spatio-temporal continuity), the only labelled part (test labels sit on an evaluation server).
  Each matched set holds 4 movies, 2 possible and 2 impossible. Sets are split by a seeded
  shuffle into a val half and a test half, per block. Labels are read from each movie's
  ``status.json`` (any ``is_possible`` key); movies are folders with a ``scene/`` folder of
  frames (``IntPhysDev``).
- Clips: frames every ``frame_step`` (2: 7.5 fps for IntPhys' 15 fps; window 32 frames), chosen
  by ``--calibrate`` on 10 val-half sets per block (16 Dec 2026: native 0.708 [0.592, 0.808]
  with context 4 and max, against 0.571 for step 3, window 16), resized to 256 px (V-JEPA 2's
  crop; 16 x 16 tokens per 2-frame tubelet). A window of
  ``window`` frames slides by ``stride`` frames; its first ``context`` frames are the context.
- Surprise of a window: mean L1 distance between the predictor's output for the target tubelets
  and the target tokens. The context is encoded from the context frames only (no look-ahead);
  the target tokens come from the encoder on the whole window. A movie's surprise is the max (or
  mean) over its windows. Pairwise accuracy: over every (possible, impossible) pair of a matched
  set, the share where the impossible movie is more surprising; intervals by bootstrap over sets.
- Configs: ``native`` (V-JEPA 2 encoder), ``static`` (V-JEPA 2 on static tubelets, each pair of
  frames replaced by its first frame twice: the ceiling for an image donor, which sees one frame
  per tubelet), and ``{donor}/{map}``: the donor encodes each frame at 256 px on the 16 x 16 grid,
  each tubelet token is the donor token of its first frame (or the mean of its two frames), and
  the map sends it to V-JEPA 2's encoder space. Context and targets both go through the map.
- Choices on the val half only: ``context`` and the aggregation (max or mean) by native
  accuracy; the tubelet pairing (first or mean) by the ridge map's token residual. Maps are fitted
  on movies of the val half (frames only, labels unused), their hyperparameters chosen on other
  val-half sets by token residual. The test half is scored once per config.
- Retention: (acc_swap - 0.5) / (acc_native - 0.5), only on blocks where the native interval
  excludes 0.5; the plain difference is reported next to it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from pkw.run.common import git_sha, guard_test_once, job_key, make_run_dir, write_metrics

log = logging.getLogger("pkw.run.e3_intphys")
BLOCKS = ("O1", "O2", "O3")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# -- data ------------------------------------------------------------------------------------


@dataclass
class Movie:
    block: str
    set_id: str
    path: Path
    possible: bool


def _find_flag(obj) -> bool | None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "is_possible":
                return bool(v)
            r = _find_flag(v)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_flag(v)
            if r is not None:
                return r
    return None


class IntPhysDev:
    """IntPhys dev set: ``{root}/{O1,O2,O3}/{set}/{movie}/scene/*.png`` with
    ``{movie}/status.json`` holding ``is_possible``."""

    def __init__(self, root: str | Path, blocks=BLOCKS):
        self.root = Path(root)
        self.movies: list[Movie] = []
        for b in blocks:
            for scene in sorted((self.root / b).glob("*/*/scene")):
                mdir = scene.parent
                st = mdir / "status.json"
                if not st.exists():
                    raise FileNotFoundError(f"{st} missing: unexpected IntPhys layout")
                flag = _find_flag(json.loads(st.read_text()))
                if flag is None:
                    raise ValueError(f"{st} has no is_possible key")
                self.movies.append(Movie(b, f"{b}/{mdir.parent.name}", mdir, flag))
        if not self.movies:
            raise FileNotFoundError(f"no IntPhys movies under {self.root}")

    def sets(self) -> dict[str, list[Movie]]:
        out: dict[str, list[Movie]] = {}
        for m in self.movies:
            out.setdefault(m.set_id, []).append(m)
        return out

    @staticmethod
    def frames(movie: Movie, step: int = 1) -> Tensor:
        """uint8 [T, 3, H, W], every ``step``-th frame."""
        from torchvision.io import ImageReadMode, read_image

        files = sorted((movie.path / "scene").glob("*.png"))[::step]
        return torch.stack([read_image(str(f), ImageReadMode.RGB) for f in files])


def split_sets(set_ids: list[str], seed: int = 0) -> tuple[list[str], list[str]]:
    """(val, test) halves of the matched sets, per block, seeded."""
    val, test = [], []
    for b in sorted({s.split("/")[0] for s in set_ids}):
        ids = sorted(s for s in set_ids if s.startswith(b + "/"))
        random.Random(f"{seed}-{b}").shuffle(ids)
        h = len(ids) // 2
        val += ids[:h]
        test += ids[h:]
    return sorted(val), sorted(test)


# -- recipient -------------------------------------------------------------------------------


class VJEPARecipient:
    """V-JEPA 2 encoder and predictor (Hugging Face ``VJEPA2Model``) on token grids.

    Tokens are [B, T', G, G, D]: T' tubelets of 2 frames, G = size / patch."""

    def __init__(self, model, size: int = 256, device="cpu"):
        self.model = model.eval().to(device)
        self.device = torch.device(device)
        cfg = model.config
        self.size, self.patch = int(size), int(cfg.patch_size)
        self.tubelet = int(cfg.tubelet_size)
        self.grid = self.size // self.patch
        self.dim = int(cfg.hidden_size)

    @classmethod
    def load(cls, repo: str = "facebook/vjepa2-vitl-fpc64-256", device="cuda") -> VJEPARecipient:
        from transformers import VJEPA2Model

        return cls(VJEPA2Model.from_pretrained(repo), device=device)

    def preprocess(self, clip: Tensor) -> Tensor:
        """uint8 [B, T, 3, H, W] -> normalized float [B, T, 3, S, S] (square crop, resize)."""
        from pkw.encoders.base import standard_preprocess

        b, t = clip.shape[:2]
        x = standard_preprocess(
            clip.reshape(b * t, *clip.shape[2:]),
            (self.size, self.size),
            IMAGENET_MEAN,
            IMAGENET_STD,
        )
        return x.reshape(b, t, *x.shape[1:])

    @torch.no_grad()
    def encode(self, clip: Tensor) -> Tensor:
        x = self.preprocess(clip).to(self.device)
        z = self.model(pixel_values_videos=x, skip_predictor=True).last_hidden_state
        g = self.grid
        return z.reshape(x.shape[0], -1, g, g, z.shape[-1]).float()

    @torch.no_grad()
    def predict(self, ctx: Tensor, n_target: int) -> Tensor:
        """Predicted tokens of the ``n_target`` tubelets after the context ``ctx``."""
        b, c, g, _, d = ctx.shape
        per = g * g
        full = torch.cat([ctx, ctx.new_zeros(b, n_target, g, g, d)], 1).reshape(b, -1, d)
        n = full.shape[1]
        cm = torch.arange(c * per, device=self.device).unsqueeze(0).repeat(b, 1)
        tm = torch.arange(c * per, n, device=self.device).unsqueeze(0).repeat(b, 1)
        out = self.model.predictor(
            encoder_hidden_states=full.to(self.device), context_mask=[cm], target_mask=[tm]
        ).last_hidden_state
        return out.reshape(b, n_target, g, g, -1).float()


def static_clip(clip: Tensor, tubelet: int = 2) -> Tensor:
    """Each tubelet's frames replaced by its first frame ([..., T, 3, H, W])."""
    idx = torch.arange(clip.shape[-4]) // tubelet * tubelet
    return clip.index_select(-4, idx)


def tubelet_tokens(frame_tokens: Tensor, pairing: str, tubelet: int = 2) -> Tensor:
    """Per-frame donor tokens [T, G, G, D] -> per-tubelet [T // 2, G, G, D]."""
    t = frame_tokens.shape[0] // tubelet * tubelet
    x = frame_tokens[:t].reshape(t // tubelet, tubelet, *frame_tokens.shape[1:])
    if pairing == "first":
        return x[:, 0]
    if pairing == "mean":
        return x.mean(1)
    raise ValueError("pairing must be first or mean")


# -- surprise ---------------------------------------------------------------------------------


def window_starts(n_frames: int, window: int, stride: int) -> list[int]:
    if n_frames < window:
        return []
    return list(range(0, n_frames - window + 1, stride))


TokenSource = Callable[[Tensor, int], tuple[Tensor, Tensor]]
# (frames uint8 [T, 3, H, W] of the whole movie, context frames) -> (context tokens of every
# window [W, c, G, G, D], target tokens [W, n, G, G, D]) for the windows of window_starts.


def native_source(rec: VJEPARecipient, window: int, stride: int, static: bool = False):
    def fn(frames: Tensor, context: int):
        starts = window_starts(len(frames), window, stride)
        clips = torch.stack([frames[s : s + window] for s in starts])
        if static:
            clips = static_clip(clips, rec.tubelet)
        c = context // rec.tubelet
        ctx = torch.cat([rec.encode(clips[i : i + 4, :context]) for i in range(0, len(clips), 4)])
        full = torch.cat([rec.encode(clips[i : i + 4]) for i in range(0, len(clips), 4)])
        return ctx, full[:, c:]

    return fn


def donor_source(frame_tokens_fn, latent_map, window: int, stride: int, pairing: str, tubelet=2):
    """frame_tokens_fn(frames) -> donor tokens [T, G, G, ds]; mapped per tubelet."""

    def fn(frames: Tensor, context: int):
        tok = frame_tokens_fn(frames)
        out = []
        for s in window_starts(len(frames), window, stride):
            tb = tubelet_tokens(tok[s : s + window], pairing, tubelet)
            out.append(latent_map(tb.float()))
        z = torch.stack(out)
        c = context // tubelet
        return z[:, :c], z[:, c:]

    return fn


@torch.no_grad()
def movie_surprise(rec: VJEPARecipient, source: TokenSource, frames: Tensor, context: int):
    """Per-window surprise [W] of one movie."""
    ctx, tgt = source(frames, context)
    pred = torch.cat(
        [rec.predict(ctx[i : i + 4].to(rec.device), tgt.shape[1]) for i in range(0, len(ctx), 4)]
    )
    return (pred - target_norm(tgt).to(pred.device)).abs().mean(dim=(1, 2, 3, 4)).cpu()


def target_norm(tgt: Tensor) -> Tensor:
    """V-JEPA 2's training target: the target encoder's tokens after a parameter-free layer norm
    (``F.layer_norm(h, (h.size(-1),))`` in the official app/vjepa/train.py). The predictor is
    trained to output these, not the encoder's affine-normed tokens."""
    return torch.nn.functional.layer_norm(tgt.float(), (tgt.shape[-1],))


def pairwise_accuracy(scores: dict[str, list[tuple[bool, float]]]) -> Tensor:
    """{set id: [(possible, surprise)]} -> per-set accuracy over (possible, impossible) pairs."""
    acc = []
    for items in scores.values():
        pos = [s for p, s in items if p]
        imp = [s for p, s in items if not p]
        pairs = [(a, b) for a in pos for b in imp]
        if pairs:
            acc.append(sum(float(b > a) + 0.5 * float(b == a) for a, b in pairs) / len(pairs))
    return torch.tensor(acc, dtype=torch.float64)


def accuracy_ci(per_set: Tensor, n_boot: int = 2000, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    n = len(per_set)
    idx = torch.randint(0, n, (n_boot, n), generator=g)
    boot = per_set[idx].mean(1)
    return {
        "acc": float(per_set.mean()),
        "lo": float(boot.quantile(0.025)),
        "hi": float(boot.quantile(0.975)),
        "n_sets": n,
    }


def score_sets(rec, sources: dict, data_sets, set_ids, frame_step, context) -> dict:
    """{config: {set id: [(possible, per-window surprises)]}}, every movie decoded once and
    scored by every source (sources sharing a donor share its frame tokens through the cache
    of ``donor_frame_tokens``)."""
    out: dict[str, dict] = {k: {} for k in sources}
    for sid in set_ids:
        for mv in data_sets[sid]:
            frames = IntPhysDev.frames(mv, frame_step)
            for k, src in sources.items():
                s = movie_surprise(rec, src, frames, context)
                out[k].setdefault(sid, []).append((mv.possible, s))
    return out


def aggregate(scores: dict, agg: str) -> dict:
    """Per-window surprises -> one per movie (max or mean)."""
    return {
        sid: [(p, float(s.max() if agg == "max" else s.mean())) for p, s in items]
        for sid, items in scores.items()
    }


# -- maps -------------------------------------------------------------------------------------


@torch.no_grad()
def map_windows(rec, movies, frame_step, window, per_movie=4, seed=0) -> list[tuple]:
    """Non-overlapping windows of each movie with their V-JEPA 2 tokens, encoded once and
    shared by every donor and pairing: [(movie, start, tokens [T', G, G, D] fp16)]."""
    rng = random.Random(seed)
    out = []
    for mv in movies:
        fr = IntPhysDev.frames(mv, frame_step)
        starts = window_starts(len(fr), window, window)
        for s in sorted(rng.sample(starts, min(per_movie, len(starts)))):
            out.append((mv, s, rec.encode(fr[None, s : s + window])[0].half().cpu()))
    return out


@torch.no_grad()
def map_pairs(frame_tokens_fn, windows, frame_step, window, pairings, tubelet=2) -> dict:
    """{pairing: (donor tubelet tokens X [n, ds], V-JEPA tokens Y [n, D])}."""
    X = {p: [] for p in pairings}
    Y = []
    by_movie: dict = {}
    for mv, s, y in windows:
        by_movie.setdefault(id(mv), (mv, []))[1].append((s, y))
    for mv, items in by_movie.values():
        tok = frame_tokens_fn(IntPhysDev.frames(mv, frame_step))
        for s, y in items:
            Y.append(y.reshape(-1, y.shape[-1]))
            for p in pairings:
                x = tubelet_tokens(tok[s : s + window], p, tubelet)
                X[p].append(x.reshape(-1, x.shape[-1]).half())
    Yc = torch.cat(Y)
    return {p: (torch.cat(X[p]), Yc) for p in pairings}


def donor_frame_tokens(encoder, batch: int = 32):
    """frames -> donor tokens [T, G, G, D]; the last movie's tokens are kept, so the maps of
    one donor scoring the same movie encode it once."""
    last: dict = {}

    @torch.no_grad()
    def fn(frames: Tensor) -> Tensor:
        key = hashlib.sha1(frames.contiguous().numpy().tobytes()).hexdigest()
        if last.get("key") != key:
            last["key"] = key
            last["tok"] = torch.cat(
                [
                    encoder.encode(frames[i : i + batch], [-1])[-1].tokens.float().cpu()
                    for i in range(0, len(frames), batch)
                ]
            )
        return last["tok"]

    return fn


def retention(sw: dict, nat: dict) -> float | None:
    if nat["lo"] <= 0.5 <= nat["hi"]:
        return None
    return (sw["acc"] - 0.5) / (nat["acc"] - 0.5)


def run(
    rec: VJEPARecipient,
    donors: dict,
    maps: list[str],
    data: IntPhysDev,
    out: Path,
    frame_step: int = 2,
    window: int = 32,
    stride: int = 4,
    contexts=(4, 8),
    aggs=("max", "mean"),
    pairings=("first", "mean"),
    seed: int = 0,
    max_sets: int | None = None,
) -> dict:
    from pkw.run.maps import fit_map, val_geometry

    t0 = time.time()
    sets = data.sets()
    val_ids, test_ids = split_sets(list(sets), seed)
    if max_sets:
        val_ids, test_ids = val_ids[:max_sets], test_ids[:max_sets]
    # val half: 3/4 of its sets fit the maps, 1/4 choose their hyperparameters
    rng = random.Random(seed)
    vshuf = val_ids[:]
    rng.shuffle(vshuf)
    k = max(1, len(vshuf) // 4)
    map_val_sets, map_fit_sets = vshuf[:k], vshuf[k:] or vshuf[:k]

    # 1. protocol choices on the val half, native recipient
    nat_val = {}
    for c in contexts:
        sc = score_sets(
            rec, {"native": native_source(rec, window, stride)}, sets, val_ids, frame_step, c
        )["native"]
        for agg in aggs:
            acc = pairwise_accuracy(aggregate(sc, agg))
            nat_val[(c, agg)] = float(acc.mean()) if len(acc) else 0.0
    context, agg = max(nat_val, key=nat_val.get)

    # 2. maps, fitted on val-half movies; pairing by ridge token residual on other val sets
    fit_win = map_windows(
        rec, [m for s_ in map_fit_sets for m in sets[s_]], frame_step, window, seed=seed
    )
    val_win = map_windows(
        rec, [m for s_ in map_val_sets for m in sets[s_]], frame_step, window, seed=seed + 1
    )
    tpf = rec.grid * rec.grid
    fitted, pairing_scores = {}, {}
    for name, enc in donors.items():
        fn = donor_frame_tokens(enc)
        tr = map_pairs(fn, fit_win, frame_step, window, pairings, rec.tubelet)
        va = map_pairs(fn, val_win, frame_step, window, pairings, rec.tubelet)
        best = None
        for pairing in pairings:
            (X, Y), (Xv, Yv) = tr[pairing], va[pairing]
            ridge, _ = fit_map("ridge", X, Y, Xv, Yv, tpf, seed=seed)
            r = val_geometry(ridge, Xv, Yv, len(Xv) // tpf)["val_residual"]
            pairing_scores[f"{name}/{pairing}"] = r
            if best is None or r < best[0]:
                best = (r, pairing)
        pairing = best[1]
        (X, Y), (Xv, Yv) = tr[pairing], va[pairing]
        for m in maps:
            lm, info = fit_map(m, X, Y, Xv, Yv, tpf, seed=seed)
            geo = val_geometry(lm, Xv, Yv, len(Xv) // tpf)
            fitted[(name, m)] = (lm, pairing, info, geo, fn)
        del tr, va, X, Y, Xv, Yv
    del fit_win, val_win

    # 3. test half, once per config
    configs = {
        "native": native_source(rec, window, stride),
        "static": native_source(rec, window, stride, static=True),
    }
    for (name, m), (lm, pairing, *_rest, fn) in fitted.items():
        configs[f"{name}/{m}"] = donor_source(fn, lm, window, stride, pairing, rec.tubelet)
    all_scores = score_sets(rec, configs, sets, test_ids, frame_step, context)
    per_block: dict[str, dict] = {}
    for cfg in configs:
        scores = aggregate(all_scores[cfg], agg)
        for b in sorted({s_.split("/")[0] for s_ in test_ids}):
            sb = {k: v for k, v in scores.items() if k.startswith(b + "/")}
            per_block.setdefault(b, {})[cfg] = accuracy_ci(pairwise_accuracy(sb), seed=seed)
    rows = []
    for b, d in per_block.items():
        for cfg, r in d.items():
            row = {"block": b, "config": cfg, **r}
            if cfg != "native":
                row["acc_minus_native"] = r["acc"] - d["native"]["acc"]
                row["retention"] = retention(r, d["native"])
                row["retention_vs_static"] = retention(r, d["static"])
            if "/" in cfg:
                donor, m = cfg.split("/", 1)
                _, pairing, info, geo, _ = fitted[(donor, m)]
                row.update(pairing=pairing, geometry=geo)
            rows.append(row)
    res = {
        "rows": rows,
        "choices": {
            "context_frames": context,
            "aggregation": agg,
            "native_val_acc": {f"c{c}_{a}": v for (c, a), v in nat_val.items()},
            "pairing_val_residual": pairing_scores,
        },
        "frame_step": frame_step,
        "window": window,
        "stride": stride,
        "n_val_sets": len(val_ids),
        "n_test_sets": len(test_ids),
        "seed": seed,
        "seconds": time.time() - t0,
    }
    write_metrics(out, res)
    return res


@torch.no_grad()
def diagnose(
    rec, data: IntPhysDev, n_sets: int, frame_step: int, window: int, stride: int, contexts=(4, 8)
) -> dict:
    """Smoke check of the native scorer on the first ``n_sets`` sets of each block: per movie,
    its flag, the raw ``status.json`` header, frame files, and the native per-window surprise,
    next to the surprise when the target frames are reversed in time (a working predictor finds
    the reversed future more surprising) and when the last context tubelet is copied forward
    (a working predictor beats that)."""
    out = []
    sets = data.sets()
    by_block: dict[str, list[str]] = {}
    for sid in sorted(sets):
        by_block.setdefault(sid.split("/")[0], []).append(sid)
    src = native_source(rec, window, stride)
    for ids in by_block.values():
        for sid in ids[:n_sets]:
            for mv in sets[sid]:
                raw = json.loads((mv.path / "status.json").read_text())
                header = raw.get("header", raw) if isinstance(raw, dict) else raw
                if isinstance(header, dict):
                    header = {k: v for k, v in header.items() if not isinstance(v, (list, dict))}
                files = sorted((mv.path / "scene").glob("*.png"))
                frames = IntPhysDev.frames(mv, frame_step)
                row = {
                    "set": sid,
                    "movie": mv.path.name,
                    "possible": mv.possible,
                    "header": header,
                    "status_keys": sorted(raw) if isinstance(raw, dict) else type(raw).__name__,
                    "n_files": len(files),
                    "first_files": [f.name for f in files[:3]],
                    "last_file": files[-1].name if files else None,
                }
                for c in contexts:
                    s = movie_surprise(rec, src, frames, c)
                    rev = torch.cat([frames[:c], frames[c:].flip(0)])
                    s_rev = movie_surprise(rec, src, rev, c)
                    row[f"c{c}_surprise"] = [round(float(v), 4) for v in s]
                    row[f"c{c}_surprise_target_reversed"] = [round(float(v), 4) for v in s_rev]
                    ctx, tgt = src(frames, c)  # baseline: repeat the last context tubelet
                    copy = target_norm(ctx[:, -1:]).expand_as(tgt)
                    row[f"c{c}_copy_last"] = [
                        round(float(v), 4)
                        for v in (copy - target_norm(tgt)).abs().mean((1, 2, 3, 4))
                    ]
                out.append(row)
    return {"movies": out}


CALIBRATION_GRID = {
    "frame_step": (1, 2, 3),
    "window": (16, 32),
    "context": (4, 8, 16),
}


@torch.no_grad()
def calibrate(rec, data: IntPhysDev, n_sets: int, stride: int, seed: int = 0, grid=None) -> dict:
    """Native V-JEPA 2 pairwise accuracy on the first ``n_sets`` val-half sets of each block,
    over a grid of frame step, window and context (frames) and both aggregations. Val half
    only, so the test half stays untouched; the protocol for ``run`` is then picked here."""
    grid = grid or CALIBRATION_GRID
    sets = data.sets()
    val_ids, _ = split_sets(list(sets), seed)
    ids = []
    for b in sorted({s.split("/")[0] for s in val_ids}):
        ids += [s for s in val_ids if s.startswith(b + "/")][:n_sets]
    rows = []
    for step in grid["frame_step"]:
        for window in grid["window"]:
            ctxs = [c for c in grid["context"] if c < window and c % rec.tubelet == 0]
            src = native_source(rec, window, stride)
            per_ctx = {c: {} for c in ctxs}
            for sid in ids:
                for mv in sets[sid]:
                    frames = IntPhysDev.frames(mv, step)
                    if len(frames) < window:
                        continue
                    for c in ctxs:
                        s = movie_surprise(rec, src, frames, c)
                        per_ctx[c].setdefault(sid, []).append((mv.possible, s))
            for c in ctxs:
                for agg in ("max", "mean"):
                    sc = aggregate(per_ctx[c], agg)
                    for b in [None, *sorted({s.split("/")[0] for s in ids})]:
                        sb = {k: v for k, v in sc.items() if b is None or k.startswith(b + "/")}
                        acc = pairwise_accuracy(sb)
                        if not len(acc):
                            continue
                        rows.append(
                            {
                                "frame_step": step,
                                "window": window,
                                "context": c,
                                "agg": agg,
                                "block": b or "all",
                                **accuracy_ci(acc, seed=seed),
                            }
                        )
    return {"rows": rows, "n_sets_per_block": n_sets, "stride": stride, "seed": seed}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--intphys-root", required=True, help="IntPhys dev folder (holds O1 O2 O3)")
    p.add_argument("--donors", nargs="+", default=["dinov3", "siglip2", "dinov2"])
    p.add_argument(
        "--maps",
        nargs="+",
        default=["procrustes", "ridge", "random_orthogonal", "shuffled_procrustes"],
    )
    p.add_argument("--frame-step", type=int, default=2)  # val calibration, 16 Dec 2026
    p.add_argument("--window", type=int, default=32)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-sets", type=int, default=None, help="smoke: sets per half")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--run-id", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument(
        "--diagnose",
        type=int,
        default=None,
        metavar="N",
        help="print the native scorer's per-movie diagnostics on N sets per block, then stop",
    )
    p.add_argument(
        "--calibrate",
        type=int,
        default=None,
        metavar="N",
        help="native accuracy over CALIBRATION_GRID on N val-half sets per block, then stop",
    )
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    job = {
        "exp": "e3_intphys",
        "donors": a.donors,
        "maps": a.maps,
        "frame_step": a.frame_step,
        "window": a.window,
        "stride": a.stride,
        "seed": a.seed,
        "max_sets": a.max_sets,
    }
    job["key"] = job_key(job)
    if not a.max_sets:
        guard_test_once(job, force=a.force)
    from pkw.encoders import build_encoder

    rec = VJEPARecipient.load(device=a.device)
    if a.diagnose:
        d = diagnose(rec, IntPhysDev(a.intphys_root), a.diagnose, a.frame_step, a.window, a.stride)
        print(json.dumps(d, indent=1, default=str))
        return 0
    if a.calibrate:
        d = calibrate(rec, IntPhysDev(a.intphys_root), a.calibrate, a.stride, a.seed)
        for r in sorted(d["rows"], key=lambda r: (r["block"], -r["acc"])):
            print(
                f"{r['block']:4s} step {r['frame_step']} win {r['window']:2d} ctx {r['context']:2d}"
                f" {r['agg']:4s} acc {r['acc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
            )
        out = make_run_dir(
            {"exp": "e3_intphys_calibrate", **vars(a), "git_sha": git_sha()},
            run_id=f"calibrate_s{a.seed}_{time.strftime('%Y%m%d-%H%M%S')}",
        )
        write_metrics(out, d)
        print(json.dumps({"out": str(out)}))
        return 0
    g = (rec.grid, rec.grid)
    donors = {}
    for d in a.donors:
        if d == "dinov2":  # 256 // 16 * 14 = 224 px -> 16 x 16 tokens
            from pkw.encoders.dinov2 import DINOv2Encoder

            donors[d] = DINOv2Encoder(grid=g, img_size=rec.size, device=a.device)
        else:
            donors[d] = build_encoder(d, grid=g, device=a.device)
    out = make_run_dir(
        {**job, "git_sha": git_sha()},
        run_id=a.run_id or f"intphys_s{a.seed}_{time.strftime('%Y%m%d-%H%M%S')}",
    )
    res = run(
        rec,
        donors,
        a.maps,
        IntPhysDev(a.intphys_root),
        out,
        a.frame_step,
        a.window,
        a.stride,
        seed=a.seed,
        max_sets=a.max_sets,
    )
    for r in res["rows"]:
        ret = r.get("retention")
        print(
            f"{r['block']} {r['config']:32s} acc {r['acc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
            + (f"  retention {ret:.2f}" if ret is not None else "")
        )
    print(json.dumps({"out": str(out), "choices": res["choices"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
