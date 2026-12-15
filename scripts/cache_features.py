"""Cache encoder features for one env split as fp16 safetensors (session S1).

Layout (docs/HANDOFF.md, Conventions):
    cache/{model_id}/layer{L}/{env}/{split}.safetensors
        tokens     [N, H, W, D] fp16, on the recipient grid
        cls        [N, D] fp16 (only if the encoder returns one)
        frame_ids  [N, 2] int64, (episode, t) into DINO-WM's train/ directory
    metadata: model_id, layer, env, split, seed, git_sha, grid, split_file

Splits come from DINO-WM's *training* trajectories only (its val/ directory is held out for test).
Episodes are shuffled with ``--seed`` and cut into disjoint fit and val sets; frames are taken every
``--stride`` steps and capped at ``--max-frames`` (fit) and ``--max-val-frames`` (val) by a seeded
subsample. The split is written once to cache/splits/{env}_seed{seed}.json and reused by every
encoder, so all donors and the recipient see the same frames.

Each run also writes results/cache/{run_id}/config.yaml and metrics.json (rule 5).

``--source dinowm`` (S5) reads frames through DINO-WM's own dataset loader instead, from the
trajectories the world model was *trained* on: for Wall and PointMaze, whose datasets are one
folder that DINO-WM splits 90/10 with seed 42 (``pkw.run.data``), this keeps the held-out 10%
out of the fit and val splits. Episode ids are then positions in DINO-WM's train subset.
``--data-dir`` is DATASET_DIR itself and ``--ckpt-dir`` the checkpoint's outputs/<model> folder:
    uv run python scripts/cache_features.py --source dinowm --env wall \
        --data-dir $DATASET_DIR --ckpt-dir $CKPT/outputs/wall_single --split fit ...

Example (GPU machine, PushT, DINO-WM dataset in $DATASET_DIR):
    uv run python scripts/cache_features.py --env pusht \
        --data-dir $DATASET_DIR/pusht_noise --split fit \
        --encoders dinov2 dinov3 siglip2 --layers final --device cuda --dtype fp16
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import random
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import save_file

log = logging.getLogger("cache_features")

REPO = Path(__file__).resolve().parents[1]
FrameId = tuple[int, int]


# -- splits ---------------------------------------------------------------------------------


def make_split(
    seq_lengths: Sequence[int],
    seed: int,
    val_fraction: float = 0.1,
    stride: int = 5,
    max_frames: int = 5000,
    max_val_frames: int = 1000,
) -> dict:
    """Disjoint fit/val episodes from training trajectories, then strided, capped frame ids."""
    episodes = list(range(len(seq_lengths)))
    rng = random.Random(seed)
    rng.shuffle(episodes)
    n_val = max(1, int(round(len(episodes) * val_fraction)))
    val_eps, fit_eps = sorted(episodes[:n_val]), sorted(episodes[n_val:])

    def frames(eps: list[int], cap: int, salt: int) -> list[FrameId]:
        ids = [(e, t) for e in eps for t in range(0, int(seq_lengths[e]), stride)]
        if len(ids) > cap:
            ids = sorted(random.Random(seed * 1000 + salt).sample(ids, cap))
        return ids

    return {
        "seed": seed,
        "val_fraction": val_fraction,
        "stride": stride,
        "fit_episodes": fit_eps,
        "val_episodes": val_eps,
        "fit": [list(f) for f in frames(fit_eps, max_frames, 1)],
        "val": [list(f) for f in frames(val_eps, max_val_frames, 2)],
    }


def load_or_make_split(path: Path, seq_lengths: Sequence[int], **kw) -> dict:
    split = make_split(seq_lengths, **kw)
    if path.exists():
        old = json.loads(path.read_text())
        if old != split:
            raise ValueError(
                f"{path} exists with a different split; pass the same arguments or remove it"
            )
        return old
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split))
    return split


# -- frame sources --------------------------------------------------------------------------


class DinoWMVideoFrames:
    """DINO-WM dataset layout (PushT, Wall, PointMaze).

    {root}/obses/episode_{idx:03d}.mp4 plus {root}/seq_lengths.pkl.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        with open(self.root / "seq_lengths.pkl", "rb") as f:
            self.seq_lengths = [int(x) for x in pickle.load(f)]

    def __call__(self, episode: int, ts: Sequence[int]) -> torch.Tensor:
        import av  # lazy: only needed on machines with the dataset

        wanted = set(ts)
        out: dict[int, np.ndarray] = {}
        with av.open(str(self.root / "obses" / f"episode_{episode:03d}.mp4")) as c:
            for i, fr in enumerate(c.decode(video=0)):
                if i in wanted:
                    out[i] = fr.to_ndarray(format="rgb24")
                if i >= max(ts):
                    break
        missing = wanted - set(out)
        if missing:
            raise IndexError(f"episode {episode}: frames {sorted(missing)[:5]} not in video")
        arr = np.stack([out[t] for t in ts])  # T H W C
        return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


# -- caching --------------------------------------------------------------------------------


def make_encoder(name: str, device, dtype):
    """S1 encoders by short name; ``canvit_{order}_t{n}`` is the CanViT canvas after n
    glimpses (E2 per-glimpse-count maps), cached under its own name, never CanViT's; the
    control donors of ``pkw.run.controls`` (``dinov2_b``, ``dinov2_lr{N}``)."""
    from pkw.run.controls import build_donor

    return build_donor(name, device=device, dtype=dtype)


def resolve_layers(spec: Sequence[str], depth: int) -> list[int]:
    """'final' -> [-1]; 'mid' -> [-1] + every second block from the middle; else ints."""
    if list(spec) == ["final"]:
        return [-1]
    if list(spec) == ["mid"]:
        return [-1] + list(range(depth // 2, depth, 2)) if depth > 0 else [-1]
    return [int(s) for s in spec]


def cache_split(
    encoder,
    frame_source: Callable[[int, Sequence[int]], torch.Tensor],
    frame_ids: Sequence[FrameId],
    layers: list[int],
    out_root: Path,
    env: str,
    split: str,
    batch_size: int = 32,
    metadata: dict | None = None,
) -> dict[int, Path]:
    """Encode frames and write one safetensors file per layer. Returns {layer: path}."""
    n = len(frame_ids)
    # One private temp folder per call: concurrent jobs (several envs cached at once by
    # pkw.run.prep) must never share a memmap file, or one truncates it under the other (SIGBUS).
    tmp_dir = Path(out_root) / ".tmp" / f"{env}_{split}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tok_buf: dict[int, np.memmap] = {}
    cls_buf: dict[int, np.ndarray] = {}

    by_ep: dict[int, list[tuple[int, int]]] = {}
    for i, (e, t) in enumerate(frame_ids):
        by_ep.setdefault(int(e), []).append((i, int(t)))

    pending_idx: list[int] = []
    pending_frames: list[torch.Tensor] = []

    def flush():
        if not pending_idx:
            return
        x = torch.cat(pending_frames)
        out = encoder.encode(x, layers)
        idx = np.asarray(pending_idx)
        for L, g in out.items():
            tok = g.tokens.to(torch.float16).cpu().numpy()
            if L not in tok_buf:
                tok_buf[L] = np.lib.format.open_memmap(
                    tmp_dir / f"{encoder.model_id}_L{L}_{split}.npy",
                    mode="w+",
                    dtype=np.float16,
                    shape=(n, *tok.shape[1:]),
                )
                if g.cls is not None:
                    cls_buf[L] = np.zeros((n, g.cls.shape[-1]), dtype=np.float16)
            tok_buf[L][idx] = tok
            if g.cls is not None:
                cls_buf[L][idx] = g.cls.to(torch.float16).cpu().numpy()
        pending_idx.clear()
        pending_frames.clear()

    for e, items in by_ep.items():
        ts = [t for _, t in items]
        fr = frame_source(e, ts)
        for k, (i, _) in enumerate(items):
            pending_idx.append(i)
            pending_frames.append(fr[k : k + 1])
            if len(pending_idx) >= batch_size:
                flush()
    flush()

    ids = torch.tensor([list(f) for f in frame_ids], dtype=torch.int64).reshape(n, 2)
    paths: dict[int, Path] = {}
    for L in layers:
        path = Path(out_root) / encoder.model_id / f"layer{L}" / env / f"{split}.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {"tokens": torch.from_numpy(np.ascontiguousarray(tok_buf[L])), "frame_ids": ids}
        if L in cls_buf:
            tensors["cls"] = torch.from_numpy(cls_buf[L])
        meta = {k: str(v) for k, v in (metadata or {}).items()}
        meta.update(model_id=encoder.model_id, layer=str(L), env=env, split=split)
        save_file(tensors, str(path), metadata=meta)
        mm_path = Path(tok_buf[L].filename)
        del tensors, tok_buf[L]
        try:
            mm_path.unlink(missing_ok=True)
        except OSError:  # Windows keeps mapped files open until garbage collection
            log.warning("could not remove temp file %s", mm_path)
        paths[L] = path
    for d in (tmp_dir, tmp_dir.parent):  # the shared parent only if no other job uses it
        try:
            d.rmdir()
        except OSError:
            pass
    return paths


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--env", default="pusht")
    p.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="DINO-WM dataset dir, e.g. $DATASET_DIR/pusht_noise (uses its train/)",
    )
    p.add_argument(
        "--source",
        choices=["video", "dinowm"],
        default="video",
        help="video: {data-dir}/train mp4s (PushT); dinowm: DINO-WM's train subset",
    )
    p.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="--source dinowm: checkpoint folder holding hydra.yaml",
    )
    p.add_argument("--split", choices=["fit", "val"], default="fit")
    p.add_argument("--encoders", nargs="+", default=["dinov2"])
    p.add_argument("--layers", nargs="+", default=["final"], help="final | mid | ints")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--max-frames", type=int, default=5000)
    p.add_argument("--max-val-frames", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", choices=sorted(DTYPES), default="fp32")
    p.add_argument("--out", type=Path, default=REPO / "cache")
    p.add_argument("--results", type=Path, default=REPO / "results")
    p.add_argument("--limit", type=int, default=None, help="encode only the first N frames (smoke)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    from pkw.encoders import recipient_grid

    torch.manual_seed(a.seed)
    if a.source == "dinowm":
        if a.ckpt_dir is None:
            p.error("--source dinowm needs --ckpt-dir")
        from pkw.run.data import DinoWMTrajectories

        source = DinoWMTrajectories(a.ckpt_dir, a.data_dir, part="train")
    else:
        source = DinoWMVideoFrames(a.data_dir / "train")
    split_path = a.out / "splits" / f"{a.env}_seed{a.seed}.json"
    split = load_or_make_split(
        split_path,
        source.seq_lengths,
        seed=a.seed,
        stride=a.stride,
        max_frames=a.max_frames,
        max_val_frames=a.max_val_frames,
    )
    frame_ids = [tuple(f) for f in split[a.split]][: a.limit]
    sha = git_sha()
    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + f"_{a.env}_{a.split}"
    run_dir = a.results / "cache" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                **{k: str(v) for k, v in vars(a).items()},
                "git_sha": sha,
                "grid": list(recipient_grid()),
                "split_file": str(split_path),
                "n_frames": len(frame_ids),
            }
        )
    )
    metrics: dict = {"git_sha": sha, "seed": a.seed, "n_frames": len(frame_ids), "encoders": {}}
    for name in a.encoders:
        enc = make_encoder(name, a.device, DTYPES[a.dtype])
        layers = resolve_layers(a.layers, getattr(enc, "depth", 0))
        t0 = time.time()
        src = source
        if hasattr(enc, "history_offsets"):  # E2 closed-loop canvases need earlier frames
            from pkw.run.e2_closed import history_source

            src = history_source(source, enc.history_offsets)
        paths = cache_split(
            enc,
            src,
            frame_ids,
            layers,
            a.out,
            a.env,
            a.split,
            a.batch_size,
            metadata={
                "seed": a.seed,
                "git_sha": sha,
                "grid": list(enc.grid),
                "split_file": split_path.name,
                "dtype": a.dtype,
                "run_id": run_id,
            },
        )
        metrics["encoders"][enc.model_id] = {
            "layers": layers,
            "seconds": round(time.time() - t0, 1),
            "grid_resized": bool(getattr(getattr(enc, "matcher", None), "resized", False)),
            "files": {
                str(L): {"path": str(pth), "bytes": pth.stat().st_size} for L, pth in paths.items()
            },
        }
        log.info(
            "%s: %d frames x %d layers in %.1fs",
            enc.model_id,
            len(frame_ids),
            len(layers),
            metrics["encoders"][enc.model_id]["seconds"],
        )
        del enc
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("wrote %s; add a line to docs/EXPERIMENTS.md", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
