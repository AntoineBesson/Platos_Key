"""Control (c): donor-native ceiling. Train DINO-WM's predictor on a donor's own tokens.

    # timing smoke: a few hundred batches, then stop
    uv run python -m pkw.run.donor_wm train --task pusht --donor dinov3 \
        --ckpt-base $CKPT --data-dir $DATASET_DIR --epochs 1 --max-batches 300
    # the run itself (budget set by --epochs; the same budget for --donor dinov2 is the fair
    # native reference, since the released checkpoint trained for 100 epochs on an H100)
    uv run python -m pkw.run.donor_wm train --task pusht --donor dinov3 --epochs 10 ...
    # then plan it like E0 / E1:
    uv run python -m pkw.run.e1_plan --task pusht --donor dinov3 --map own_wm ...

Without this, a failed swap cannot tell "the donor lacks the state" from "the map loses it".
Training is DINO-WM's own ``train.py`` (its Trainer, losses and data), run through Hydra with:

- the encoder replaced by ``DonorEncoder`` (frozen, as DINO-WM's DINOv2 is: ``train_encoder:
  False``), which hands the 224 px frames to the pkw donor and returns its patch tokens
  ([B, 196, D], D = 768 for dinov3); the predictor's width follows D;
- every other setting copied from the released checkpoint's ``hydra.yaml`` for the task
  (frameskip, history, embeddings, predictor), except the epoch count and no decoder (it only
  draws reconstructions);
- outputs in ``{ckpt_base}/outputs/{model}_{donor}_wm`` (``own_wm_model``), the folder that
  ``e1_plan --map own_wm`` plans with.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn

from pkw.run.common import REPO, TASKS

COPY_KEYS = (
    "frameskip",
    "num_hist",
    "num_pred",
    "img_size",
    "concat_dim",
    "normalize_action",
    "action_emb_dim",
    "num_action_repeat",
    "proprio_emb_dim",
    "num_proprio_repeat",
)


def own_wm_model(task: str, donor: str) -> str:
    return f"{TASKS[task][0]}_{donor}_wm"


class DonorEncoder(nn.Module):
    """DINO-WM encoder interface over a pkw donor: normalized [B, 3, 224, 224] -> [B, 196, D].

    The donor is built on first use on the input's device and is not pickled with the
    checkpoint (rebuilt from its name when the checkpoint is loaded for planning). The name
    avoids the substring "dino", so DINO-WM leaves the 224 px frames unresized."""

    def __init__(self, donor: str = "dinov3", layer: int = -1, dim: int = 768, patch: int = 16):
        super().__init__()
        self.donor, self.layer = donor, int(layer)
        self.name = "pkw_own_encoder"
        self.emb_dim, self.patch_size, self.latent_ndim = int(dim), int(patch), 2
        # The encoder optimizer needs a parameter; it stays frozen.
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
        self._enc = None

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_enc"] = None
        st["_modules"] = {k: v for k, v in st["_modules"].items() if k != "_enc"}
        return st

    def _encoder(self, device):
        if self._enc is None or str(getattr(self._enc, "device", device)) != str(device):
            from pkw.run.controls import build_donor

            # Plain attribute, not a registered submodule: the donor's weights stay out of
            # state_dict, the optimizer and the pickled checkpoint (job 1159360 failed on a
            # weakref inside the HF donor when DINO-WM saved the whole module).
            object.__setattr__(self, "_enc", build_donor(self.donor, device=device))
        return self._enc

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from einops import rearrange

        from pkw.wm.adapter import to_uint8_frames

        enc = self._encoder(x.device)
        tok = enc.encode(to_uint8_frames(x), [self.layer])[self.layer].tokens
        if tok.shape[-1] != self.emb_dim:
            raise ValueError(f"{self.donor} gives {tok.shape[-1]} dims, expected {self.emb_dim}")
        return rearrange(tok, "b h w d -> b (h w) d").to(x.device)


DONOR_DIMS = {"dinov2": (384, 14), "dinov3": (768, 16), "siglip2": (768, 16), "dinov2_b": (768, 14)}


def train_overrides(
    task: str,
    donor: str,
    ckpt_base,
    epochs: int,
    batch_size: int | None,
    num_workers: int | None = None,
):
    """Hydra overrides for DINO-WM's train.py, copied from the native checkpoint's config."""
    from omegaconf import OmegaConf

    model = TASKS[task][0]
    native = OmegaConf.load(Path(ckpt_base) / "outputs" / model / "hydra.yaml")
    dim, patch = DONOR_DIMS[donor]
    out = Path(ckpt_base).resolve() / "outputs" / own_wm_model(task, donor)
    ov = [
        f"env={native.env.name}",
        f"ckpt_base_path={Path(ckpt_base).resolve()}",
        f"hydra.run.dir={out}",
        "encoder._target_=pkw.run.donor_wm.DonorEncoder",
        "~encoder.name",
        "~encoder.feature_key",
        f"+encoder.donor={donor}",
        f"+encoder.dim={dim}",
        f"+encoder.patch={patch}",
        "has_decoder=False",
        "model.train_decoder=False",
        "plan_settings.plan_cfg_path=null",  # no planning jobs launched from training
        f"training.epochs={int(epochs)}",
    ]
    for k in COPY_KEYS:
        if k in native:
            ov.append(f"{k}={native[k]}")
    if num_workers is not None:  # DINO-WM's default (16) oversubscribes a 4-8 CPU job
        ov.append(f"env.num_workers={int(num_workers)}")
    if batch_size:
        ov.append(f"training.batch_size={int(batch_size)}")
    elif "training" in native:
        ov.append(f"training.batch_size={int(native.training.batch_size)}")
    return ov, out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("cmd", choices=["train", "overrides"])
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--donor", choices=sorted(DONOR_DIMS), required=True)
    p.add_argument("--ckpt-base", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="data loader workers (default: SLURM_CPUS_PER_TASK - 1 under Slurm, else DINO-WM's)",
    )
    p.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="timing smoke: stop after this many training batches (PKW_MAX_BATCHES)",
    )
    p.add_argument(
        "--batches-per-epoch",
        type=int,
        default=None,
        help="training budget: stop each epoch after this many batches (PKW_BATCHES_PER_EPOCH)",
    )
    a = p.parse_args(argv)
    nw = a.num_workers
    if nw is None and os.environ.get("SLURM_CPUS_PER_TASK"):
        nw = max(1, int(os.environ["SLURM_CPUS_PER_TASK"]) - 1)
    ov, out = train_overrides(a.task, a.donor, a.ckpt_base, a.epochs, a.batch_size, nw)
    if a.cmd == "overrides":
        print("\n".join(ov))
        return 0
    env = {
        **os.environ,
        "DATASET_DIR": str(Path(a.data_dir).resolve()),
        "WANDB_MODE": "disabled",
        "PYTHONPATH": os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")]),
    }
    if a.max_batches:
        env["PKW_MAX_BATCHES"] = str(a.max_batches)
    if a.batches_per_epoch:
        env["PKW_BATCHES_PER_EPOCH"] = str(a.batches_per_epoch)
    cmd = [sys.executable, str(REPO / "scripts" / "train_dinowm.py"), *ov]
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
