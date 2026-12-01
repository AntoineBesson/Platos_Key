"""DINO-WM trajectories as the world model sees them, for E1 rollouts and feature caching.

``DinoWMTrajectories`` builds the task's dataset with DINO-WM's own loader (the ``env.dataset``
block of the checkpoint's hydra.yaml), so train and held-out trajectories are exactly the ones
the released world model was trained and validated on:

- PushT: ``pusht_noise/train`` and ``pusht_noise/val`` folders;
- Wall and PointMaze: one folder, split 90/10 by ``random_split_traj`` with seed 42.

``part="train"`` feeds the fit and val splits of the maps (scripts/cache_features.py
``--source dinowm``); ``part="valid"`` is the test set of E1 rollouts (rule 4).
Frames come back normalized as the planner builds them (``default_transform``), and
``frames_uint8`` inverts the normalization exactly like ``SwappedEncoder`` does.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from torch import Tensor

from pkw.wm.adapter import to_uint8_frames


class DinoWMTrajectories:
    def __init__(self, ckpt_dir: str | Path, data_dir: str | Path, part: str = "valid"):
        from omegaconf import OmegaConf

        from pkw.wm.dinowm import setup

        os.environ["DATASET_DIR"] = str(Path(data_dir).resolve())
        setup(hub=False)
        import hydra

        self.cfg = OmegaConf.load(Path(ckpt_dir) / "hydra.yaml")
        _, traj = hydra.utils.call(
            self.cfg.env.dataset,
            num_hist=self.cfg.num_hist,
            num_pred=self.cfg.num_pred,
            frameskip=self.cfg.frameskip,
        )
        sub = traj[part]
        # TrajSubset forwards get_frames to the base dataset with a *base* index, so keep both.
        self.base = getattr(sub, "dataset", sub)
        self.indices = list(getattr(sub, "indices", range(len(sub))))
        self.part = part
        self.num_hist = int(self.cfg.num_hist)
        self.frameskip = int(self.cfg.frameskip)

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def seq_lengths(self) -> list[int]:
        return [int(self.base.get_seq_length(i)) for i in self.indices]

    def get(self, i: int, ts: Sequence[int]) -> dict:
        """visual [T, 3, 224, 224] normalized, proprio [T, P], act [T, A] (normalized)."""
        obs, act, _state, _info = self.base.get_frames(self.indices[i], list(ts))
        return {
            "visual": obs["visual"].float(),
            "proprio": obs["proprio"].float(),
            "act": act.float(),
        }

    def all_actions(self, i: int) -> Tensor:
        return self.base.actions[self.indices[i], : self.base.get_seq_length(self.indices[i])]

    def frames_uint8(self, i: int, ts: Sequence[int]) -> Tensor:
        """[T, 3, 224, 224] uint8 RGB, for scripts/cache_features.py."""
        return to_uint8_frames(self.get(i, ts)["visual"])

    def __call__(self, episode: int, ts: Sequence[int]) -> Tensor:  # cache_features frame source
        return self.frames_uint8(episode, ts)
