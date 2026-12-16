"""Run DINO-WM's own train.py (third_party/dino_wm) from the pkw environment (control (c)).

    python scripts/train_dinowm.py <hydra overrides>   # built by pkw.run.donor_wm

The pkw shims of ``pkw.wm.dinowm.setup`` are installed first (PointMaze stubs, chunked
attention). ``PKW_MAX_BATCHES=N`` is a timing smoke: each epoch's training and validation loops
stop after N batches, the seconds per training batch and the batches per epoch are written to
``timing.json`` in the run folder, and the process stops after one epoch.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time

from pkw.wm.dinowm import setup


class _Limited:
    def __init__(self, inner, n):
        self.inner, self.n = inner, n

    def __iter__(self):
        return itertools.islice(iter(self.inner), self.n)

    def __len__(self):
        return min(self.n, len(self.inner))


def main() -> None:
    d = setup(hub=True)
    # train.py is imported, not run as __main__, so Hydra would look for its relative
    # config_path="conf" as a Python module. Point it at the folder explicitly.
    sys.argv = [str(d / "train.py"), "--config-path", str(d / "conf"), *sys.argv[1:]]
    import train

    n = int(os.environ.get("PKW_MAX_BATCHES", "0"))
    if n:
        orig_train, orig_val = train.Trainer.train, train.Trainer.val

        def timed_train(self):
            full = len(self.dataloaders["train"])
            dl = self.dataloaders["train"]
            self.dataloaders["train"] = _Limited(dl, n)
            t0 = time.time()
            orig_train(self)
            sec = (time.time() - t0) / max(1, len(self.dataloaders["train"]))
            self.dataloaders["train"] = dl
            info = {
                "seconds_per_batch": sec,
                "batches_per_epoch": full,
                "hours_per_epoch": sec * full / 3600,
                "batches_timed": n,
            }
            with open("timing.json", "w") as f:
                json.dump(info, f, indent=2)
            print(json.dumps(info), flush=True)

        def short_val(self):
            dl = self.dataloaders["valid"]
            self.dataloaders["valid"] = _Limited(dl, max(1, n // 10))
            try:
                orig_val(self)
            finally:
                self.dataloaders["valid"] = dl

        train.Trainer.train, train.Trainer.val = timed_train, short_val
        orig_run = train.Trainer.run

        def one_epoch(self):
            self.total_epochs = 1
            orig_run(self)

        train.Trainer.run = one_epoch
    train.main()


if __name__ == "__main__":
    main()
