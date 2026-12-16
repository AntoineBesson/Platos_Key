"""Run DINO-WM's own train.py (third_party/dino_wm) from the pkw environment (control (c)).

    python scripts/train_dinowm.py <hydra overrides>   # built by pkw.run.donor_wm

The pkw shims of ``pkw.wm.dinowm.setup`` are installed first (PointMaze stubs, chunked
attention). ``PKW_MAX_BATCHES=N`` is a timing smoke: each epoch's training and validation loops
stop after N batches, the seconds per training batch and the batches per epoch are written to
``timing.json`` in the run folder, and the process stops after one epoch.
``PKW_BATCHES_PER_EPOCH=N`` is a training budget: each epoch trains on N batches (validation on
N // 20), so ``epochs x N`` batches in all; a rerun with more epochs resumes from
``model_latest.pth`` and adds N batches per extra epoch.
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


def _weakref_path(obj, path="ckpt", seen=None, depth=0):
    """Path to the first weakref inside ``obj`` (attributes, dicts, lists), or None."""
    import weakref

    seen = seen if seen is not None else set()
    if id(obj) in seen or depth > 12:
        return None
    seen.add(id(obj))
    if isinstance(obj, weakref.ReferenceType):
        return path
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, (list, tuple, set)):
        items = enumerate(obj)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        items = vars(obj).items()
    else:
        return None
    for k, v in items:
        r = _weakref_path(v, f"{path}.{k}", seen, depth + 1)
        if r:
            return r
    return None


def _picklable_save(torch_save):
    """torch.save that names the entry it cannot pickle; an optimizer that cannot be pickled
    is saved as its state_dict (planning loads only the modules)."""
    import pickle

    def save(obj, f, *a, **k):
        if isinstance(obj, dict):
            obj = dict(obj)
            for key, v in list(obj.items()):
                try:
                    pickle.dumps(v)
                except Exception as e:  # noqa: BLE001
                    where = _weakref_path(v, key)
                    print(f"[pkw] checkpoint entry {key!r} not picklable ({e}); at {where}")
                    if "optimizer" in key and hasattr(v, "state_dict"):
                        obj[key] = {"state_dict": v.state_dict()}
        return torch_save(obj, f, *a, **k)

    return save


def main() -> None:
    d = setup(hub=True)
    # train.py is imported, not run as __main__, so Hydra would look for its relative
    # config_path="conf" as a Python module. Point it at the folder explicitly.
    sys.argv = [str(d / "train.py"), "--config-path", str(d / "conf"), *sys.argv[1:]]
    import train

    train.torch.save = _picklable_save(train.torch.save)

    bpe = int(os.environ.get("PKW_BATCHES_PER_EPOCH", "0"))
    if bpe:  # training budget: every epoch stops after bpe batches (a fresh shuffle each epoch)
        orig_train_b, orig_val_b = train.Trainer.train, train.Trainer.val

        def budget_train(self):
            dl = self.dataloaders["train"]
            self.dataloaders["train"] = _Limited(dl, bpe)
            try:
                orig_train_b(self)
            finally:
                self.dataloaders["train"] = dl

        def budget_val(self):
            dl = self.dataloaders["valid"]
            self.dataloaders["valid"] = _Limited(dl, max(1, min(len(dl), bpe // 20)))
            try:
                orig_val_b(self)
            finally:
                self.dataloaders["valid"] = dl

        train.Trainer.train, train.Trainer.val = budget_train, budget_val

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
