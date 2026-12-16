"""Prerequisites of a sweep, per task: feature caches (fit and val splits) and map fits.

    uv run python -m pkw.run.prep --task wall --donors dinov3 siglip2 --layers -1 \
        --maps procrustes ridge random_orthogonal shuffled_procrustes \
        --ckpt-base $CKPT --data-dir $DATASET_DIR [--device cuda]

Missing caches are built with scripts/cache_features.py (PushT from its mp4s, like the existing
PushT fit cache; Wall and PointMaze through DINO-WM's loader, so DINO-WM's held-out 10% stays
out). Then every (donor, layer, map) is fitted on fit, selected on val and saved to
results/maps/ (``pkw.run.maps.get_map``), so the GPU jobs that follow only load maps.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from pkw.run.common import CACHE, RECIPIENT, REPO, TASKS

log = logging.getLogger("pkw.run.prep")
SPLITS = ("fit", "val")


def missing_caches(
    task: str,
    donors: list[str],
    layers: list[int],
    root: Path = CACHE,
    pairs: list[tuple[str, int]] | None = None,
) -> dict[str, dict[str, list[int]]]:
    """{split: {encoder: [layers]}} still to cache (the recipient's final layer included).
    ``pairs`` (donor, layer) replaces the donors x layers product when given, so a donor is only
    cached at the layers its jobs use (disk quota on the cluster)."""
    from pkw.run.maps import cache_file

    need: dict[str, dict[str, list[int]]] = {}
    want = pairs if pairs is not None else [(d, L) for d in donors for L in layers]
    pairs = [(RECIPIENT, -1)] + sorted({(d, int(L)) for d, L in want if d != RECIPIENT})
    for split in SPLITS:
        for enc, L in pairs:
            if not cache_file(enc, L, task, split, root).exists():
                need.setdefault(split, {}).setdefault(enc, []).append(L)
    return need


def cache_command(
    task: str,
    split: str,
    encoder: str,
    layers: list[int],
    ckpt_base: str,
    data_dir: str,
    device: str,
) -> list[str]:
    model, dataset, _ = TASKS[task]
    cmd = [
        sys.executable,
        str(REPO / "scripts" / "cache_features.py"),
        "--env",
        task,
        "--split",
        split,
        "--encoders",
        encoder,
        "--layers",
        *map(str, layers),
        "--device",
        device,
        "--dtype",
        "fp32",
    ]  # fp32 compute (CanViT fails in fp16), fp16 store
    if task == "pusht":
        cmd += ["--data-dir", str(Path(data_dir) / dataset)]
    else:
        cmd += [
            "--source",
            "dinowm",
            "--data-dir",
            str(data_dir),
            "--ckpt-dir",
            str(Path(ckpt_base) / "outputs" / model),
        ]
    return cmd


def _cache_and_fit(a, triples) -> None:
    """Cache what ``triples`` (donor, layer, map) need, then fit and save their maps."""
    if not triples:
        return
    from pkw.run.controls import cache_pairs

    pairs = cache_pairs(a.task, triples)
    donors = sorted({d for d, _ in pairs})
    created = []  # donor caches this prep writes: removed once their maps are fitted
    for split, encs in (missing_caches(a.task, donors, [], pairs=pairs) if pairs else {}).items():
        for enc, layers in encs.items():
            if enc != RECIPIENT:
                created += [(enc, L, split) for L in layers]
            cmd = cache_command(a.task, split, enc, layers, a.ckpt_base, a.data_dir, a.device)
            log.info("cache: %s", " ".join(cmd))
            if not a.dry_run:
                subprocess.run(cmd, check=True)
    if a.dry_run:
        return
    from pkw.run.maps import get_map, map_path

    for donor, L, m in triples:
        if m == "identity":
            continue
        if m == "wm_linear":  # trained through the world model (needs the checkpoint)
            if not map_path(a.task, donor, L, m).exists():
                from pkw.run.wm_map import fit_and_save

                _, meta, path = fit_and_save(
                    a.task, donor, L, a.ckpt_base, a.data_dir, device=a.device
                )
                log.info(
                    "%s: val loss %.4g -> %.4g", path, meta["val_loss_init"], meta["val_loss_best"]
                )
            continue
        if "@" in m:  # cross-domain: fitted by pkw.run.xdomain before the sweep; check only
            if not map_path(a.task, donor, L, m).exists():
                raise FileNotFoundError(f"{m} for {donor} on {a.task}: run pkw.run.xdomain first")
            continue
        _, meta = get_map(
            a.task,
            donor,
            L,
            m,
            **({"train": {"device": a.device}} if m in ("learned_linear", "mlp") else {}),
        )
        g = meta["geometry"]
        log.info(
            "%s %s L%d %s: val residual %.3f, retrieval %.3f of %d",
            a.task,
            donor,
            L,
            m,
            g["val_residual"],
            g["retrieval_top1"],
            g["retrieval_gallery"],
        )
    if getattr(a, "keep_caches", False):
        return
    from pkw.run.maps import cache_file

    for enc, L, split in created:  # home quota: keep only the recipient's caches
        f = cache_file(enc, L, a.task, split)
        if f.exists():
            log.info("removing %s (%d MB): its maps are fitted", f, f.stat().st_size >> 20)
            f.unlink()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--donors", nargs="+", required=True)
    p.add_argument("--layers", nargs="+", type=int, default=[-1])
    p.add_argument("--maps", nargs="+", required=True)
    p.add_argument(
        "--pairs",
        nargs="+",
        default=None,
        help="donor:layer:map triples; replace the donors x layers x maps product",
    )
    p.add_argument("--ckpt-base", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--keep-caches",
        action="store_true",
        help="keep the donor caches this prep writes (default: removed once the maps are fitted)",
    )
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    triples = (
        [(d, int(L), m) for d, L, m in (t.rsplit(":", 2) for t in a.pairs)]
        if a.pairs
        else [(d, L, m) for d in a.donors for L in a.layers for m in a.maps]
    )
    from pkw.run.common import parse_canvas_donor
    from pkw.run.controls import with_references
    from pkw.run.maps import cache_file, map_path

    triples = with_references(triples)

    # CanViT canvases after t glimpses (E2 per-t maps) are big (1,024 dims) and only feed their
    # map: cache, fit and delete them one donor at a time, so the home quota holds one at most.
    from pkw.run.e2_closed import parse_acc_donor

    canvas = sorted({d for d, _, _ in triples if parse_canvas_donor(d) or parse_acc_donor(d)})
    rest = [t for t in triples if t[0] not in canvas]
    _cache_and_fit(a, rest)
    for d in canvas:
        mine = [t for t in triples if t[0] == d]
        if all(map_path(a.task, d, L, m).exists() for _, L, m in mine):
            log.info("%s: maps exist, nothing to cache", d)
            continue
        _cache_and_fit(a, mine)
        if not a.dry_run:
            for L in sorted({L for _, L, _ in mine}):
                for split in SPLITS:
                    f = cache_file(d, L, a.task, split)
                    if f.exists():
                        log.info(
                            "removing %s (%d MB): its maps are fitted", f, f.stat().st_size >> 20
                        )
                        f.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
