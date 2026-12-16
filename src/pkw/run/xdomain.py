"""Control (i): cross-domain maps. Fit donor -> DINOv2 maps on ADE20K, use them on PushT / Wall.

    uv run python -m pkw.run.xdomain --ade-root $ADE --donors dinov3 siglip2 \
        --maps procrustes ridge --tasks pusht wall [--device cuda]

Every other map in this project is fitted in domain (frames of the task the world model was
trained on). This one is fitted on natural images, at the planning resolution (224 px square
crops, 14 x 14 grid, exactly the encoders' planning path), with hyperparameters chosen on other
ADE20K training images (rule 4), and saved as ``results/maps/{task}/{donor}_L-1_{map}@ade20k.pt``
for each task, so ``get_map`` loads it under the map name ``{map}@ade20k`` in every runner:
planning (``e1_plan``), rollouts, the pose readout (``e1_state_probe``) and the mask readout.
The checkpoint's meta holds the ADE20K val geometry and, where the task's val caches exist, the
in-task val geometry, which places it on the RQ2 scatter next to the in-domain maps.
"""

from __future__ import annotations

import argparse
import json
import logging

import torch

from pkw.run.common import CACHE, RESULTS, TASKS

log = logging.getLogger("pkw.run.xdomain")
SUFFIX = "@ade20k"


def is_xdomain(map_name: str) -> bool:
    return SUFFIX in map_name


def fit_xdomain(
    recipient, donors: dict, maps: list[str], train, n_fit=1000, n_val=300, seed=0, batch=16
) -> dict:
    """{(donor, map): (latent map, meta)} fitted on ADE20K tokens at the planning grid."""
    from pkw.run.e1_probe import encode_all, split_ids
    from pkw.run.maps import fit_map, val_geometry

    fit_ids, val_ids = split_ids(len(train), n_fit, n_val, seed)
    f_fit, _ = train.load(fit_ids)
    f_val, _ = train.load(val_ids)
    Yf = encode_all(recipient, f_fit, batch)
    Yv = encode_all(recipient, f_val, batch)
    tpf = Yf.shape[1] * Yf.shape[2]
    Y2, Yv2 = Yf.reshape(-1, Yf.shape[-1]), Yv.reshape(-1, Yv.shape[-1])
    out = {}
    for name, enc in donors.items():
        Xf = encode_all(enc, f_fit, batch)
        Xv = encode_all(enc, f_val, batch)
        X2, Xv2 = Xf.reshape(-1, Xf.shape[-1]), Xv.reshape(-1, Xv.shape[-1])
        for m in maps:
            lm, info = fit_map(m, X2, Y2, Xv2, Yv2, tpf, seed=seed)
            meta = {
                "donor": name,
                "layer": -1,
                "map": m + SUFFIX,
                "fit_domain": "ADE20K training images, 224 px center crops",
                "seed": seed,
                "n_fit_images": len(fit_ids),
                "n_val_images": len(val_ids),
                "n_fit_tokens": int(X2.shape[0]),
                **{k: v for k, v in info.items() if k != "val_residual_by_k"},
                "geometry_ade20k": val_geometry(lm, Xv2, Yv2, len(val_ids)),
            }
            out[(name, m)] = (lm, meta)
    return out


def task_geometry(lm, task: str, donor: str, cache_root=CACHE) -> dict | None:
    """Val geometry of a cross-domain map on the task's own val split, if cached."""
    from pkw.run.maps import load_split_pairs, val_geometry

    try:
        Xv, Yv, (nv, _) = load_split_pairs(donor, -1, task, "val", cache_root)
    except FileNotFoundError:
        return None
    return val_geometry(lm, Xv, Yv, nv)


def save(fitted: dict, tasks: list[str], maps_root=RESULTS / "maps", cache_root=CACHE) -> list:
    from pkw.run.maps import map_path

    paths = []
    for (donor, m), (lm, meta) in fitted.items():
        for task in tasks:
            meta_t = {**meta, "env": task, "geometry": task_geometry(lm, task, donor, cache_root)}
            p = map_path(task, donor, -1, m + SUFFIX, maps_root)
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": lm.state_dict(), "meta": meta_t}, p)
            paths.append(p)
    return paths


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ade-root", required=True)
    p.add_argument("--donors", nargs="+", default=["dinov3", "siglip2"])
    p.add_argument("--maps", nargs="+", default=["procrustes", "ridge"])
    p.add_argument("--tasks", nargs="+", default=["pusht", "wall"], choices=sorted(TASKS))
    p.add_argument("--n-fit", type=int, default=1000)
    p.add_argument("--n-val", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    from pkw.encoders import build_encoder
    from pkw.run.e1_probe import ADE20K

    recipient = build_encoder("dinov2", device=a.device)  # the planning path: 224 -> 196 px
    donors = {d: build_encoder(d, device=a.device) for d in a.donors}
    fitted = fit_xdomain(
        recipient, donors, a.maps, ADE20K(a.ade_root, "training", 224), a.n_fit, a.n_val, a.seed
    )
    for path in save(fitted, a.tasks):
        log.info("saved %s", path)
    print(
        json.dumps(
            {
                f"{d}/{m}": {
                    "ade20k_val_residual": meta["geometry_ade20k"]["val_residual"],
                    "ade20k_retrieval": meta["geometry_ade20k"]["retrieval_top1"],
                }
                for (d, m), (_, meta) in fitted.items()
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
