"""GPU check with the real checkpoint: the identity swap reproduces DINO-WM's own latents.

    uv run python -m pkw.wm.check_identity --ckpt-dir $CKPT/outputs/pusht --data-dir $DATASET_DIR

Loads the checkpoint with DINO-WM's ``load_model``, takes frames from the task's validation set,
and compares (1) ``wm.encode_obs`` native vs with ``SwappedEncoder(DINOv2Encoder, IdentityMap)``
and (2) one open-loop rollout from both starts. Also prints the recipient spec read from the
checkpoint (variant, dims, grid, input size), for ``configs/recipient.yaml``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    os.environ["DATASET_DIR"] = str(Path(a.data_dir).resolve())

    import hydra
    from einops import rearrange

    from pkw.encoders.dinov2 import DINOv2Encoder
    from pkw.wm.adapter import DinoWM, IdentityMap, SwappedEncoder, swap_encoder

    dwm = DinoWM.load(a.ckpt_dir, device="cuda")
    wm, cfg = dwm.wm, dwm.cfg
    _, dset = hydra.utils.call(cfg.env.dataset, num_hist=cfg.num_hist, num_pred=cfg.num_pred,
                               frameskip=cfg.frameskip)
    obs, act, _state, _ = dset["valid"][0]  # one whole validation trajectory
    vis = obs["visual"][: cfg.num_hist].unsqueeze(0).cuda()  # (1, H, 3, 224, 224), normalized
    prop = obs["proprio"][: cfg.num_hist].unsqueeze(0).cuda()
    o = {"visual": vis, "proprio": prop}

    enc = wm.encoder
    base = enc.base_model
    spec = {
        "model_id": enc.name,
        "feature_key": enc.feature_key,
        "feature_dim": int(enc.emb_dim),
        "patch_size": int(enc.patch_size),
        "dataset_img_size": int(cfg.img_size),
        "input_resolution": int(wm.encoder_image_size),
        "num_registers": int(getattr(base, "num_register_tokens", 0)),
        "concat_dim": int(cfg.concat_dim),
        "num_hist": int(cfg.num_hist),
        "frameskip": int(cfg.frameskip),
        "proprio_emb_dim": int(cfg.proprio_emb_dim),
        "action_emb_dim": int(cfg.action_emb_dim),
    }
    sw = SwappedEncoder(DINOv2Encoder(name=enc.name, model=base, device="cuda"), IdentityMap(),
                        emb_dim=spec["feature_dim"])
    with torch.no_grad():
        z_nat = wm.encode_obs(o)["visual"]
        with swap_encoder(wm, sw):
            z_sw = wm.encode_obs(o)["visual"]
        n_tok = z_nat.shape[2]
        spec["patch_grid"] = [int(n_tok**0.5)] * 2
        # The slice holds raw env actions; the world model takes frameskip of them per step.
        fs = int(cfg.frameskip)
        t = min(act.shape[0] // fs, 5)  # the planning horizon (goal_H 5)
        acts = rearrange(act[: t * fs], "(t f) d -> 1 t (f d)", f=fs).cuda().float()
        spec["slice_actions_shape"] = list(act.shape)
        r_nat, _ = wm.rollout({"visual": vis[:, :1], "proprio": prop[:, :1]}, acts)
        with swap_encoder(wm, sw):
            r_sw, _ = wm.rollout({"visual": vis[:, :1], "proprio": prop[:, :1]}, acts)
        g0 = dwm.encode_native(((vis[0, :1] * 0.5 + 0.5) * 255).round().to(torch.uint8))
    res = {
        "spec": spec,
        "encode_max_abs_err": float((z_nat - z_sw).abs().max()),
        "encode_rel_err": float((z_nat - z_sw).norm() / z_nat.norm()),
        "rollout_max_abs_err": float((r_nat["visual"] - r_sw["visual"]).abs().max()),
        "rollout_rel_err": float((r_nat["visual"] - r_sw["visual"]).norm()
                                 / r_nat["visual"].norm()),
        "encode_native_vs_wm_max_abs_err": float(
            (rearrange(g0.tokens, "b h w d -> b (h w) d") - z_nat[0, :1]).abs().max()),
        "token_std": float(z_nat.std()),
    }
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))
    # Relative errors: GPU matmuls are not bitwise reproducible, and the swapped path sees the
    # frame rounded back to uint8. That rounding is exact for PushT (224 px renders) but not for
    # Wall, whose small renders are upsampled to 224 px first (rel. error ~3e-3 there).
    ok = res["encode_rel_err"] < 1e-2 and res["rollout_rel_err"] < 1e-2
    print("IDENTITY_OK" if ok else "IDENTITY_MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
