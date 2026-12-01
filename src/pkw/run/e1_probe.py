"""E1 side test: does a map into DINOv2 space also carry a *geometric* task? (segmentation)

    uv run python -m pkw.run.e1_probe --ade-root $ADE --donors dinov3 siglip2 \
        --maps procrustes ridge random_orthogonal shuffled_procrustes [--device cuda]

Planning (e1_plan) asks whether a world model trained on DINOv2 can still *predict and act* on
mapped donor features: the predictor must carry the scene's physics forward in time. This test
asks the static question the Plato's Key and Latent Space Translation papers ask: does a head
trained on DINOv2 still read mapped donor features correctly? Here the head is a linear
semantic-segmentation probe (150 ADE20K classes) on DINOv2 patch tokens.

Protocol (rule 4):
- Images: ADE20K (ADEChallengeData2016), square center crop resized to ``size`` px (512), so every
  encoder sees the same pixels. Grid 32 x 32 for every encoder (DINOv2 at 448 px, patch 14;
  patch-16 donors at 512 px), labels pooled per patch (majority) for training, pixel level for
  the test metric (logits upsampled bilinearly).
- fit: ``n_fit`` training images (seeded) -> probe on DINOv2 tokens, and the maps.
- val: ``n_val`` other training images -> probe weight decay, ridge alpha, PCA k.
- test: ADE20K validation images, run once.
- Reported per (donor, map): mIoU and pixel accuracy of the DINOv2 probe on mapped donor
  tokens, retention = mapped mIoU / native mIoU with a bootstrap interval over test images,
  plus an upper bound: a probe trained directly on the donor's own tokens.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from pkw.run.common import git_sha, make_run_dir, write_metrics

N_CLASSES = 150
IGNORE = -1


# -- data ------------------------------------------------------------------------------------


def square(img: Tensor, size: int, mode: str) -> Tensor:
    """[..., C, H, W] -> center square crop resized to size x size."""
    h, w = img.shape[-2:]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    x = img[..., top : top + s, left : left + s]
    squeeze = x.dim() == 3
    x = x[None] if squeeze else x
    if mode == "nearest":
        x = F.interpolate(x.float(), size=(size, size), mode="nearest")
    else:
        x = (
            F.interpolate(
                x.float(), size=(size, size), mode="bilinear", antialias=True, align_corners=False
            )
            .round()
            .clamp(0, 255)
        )
    return x[0] if squeeze else x


class ADE20K:
    """ADEChallengeData2016 layout: images/{training,validation}/*.jpg and
    annotations/{training,validation}/*.png (0 = unlabeled, 1..150 = classes)."""

    def __init__(self, root: str | Path, split: str, size: int = 512):
        self.root = Path(root)
        self.split = split
        self.size = size
        self.ids = sorted(p.stem for p in (self.root / "images" / split).glob("*.jpg"))
        if not self.ids:
            raise FileNotFoundError(f"no images in {self.root / 'images' / split}")

    def __len__(self) -> int:
        return len(self.ids)

    def load(self, idx: list[int]) -> tuple[Tensor, Tensor]:
        """frames uint8 [B, 3, S, S], labels int64 [B, S, S] in -1..149."""
        from torchvision.io import ImageReadMode, read_image

        fr, lb = [], []
        for i in idx:
            name = self.ids[i]
            img = read_image(
                str(self.root / "images" / self.split / f"{name}.jpg"), ImageReadMode.RGB
            )
            ann = read_image(str(self.root / "annotations" / self.split / f"{name}.png"))
            fr.append(square(img, self.size, "bilinear").to(torch.uint8))
            lb.append(square(ann, self.size, "nearest")[0].long() - 1)
        return torch.stack(fr), torch.stack(lb)


def split_ids(n_train: int, n_fit: int, n_val: int, seed: int) -> tuple[list[int], list[int]]:
    ids = list(range(n_train))
    random.Random(seed).shuffle(ids)
    return sorted(ids[:n_fit]), sorted(ids[n_fit : n_fit + n_val])


def patch_labels(labels: Tensor, grid: int, min_frac: float = 0.5, chunk: int = 64) -> Tensor:
    """Majority label per patch [B, S, S] -> [B, g, g]; IGNORE if < min_frac pixels labeled.

    Counts with one bincount per chunk of images: memory is O(chunk * g * g * C), not
    O(B * S * S * C) as a one-hot over pixels would be (317 GB on 1,000 ADE20K images)."""
    b, s, _ = labels.shape
    p = s // grid
    out = []
    for i in range(0, b, chunk):
        lb = labels[i : i + chunk]
        n = lb.shape[0]
        blocks = (
            lb.reshape(n, grid, p, grid, p).permute(0, 1, 3, 2, 4).reshape(n * grid * grid, p * p)
        )
        cls = (blocks + 1).clamp_min(0)  # 0 = ignore
        patch = torch.arange(n * grid * grid).unsqueeze(1)
        counts = torch.bincount(
            (patch * (N_CLASSES + 1) + cls).reshape(-1), minlength=n * grid * grid * (N_CLASSES + 1)
        ).reshape(n, grid, grid, N_CLASSES + 1)[..., 1:]
        lab = counts.argmax(-1)
        labeled = counts.sum(-1).float() / (p * p)
        out.append(torch.where(labeled >= min_frac, lab, torch.full_like(lab, IGNORE)))
    return torch.cat(out)


# -- probe -----------------------------------------------------------------------------------


def train_probe(
    X: Tensor,
    y: Tensor,
    weight_decay: float,
    epochs: int = 10,
    lr: float = 1e-3,
    batch: int = 8192,
    seed: int = 0,
    device: str = "cpu",
) -> torch.nn.Linear:
    """Linear softmax probe on tokens X [n, D] with labels y [n] (IGNORE rows skipped)."""
    keep = y != IGNORE
    X, y = X[keep], y[keep]
    g = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = torch.nn.Linear(X.shape[1], N_CLASSES).to(device)
    mu, sd = X.float().mean(0), X.float().std(0).clamp_min(1e-6)
    head.register_buffer("mu", mu.to(device))
    head.register_buffer("sd", sd.to(device))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    n = X.shape[0]
    for _ in range(epochs):
        for idx in torch.randperm(n, generator=g).split(batch):
            xb = (X[idx].to(device).float() - head.mu) / head.sd
            loss = F.cross_entropy(head(xb), y[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return head.eval()


@torch.no_grad()
def probe_logits(head, tokens: Tensor) -> Tensor:
    """tokens [B, g, g, D] -> logits [B, C, g, g]."""
    x = (tokens.to(head.mu.device).float() - head.mu) / head.sd
    return head(x).permute(0, 3, 1, 2)


def _class_counts(cls: Tensor, img: Tensor, n: int) -> Tensor:
    """Pixel count per (image, class) -> [n, N_CLASSES]."""
    return torch.bincount(img * N_CLASSES + cls, minlength=n * N_CLASSES).reshape(n, N_CLASSES)


@torch.no_grad()
def inter_union(
    logits: Tensor, labels: Tensor, chunk: int = 8
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Per image and class: intersection, union [B, C]; correct and labeled pixels [B].
    Logits [B, C, g, g] are upsampled bilinearly to the label size, `chunk` images at a
    time, and counted with bincount (no per-pixel one-hot)."""
    labels = labels.cpu()
    b = labels.shape[0]
    inter, union, correct, labeled = [], [], [], []
    for i in range(0, b, chunk):
        lb = labels[i : i + chunk]
        n = lb.shape[0]
        up = F.interpolate(
            logits[i : i + chunk].float(), size=lb.shape[-2:], mode="bilinear", align_corners=False
        )
        pred = up.argmax(1).cpu()
        valid = lb != IGNORE
        img = torch.arange(n).view(n, 1, 1).expand_as(lb)
        pv, tv, iv = pred[valid], lb[valid], img[valid]
        hit = pv == tv

        i_c = _class_counts(tv[hit], iv[hit], n)
        p_c = _class_counts(pv, iv, n)
        t_c = _class_counts(tv, iv, n)
        inter.append(i_c)
        union.append(p_c + t_c - i_c)
        correct.append(torch.bincount(iv[hit], minlength=n))
        labeled.append(torch.bincount(iv, minlength=n))
    return torch.cat(inter), torch.cat(union), torch.cat(correct), torch.cat(labeled)


def miou(inter: Tensor, union: Tensor) -> float:
    """Dataset mIoU from per-image [N, C] sums, over classes that appear (union > 0)."""
    i, u = inter.sum(0).double(), union.sum(0).double()
    present = u > 0
    return float((i[present] / u[present]).mean()) if present.any() else float("nan")


def miou_retention_ci(
    swap: tuple[Tensor, Tensor], nat: tuple[Tensor, Tensor], n_boot: int = 2000, seed: int = 0
) -> dict:
    """Paired bootstrap over test images of mIoU(swap) / mIoU(native)."""
    n = swap[0].shape[0]
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(n_boot):
        idx = torch.randint(n, (n,), generator=g)
        vals.append(miou(swap[0][idx], swap[1][idx]) / miou(nat[0][idx], nat[1][idx]))
    v = torch.tensor(vals, dtype=torch.float64)
    v = v[torch.isfinite(v)]
    lo, hi = torch.quantile(v, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return {"retention": miou(*swap) / miou(*nat), "lo": lo, "hi": hi, "n_images": n}


# -- run -------------------------------------------------------------------------------------


@torch.no_grad()
def encode_all(encoder, frames: Tensor, batch: int = 16) -> Tensor:
    """[N, 3, S, S] uint8 -> [N, g, g, D] fp16 on CPU."""
    out = [
        encoder.encode(frames[i : i + batch], [-1])[-1].tokens.half().cpu()
        for i in range(0, frames.shape[0], batch)
    ]
    return torch.cat(out)


def run(
    recipient,
    donors: dict,
    maps: list[str],
    train: ADE20K,
    test: ADE20K,
    out: Path,
    n_fit: int = 1000,
    n_val: int = 300,
    n_test: int | None = None,
    seed: int = 0,
    weight_decays=(1e-4, 1e-2, 1e-1),
    epochs: int = 10,
    lr: float = 1e-3,
    device: str = "cpu",
    batch: int = 16,
) -> dict:
    """recipient / donors: Encoders on the same grid g (donors: {name: encoder})."""
    from pkw.metrics import bootstrap_ci
    from pkw.run.maps import fit_map, val_geometry

    t0 = time.time()
    fit_ids, val_ids = split_ids(len(train), n_fit, n_val, seed)
    test_ids = list(range(len(test) if n_test is None else min(n_test, len(test))))
    f_fit, l_fit = train.load(fit_ids)
    f_val, l_val = train.load(val_ids)
    Yf = encode_all(recipient, f_fit, batch)
    Yv = encode_all(recipient, f_val, batch)
    g = Yf.shape[1]
    y_fit = patch_labels(l_fit, g).reshape(-1)
    y_val_pix = l_val

    def pick_probe(Xf: Tensor, Xv: Tensor) -> tuple[torch.nn.Linear, dict]:
        scores, best = {}, None
        for wd in weight_decays:
            h = train_probe(
                Xf.reshape(-1, Xf.shape[-1]), y_fit, wd, epochs, lr=lr, seed=seed, device=device
            )
            i, u, _, _ = inter_union(probe_logits(h, Xv), y_val_pix)
            scores[wd] = miou(i, u)
            if best is None or scores[wd] > scores[best[0]]:
                best = (wd, h)
        return best[1], {"weight_decay": best[0], "val_miou_by_wd": scores}

    head, head_info = pick_probe(Yf, Yv)
    fitted = {}
    for name, enc in donors.items():
        Xf = encode_all(enc, f_fit, batch)
        Xv = encode_all(enc, f_val, batch)
        X2, Y2 = Xf.reshape(-1, Xf.shape[-1]), Yf.reshape(-1, Yf.shape[-1])
        Xv2, Yv2 = Xv.reshape(-1, Xv.shape[-1]), Yv.reshape(-1, Yv.shape[-1])
        own_head, own_info = pick_probe(Xf, Xv)
        fitted[name] = {"maps": {}, "own_head": own_head, "own_info": own_info, "enc": enc}
        for m in maps:
            lm, info = fit_map(m, X2, Y2, Xv2, Yv2, g * g, seed=seed)
            fitted[name]["maps"][m] = (lm, info, val_geometry(lm, Xv2, Yv2, len(val_ids)))
    del f_fit, l_fit, Yf, Xf

    acc: dict[str, list] = {"native": []}
    for name in donors:
        acc[f"{name}/own_probe"] = []
        for m in maps:
            acc[f"{name}/{m}"] = []
    for i in range(0, len(test_ids), batch):
        fr, lb = test.load(test_ids[i : i + batch])
        nat = recipient.encode(fr, [-1])[-1].tokens
        acc["native"].append(inter_union(probe_logits(head, nat), lb))
        for name, d in fitted.items():
            tok = d["enc"].encode(fr, [-1])[-1].tokens
            acc[f"{name}/own_probe"].append(inter_union(probe_logits(d["own_head"], tok), lb))
            for m, (lm, _, _) in d["maps"].items():
                mapped = lm(tok.reshape(-1, tok.shape[-1]).float()).reshape(*tok.shape[:3], -1)
                acc[f"{name}/{m}"].append(inter_union(probe_logits(head, mapped), lb))
    cat = {k: tuple(torch.cat([p[j] for p in v]) for j in range(4)) for k, v in acc.items()}
    nat = cat["native"]
    rows = []
    for k, (inter, union, correct, labeled) in cat.items():
        donor, _, m = k.partition("/")
        row = {
            "config": k,
            "donor": "dinov2" if k == "native" else donor,
            "map": "native" if k == "native" else m,
            "miou": miou(inter, union),
            "pixel_acc": float(correct.sum() / labeled.sum()),
            "n_images": int(inter.shape[0]),
        }
        pa = bootstrap_ci((correct.double() / labeled.clamp_min(1).double()), n_boot=2000)
        row["pixel_acc_img_mean_ci"] = [pa["lo"], pa["hi"]]
        if k != "native":
            r = miou_retention_ci((inter, union), (nat[0], nat[1]))
            row.update(retention=r["retention"], retention_lo=r["lo"], retention_hi=r["hi"])
            if m in maps:
                lm, info, geo = fitted[donor]["maps"][m]
                row.update(
                    {f"geo_{x}": geo[x] for x in ("val_residual", "retrieval_top1", "mknn", "cka")}
                )
                row["map_info"] = {kk: vv for kk, vv in info.items() if kk != "val_residual_by_k"}
            else:
                row["probe_info"] = fitted[donor]["own_info"]
        rows.append(row)
    m = {
        "rows": rows,
        "native_probe": head_info,
        "grid": g,
        "n_fit": len(fit_ids),
        "n_val": len(val_ids),
        "n_test": len(test_ids),
        "seed": seed,
        "seconds": time.time() - t0,
        "note": "mIoU over classes present in the test images; retention interval is a paired "
        "bootstrap over test images",
    }
    write_metrics(out, m)
    return m


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ade-root", required=True, help="ADEChallengeData2016 folder")
    p.add_argument("--donors", nargs="+", default=["dinov3", "siglip2"])
    p.add_argument(
        "--maps",
        nargs="+",
        default=["procrustes", "ridge", "random_orthogonal", "shuffled_procrustes"],
    )
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--grid", type=int, default=32)
    p.add_argument("--n-fit", type=int, default=1000)
    p.add_argument("--n-val", type=int, default=300)
    p.add_argument("--n-test", type=int, default=None, help="default: all 2,000 val images")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--run-id", default=None)
    a = p.parse_args(argv)

    from pkw.encoders import build_encoder
    from pkw.encoders.dinov2 import DINOv2Encoder

    g = (a.grid, a.grid)
    # DINOv2 sees 448 px (32 x 14) after DINO-WM's transform at img_size 512 (512 // 16 * 14).
    recipient = DINOv2Encoder(grid=g, img_size=a.size, device=a.device)
    donors = {d: build_encoder(d, grid=g, device=a.device) for d in a.donors}
    job = {
        "exp": "e1_probe",
        "donors": a.donors,
        "maps": a.maps,
        "size": a.size,
        "grid": a.grid,
        "n_fit": a.n_fit,
        "n_val": a.n_val,
        "n_test": a.n_test,
        "seed": a.seed,
        "dataset": "ADE20K (ADEChallengeData2016)",
        "git_sha": git_sha(),
    }
    out = make_run_dir(job, run_id=a.run_id or f"ade20k_s{a.seed}_{time.strftime('%Y%m%d-%H%M%S')}")
    res = run(
        recipient,
        donors,
        a.maps,
        ADE20K(a.ade_root, "training", a.size),
        ADE20K(a.ade_root, "validation", a.size),
        out,
        a.n_fit,
        a.n_val,
        a.n_test,
        a.seed,
        device=a.device,
    )
    for r in res["rows"]:
        ret = (
            f"  retention {r['retention']:.2f} [{r['retention_lo']:.2f}, {r['retention_hi']:.2f}]"
            if "retention" in r
            else ""
        )
        print(f"{r['config']:32s} mIoU {r['miou']:.3f}  acc {r['pixel_acc']:.3f}{ret}")
    print(json.dumps({"out": str(out), "n_test": res["n_test"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
