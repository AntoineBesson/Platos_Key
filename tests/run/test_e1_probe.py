"""Segmentation stitching test (e1_probe) on a synthetic ADE20K-layout dataset, tiny encoders."""

from __future__ import annotations

import pytest
import torch
from enc_fixtures import TinyHubDinov2
from torchvision.io import write_jpeg, write_png

from pkw.encoders.dinov2 import DINOv2Encoder
from pkw.run.e1_probe import (
    ADE20K,
    IGNORE,
    inter_union,
    miou,
    patch_labels,
    run,
)

COLORS = torch.tensor([[230, 20, 20], [20, 230, 20], [20, 20, 230], [230, 230, 20]])


def _fake_ade(root, split, n, seed):
    """Images of 2 x 2 colored quadrants; class = color index + 1 (0 = unlabeled border)."""
    g = torch.Generator().manual_seed(seed)
    (root / "images" / split).mkdir(parents=True)
    (root / "annotations" / split).mkdir(parents=True)
    for i in range(n):
        cls = torch.randint(0, 4, (2, 2), generator=g)
        lab = cls.repeat_interleave(40, 0).repeat_interleave(40, 1) + 1  # 80 x 80
        lab[:, :4] = 0
        img = COLORS[lab.clamp_min(1) - 1].permute(2, 0, 1).to(torch.uint8)
        write_jpeg(img, str(root / "images" / split / f"img_{i:04d}.jpg"), quality=95)
        write_png(lab[None].to(torch.uint8), str(root / "annotations" / split / f"img_{i:04d}.png"))


def test_patch_labels_majority_and_ignore():
    lab = torch.full((1, 4, 4), IGNORE)
    lab[0, :2, :2] = 3
    lab[0, 0, 2] = 5  # one labeled pixel of four: below half -> IGNORE
    out = patch_labels(lab, 2)
    assert out.tolist() == [[[3, IGNORE], [IGNORE, IGNORE]]]


def test_miou_known_answer():
    labels = torch.tensor([[[0, 0], [1, 1]]])
    logits = torch.zeros(1, 150, 2, 2)
    logits[0, 0] = 1.0  # predicts class 0 everywhere
    i, u, c, n = inter_union(logits, labels)
    # class 0: I = 2, U = 4; class 1: I = 0, U = 2 -> mIoU = (0.5 + 0) / 2
    assert miou(i, u) == pytest.approx(0.25)
    assert int(c) == 2 and int(n) == 4


def test_ade_loader_crops_square(tmp_path):
    _fake_ade(tmp_path, "training", 2, 0)
    fr, lb = ADE20K(tmp_path, "training", size=64).load([0, 1])
    assert fr.shape == (2, 3, 64, 64) and fr.dtype == torch.uint8
    assert lb.shape == (2, 64, 64) and lb.min() >= IGNORE and lb.max() <= 3


def test_same_encoder_as_donor_keeps_the_probe_and_floors_lose_it(tmp_path):
    _fake_ade(tmp_path, "training", 40, 0)
    _fake_ade(tmp_path, "validation", 12, 1)
    torch.manual_seed(0)
    base = TinyHubDinov2(dim=16)
    rec = DINOv2Encoder(model=base, grid=(4, 4), img_size=64, device="cpu")
    twin = DINOv2Encoder(model=base, grid=(4, 4), img_size=64, device="cpu")
    m = run(
        rec,
        {"twin": twin},
        ["procrustes", "random_orthogonal"],
        ADE20K(tmp_path, "training", 64),
        ADE20K(tmp_path, "validation", 64),
        tmp_path / "out",
        n_fit=30,
        n_val=10,
        epochs=300,
        lr=3e-2,
        batch=8,
    )
    rows = {r["config"]: r for r in m["rows"]}
    assert rows["native"]["miou"] > 0.5  # colors are linearly decodable
    assert rows["twin/procrustes"]["retention"] == pytest.approx(1.0, abs=0.05)
    assert rows["twin/own_probe"]["retention"] == pytest.approx(1.0, abs=0.05)
    assert rows["twin/random_orthogonal"]["retention"] < 0.8
    assert rows["twin/procrustes"]["geo_retrieval_top1"] > 0.9
    assert (tmp_path / "out" / "metrics.json").exists()


def _onehot_reference(logits, labels):
    up = torch.nn.functional.interpolate(
        logits.float(), size=labels.shape[-2:], mode="bilinear", align_corners=False
    )
    pred = up.argmax(1)
    valid = labels != IGNORE
    b, C = labels.shape[0], logits.shape[1]
    p = torch.where(valid, pred, torch.full_like(pred, C)).reshape(b, -1)
    t = torch.where(valid, labels, torch.full_like(labels, C)).reshape(b, -1)
    oh_p = torch.nn.functional.one_hot(p, C + 1)[..., :C]
    oh_t = torch.nn.functional.one_hot(t, C + 1)[..., :C]
    return (oh_p & oh_t).sum(1), (oh_p | oh_t).sum(1)


def test_inter_union_matches_onehot_reference_across_chunks():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(5, 150, 4, 4, generator=g)
    labels = torch.randint(-1, 150, (5, 16, 16), generator=g)
    labels[labels < 0] = IGNORE
    ref_i, ref_u = _onehot_reference(logits, labels)
    i, u, c, n = inter_union(logits, labels, chunk=2)
    assert torch.equal(i, ref_i) and torch.equal(u, ref_u)
    assert torch.equal(n, (labels != IGNORE).reshape(5, -1).sum(1))
    assert torch.equal(c, i.sum(1))


def test_patch_labels_chunks_agree_and_stay_small():
    g = torch.Generator().manual_seed(1)
    lab = torch.randint(-1, 150, (7, 32, 32), generator=g)
    lab[lab < 0] = IGNORE
    assert torch.equal(patch_labels(lab, 4, chunk=2), patch_labels(lab, 4, chunk=100))
    # 200 ADE-sized images: the old one-hot needed ~63 GB here
    big = torch.zeros(200, 512, 512, dtype=torch.long)
    assert patch_labels(big, 32).shape == (200, 32, 32)
