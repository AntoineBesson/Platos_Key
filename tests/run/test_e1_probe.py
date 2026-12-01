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
