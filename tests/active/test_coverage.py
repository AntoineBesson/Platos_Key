"""Pixels seen: known answers for full-scene and quadrant glimpses."""

import torch

from pkw.active.coverage import Coverage, boxes_px


def test_boxes():
    b = boxes_px(torch.tensor([[0.0, 0.0], [-0.5, 0.5]]), torch.tensor([1.0, 0.5]), 224)
    assert b.tolist() == [[0, 0, 224, 224], [0, 112, 112, 224]]


def test_full_scene_then_quadrant():
    cov = Coverage(1, side=224, glimpse_px=128)
    cov.add(torch.zeros(1, 2), torch.ones(1))
    assert cov.coverage().item() == 1.0
    full = (128 / 224) ** 2
    assert abs(cov.pixels_seen().item() - full) < 1e-6
    cov.add(torch.tensor([[-0.5, -0.5]]), torch.tensor([0.5]))  # 112 px crop, 128 px glimpse
    assert abs(cov.pixels_seen().item() - (0.25 + 0.75 * full)) < 1e-6
    for r, c in ((-0.5, 0.5), (0.5, -0.5), (0.5, 0.5)):
        cov.add(torch.tensor([[r, c]]), torch.tensor([0.5]))
    assert abs(cov.pixels_seen().item() - 1.0) < 1e-6


def test_small_glimpse_area_only():
    cov = Coverage(2, side=100, glimpse_px=10)
    cov.add(torch.tensor([[-0.5, -0.5], [0.0, 0.0]]), torch.tensor([0.5, 0.1]))
    assert torch.allclose(cov.coverage(), torch.tensor([0.25, 0.01]))
    # 50 px crop sampled by 10 px: density 0.04 on a quarter; 10 px crop: density 1 on 1%
    assert torch.allclose(cov.pixels_seen(), torch.tensor([0.25 * 0.04, 0.01]))
