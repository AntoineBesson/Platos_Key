import logging

import pytest
import torch

from pkw.encoders import base
from pkw.encoders.base import GridMatcher, center_crop, recipient_grid, resize_short_side


def test_recipient_grid_falls_back_to_s1_reading_while_todo(tmp_path, caplog):
    p = tmp_path / "recipient.yaml"
    p.write_text("model_id: TODO\npatch_grid: TODO\n")
    with caplog.at_level(logging.WARNING):
        assert recipient_grid(p) == (14, 14)
    assert "no frozen patch_grid" in caplog.text


def test_recipient_grid_reads_frozen_value(tmp_path):
    p = tmp_path / "recipient.yaml"
    p.write_text("patch_grid: [16, 16]\n")
    assert recipient_grid(p) == (16, 16)


def test_repo_recipient_yaml_is_readable():
    assert recipient_grid() == (14, 14)


def test_center_crop_and_short_side():
    x = torch.arange(2 * 3 * 6 * 10, dtype=torch.float32).reshape(2, 3, 6, 10)
    c = center_crop(x, 6)
    assert c.shape == (2, 3, 6, 6)
    assert torch.equal(c, x[..., :, 2:8])
    assert resize_short_side(x, 3).shape == (2, 3, 3, 5)


def test_resize_matches_torchvision():
    tv = pytest.importorskip("torchvision.transforms")
    x = torch.rand(2, 3, 224, 224)
    ours = resize_short_side(x, 196)
    theirs = tv.Resize(196)(x)
    assert torch.allclose(ours, theirs, atol=1e-6)
    y = torch.rand(1, 3, 240, 320)
    assert torch.allclose(
        center_crop(resize_short_side(y, 224), 224),
        tv.CenterCrop(224)(tv.Resize(224)(y)),
        atol=1e-6,
    )


def test_grid_matcher_identity_when_grids_match():
    m = GridMatcher("x", (14, 14))
    t = torch.randn(2, 196, 8)
    g = m(t, (14, 14))
    assert g.shape == (2, 14, 14, 8) and not m.resized
    assert torch.equal(g.reshape(2, 196, 8), t)


def test_grid_matcher_resizes_and_warns_once(caplog):
    m = GridMatcher("x", (14, 14))
    const = torch.full((1, 256, 4), 3.0)
    with caplog.at_level(logging.WARNING):
        g = m(const, (16, 16))
        m(const, (16, 16))
    assert g.shape == (1, 14, 14, 4) and m.resized
    assert torch.allclose(g, torch.full_like(g, 3.0))  # constant field stays constant
    assert caplog.text.count("bilinearly resizing") == 1


def test_grid_matcher_rejects_bad_token_count():
    with pytest.raises(ValueError):
        GridMatcher("x", (14, 14))(torch.randn(1, 195, 4), (14, 14))


def test_check_layers():
    base.check_layers([-1, 0, 2], depth=3)
    for bad in ([3], [-2], []):
        with pytest.raises(ValueError):
            base.check_layers(bad, depth=3)


def test_check_frames_rejects_float_and_bad_shape():
    with pytest.raises(TypeError):
        base.check_frames(torch.zeros(1, 3, 8, 8))
    with pytest.raises(ValueError):
        base.check_frames(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
