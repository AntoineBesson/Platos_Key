import torch

from pkw.types import Encoder, LatentMap, TokenGrid, WorldModel


def test_tokengrid_holds_shapes():
    g = TokenGrid(tokens=torch.zeros(2, 16, 16, 384), cls=None, model_id="dinov2_vits14", layer=-1)
    assert g.tokens.shape == (2, 16, 16, 384)
    assert g.cls is None and g.layer == -1


class _IdentityMap:
    name = "identity"

    def fit(self, X, Y):
        return self

    def __call__(self, X):
        return X

    def state_dict(self):
        return {}


class _DummyEncoder:
    model_id = "dummy"
    dim = 8

    def encode(self, frames, layers):
        b = frames.shape[0]
        return {
            L: TokenGrid(torch.zeros(b, 2, 2, self.dim), None, self.model_id, L) for L in layers
        }


class _DummyWM:
    def encode_native(self, frames):
        return TokenGrid(torch.zeros(frames.shape[0], 2, 2, 8), None, "dummy", -1)

    def rollout(self, z0, actions):
        return [z0 for _ in range(actions.shape[1])]

    def plan(self, z0, z_goal, cfg):
        return {"success": False}


def test_protocols_are_structural():
    assert isinstance(_IdentityMap(), LatentMap)
    assert isinstance(_DummyEncoder(), Encoder)
    assert isinstance(_DummyWM(), WorldModel)


def test_dummy_encoder_contract():
    frames = torch.zeros(3, 3, 32, 32, dtype=torch.uint8)
    out = _DummyEncoder().encode(frames, layers=[-1, 6])
    assert set(out) == {-1, 6}
    assert out[6].tokens.shape == (3, 2, 2, 8)
