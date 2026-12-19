import pytest
import torch

from Algorithms.krum import flatten, krum_scores, multi_krum
from model.base import MLP
from model.FedAVG import fed_avg


def test_fed_avg_is_the_mean():
    a = {"w": torch.tensor([1.0, 2.0]), "b": torch.tensor([0.0])}
    b = {"w": torch.tensor([3.0, 6.0]), "b": torch.tensor([4.0])}
    out = fed_avg([a, b])
    assert torch.allclose(out["w"], torch.tensor([2.0, 4.0]))
    assert torch.allclose(out["b"], torch.tensor([2.0]))


def test_fed_avg_weights_by_sample_count():
    a = {"w": torch.tensor([0.0])}
    b = {"w": torch.tensor([4.0])}
    out = fed_avg([a, b], weights=[3, 1])
    assert torch.allclose(out["w"], torch.tensor([1.0]))


def test_fed_avg_of_identical_models_changes_nothing():
    # The 2024 code added each update on top of the old global model, so
    # weights grew with every arrival. A true average must not.
    sd = MLP().state_dict()
    out = fed_avg([sd] * 4)
    for key in sd:
        assert torch.allclose(out[key], sd[key])


def test_krum_needs_enough_clients():
    vecs = [torch.zeros(3) for _ in range(4)]
    with pytest.raises(ValueError):
        krum_scores(vecs, f=1)  # n=4 is not > 2f+2=4


def test_multi_krum_drops_outliers():
    torch.manual_seed(0)
    honest = [torch.randn(50) * 0.1 for _ in range(7)]
    byzantine = [torch.randn(50) * 10 for _ in range(2)] + [torch.full((50,), 100.0)]
    selected = multi_krum(honest + byzantine, f=3)
    assert sorted(selected) == list(range(7))


def test_plain_krum_picks_one_honest_update():
    torch.manual_seed(1)
    vecs = [torch.randn(20) * 0.1 for _ in range(6)] + [torch.full((20,), -50.0)]
    (chosen,) = multi_krum(vecs, f=1, m=1)
    assert chosen < 6


def test_flatten_covers_every_parameter():
    model = MLP()
    assert flatten(model.state_dict()).numel() == sum(p.numel() for p in model.parameters())
