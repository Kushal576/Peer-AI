import math

import numpy as np
import torch

from model.base import MLP
from model.dp import (clip_and_add_noise, epsilon_spent, noise_multiplier_for,
                      per_example_grads, rdp_sampled_gaussian)


def _shapes(model):
    return {k: v.shape for k, v in model.named_parameters()}


def test_per_example_grads_match_one_by_one_backward():
    torch.manual_seed(0)
    model = MLP()
    x, y = torch.randn(3, 1, 28, 28), torch.tensor([1, 4, 7])
    grads = per_example_grads(model, x, y)
    for i in range(3):
        model.zero_grad()
        torch.nn.functional.cross_entropy(model(x[i:i + 1]), y[i:i + 1]).backward()
        for name, p in model.named_parameters():
            assert torch.allclose(grads[name][i], p.grad, atol=1e-6)


def test_clipping_bounds_each_example():
    torch.manual_seed(0)
    model = MLP()
    grads = {k: v * 100 for k, v in per_example_grads(
        model, torch.randn(8, 1, 28, 28), torch.randint(0, 10, (8,))).items()}
    # With no noise and an expected batch of 1, the result is the sum of
    # clipped gradients, so its norm is at most 8 * C.
    out = clip_and_add_noise(grads, _shapes(model), clip_norm=0.5,
                             noise_multiplier=0.0, expected_batch_size=1)
    total_norm = torch.sqrt(sum(v.pow(2).sum() for v in out.values()))
    assert total_norm <= 8 * 0.5 + 1e-4


def test_noise_has_the_calibrated_spread():
    shapes = {"w": torch.Size([200_000])}
    out = clip_and_add_noise({}, shapes, clip_norm=2.0, noise_multiplier=1.5,
                             expected_batch_size=10,
                             generator=torch.Generator().manual_seed(0))
    assert abs(out["w"].std().item() - 1.5 * 2.0 / 10) < 0.003
    assert abs(out["w"].mean().item()) < 0.003


def test_rdp_without_sampling_is_the_gaussian_mechanism():
    for alpha in (2, 5, 32):
        assert math.isclose(rdp_sampled_gaussian(1.0, 1.3, alpha), alpha / (2 * 1.3 ** 2))


def test_rdp_matches_numerical_integration():
    # A_alpha = E_{z ~ N(0, s^2)} [ ((1-q) + q * N(1, s^2)(z) / N(0, s^2)(z))^alpha ]
    q, s = 0.05, 1.1
    z = np.linspace(-40, 40, 400_001)
    p0 = np.exp(-z ** 2 / (2 * s ** 2)) / (s * np.sqrt(2 * np.pi))
    ratio = np.exp((2 * z - 1) / (2 * s ** 2))
    for alpha in (2, 3, 8):
        a = np.trapezoid(p0 * ((1 - q) + q * ratio) ** alpha, z)
        assert math.isclose(rdp_sampled_gaussian(q, s, alpha), np.log(a) / (alpha - 1), rel_tol=1e-6)


def test_epsilon_grows_with_steps_and_shrinks_with_noise():
    e1, _ = epsilon_spent(0.01, 1.0, 1000, 1e-5)
    e2, _ = epsilon_spent(0.01, 1.0, 4000, 1e-5)
    e3, _ = epsilon_spent(0.01, 2.0, 1000, 1e-5)
    assert e2 > e1 > e3


def test_calibrated_sigma_meets_the_target():
    sigma = noise_multiplier_for(1.0, q=0.01, steps=2000, delta=1e-5)
    assert epsilon_spent(0.01, sigma, 2000, 1e-5)[0] <= 1.0
    assert epsilon_spent(0.01, sigma - 0.02, 2000, 1e-5)[0] > 1.0
