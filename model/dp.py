"""Differentially private SGD with the Gaussian mechanism, written by hand.

Each training step (Abadi et al., CCS 2016):
  1. Poisson sampling: every local example joins the batch with probability q.
  2. Per-example gradients, each clipped to L2 norm at most C.
  3. Gaussian noise N(0, (sigma * C)^2) added to the sum of clipped gradients.
  4. Division by the expected batch size q * n, then a normal optimizer step.

The privacy cost is tracked with Renyi differential privacy (RDP) for the
sampled Gaussian mechanism (Mironov, Talwar and Zhang, 2019), composed over
all steps and converted to (epsilon, delta). No DP library is used: torch
only supplies autograd and standard normal random numbers.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

DEFAULT_ORDERS = list(range(2, 257))


@dataclass
class DPConfig:
    noise_multiplier: float  # sigma: noise std is sigma * clip_norm
    sample_rate: float       # q: chance that an example joins a batch
    clip_norm: float = 1.0   # C: largest L2 norm of one example's gradient

    def steps_per_epoch(self):
        return max(1, round(1 / self.sample_rate))


def per_example_grads(model, x, y):
    """Gradient of the loss of each example separately: {name: [B, *shape]}."""
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss_one(p, xi, yi):
        out = functional_call(model, p, (xi.unsqueeze(0),))
        return F.cross_entropy(out, yi.unsqueeze(0))

    return vmap(grad(loss_one), in_dims=(None, 0, 0))(params, x, y)


def clip_and_add_noise(grads, param_shapes, clip_norm, noise_multiplier,
                       expected_batch_size, generator=None):
    """Clip each example's gradient to clip_norm, sum, add Gaussian noise, and
    divide by the expected batch size. An empty batch still gets noise."""
    if grads:
        b = next(iter(grads.values())).shape[0]
        sq = sum(g.reshape(b, -1).pow(2).sum(dim=1) for g in grads.values())
        scale = (clip_norm / (sq.sqrt() + 1e-12)).clamp(max=1.0)
    noisy = {}
    for name, shape in param_shapes.items():
        if grads:
            total = torch.einsum("b,b...->...", scale, grads[name])
        else:
            total = torch.zeros(shape)
        noise = torch.randn(shape, generator=generator, device=total.device)
        noisy[name] = (total + noise * noise_multiplier * clip_norm) / expected_batch_size
    return noisy


def _log_add(a, b):
    if a == -math.inf:
        return b
    hi, lo = max(a, b), min(a, b)
    return hi + math.log1p(math.exp(lo - hi))


def rdp_sampled_gaussian(q, sigma, alpha):
    """RDP of one step of the sampled Gaussian mechanism at integer order alpha.

    A_alpha = sum_k C(alpha, k) (1-q)^(alpha-k) q^k exp((k^2 - k) / (2 sigma^2))
    and the RDP is log(A_alpha) / (alpha - 1).
    """
    if q == 0:
        return 0.0
    if q == 1.0:
        return alpha / (2 * sigma ** 2)
    log_a = -math.inf
    for k in range(alpha + 1):
        log_coef = math.lgamma(alpha + 1) - math.lgamma(k + 1) - math.lgamma(alpha - k + 1)
        term = log_coef + k * math.log(q) + (alpha - k) * math.log(1 - q) + (k * k - k) / (2 * sigma ** 2)
        log_a = _log_add(log_a, term)
    return log_a / (alpha - 1)


def epsilon_spent(q, sigma, steps, delta, orders=DEFAULT_ORDERS):
    """(epsilon, best order) after `steps` steps, for the given delta."""
    best = (math.inf, None)
    for alpha in orders:
        eps = steps * rdp_sampled_gaussian(q, sigma, alpha) + math.log(1 / delta) / (alpha - 1)
        best = min(best, (eps, alpha))
    return best


def noise_multiplier_for(target_epsilon, q, steps, delta):
    """Smallest sigma (to 0.01) whose total epsilon stays within the target."""
    lo, hi = 0.3, 50.0
    if epsilon_spent(q, hi, steps, delta)[0] > target_epsilon:
        raise ValueError("target epsilon too small for these settings")
    while hi - lo > 0.01:
        mid = (lo + hi) / 2
        if epsilon_spent(q, mid, steps, delta)[0] > target_epsilon:
            lo = mid
        else:
            hi = mid
    return hi
