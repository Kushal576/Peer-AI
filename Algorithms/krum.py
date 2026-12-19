"""Krum and Multi-Krum (Blanchard et al., NeurIPS 2017).

Each client update is scored by the sum of squared distances to its
n - f - 2 nearest neighbours. Honest updates sit close together, so they get
low scores; outliers sent by up to f Byzantine clients get high scores.
"""
import torch


def flatten(state_dict):
    """One vector holding every tensor of a model state dict."""
    return torch.cat([t.detach().float().reshape(-1) for t in state_dict.values()])


def krum_scores(vectors, f):
    n = len(vectors)
    if n <= 2 * f + 2:
        raise ValueError(f"Krum needs n > 2f + 2 updates (got n={n}, f={f})")
    X = torch.stack(vectors)
    dist = torch.cdist(X, X, compute_mode="donot_use_mm_for_euclid_dist") ** 2
    k = n - f - 2
    scores = []
    for i in range(n):
        others = torch.cat([dist[i, :i], dist[i, i + 1:]])
        scores.append(torch.topk(others, k, largest=False).values.sum())
    return torch.stack(scores)


def multi_krum(vectors, f, m=None):
    """Indices of the m updates with the lowest Krum scores.

    m = 1 is plain Krum. The default, m = n - f, is Multi-Krum: the selected
    updates are then averaged with FedAvg.
    """
    if m is None:
        m = len(vectors) - f
    scores = krum_scores(vectors, f)
    return torch.argsort(scores)[:m].tolist()
