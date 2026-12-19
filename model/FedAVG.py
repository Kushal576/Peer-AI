import torch


def fed_avg(state_dicts, weights=None):
    """Federated Averaging (McMahan et al., 2017).

    Returns the weighted mean of the given model state dicts. `weights` is
    usually the number of training samples each client used; equal weights
    are used when it is None.
    """
    if not state_dicts:
        raise ValueError("fed_avg needs at least one state dict")
    if weights is None:
        weights = [1.0] * len(state_dicts)
    if len(weights) != len(state_dicts):
        raise ValueError("one weight per state dict is required")
    total = float(sum(weights))

    averaged = {}
    for key, ref in state_dicts[0].items():
        mean = sum(sd[key].float() * (w / total) for sd, w in zip(state_dicts, weights))
        averaged[key] = mean.to(ref.dtype)
    return averaged


def validate(model, data_loader):
    """Accuracy of `model` on the batches of `data_loader`."""
    device = next(model.parameters()).device
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            correct += torch.sum(torch.argmax(out, dim=1) == y).item()
            total += x.shape[0]
    return correct / total
