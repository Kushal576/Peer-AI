import torch, random, numpy as np
import copy
from .base import MLP
from .dp import clip_and_add_noise, per_example_grads
# set random seeds
np.random.seed(0)
torch.manual_seed(0)
random.seed(0)

# set device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("| using device:", device)

criterion = torch.nn.CrossEntropyLoss()


def train_client(training_data, global_model, num_local_epochs, lr,
                 optim: torch.optim.Optimizer = torch.optim.SGD, dp=None) -> MLP:
    """Train a copy of global_model on this client's data.

    training_data is a DataLoader. With dp (a model.dp.DPConfig) the client
    runs DP-SGD instead: Poisson-sampled batches, clipped per-example
    gradients and Gaussian noise; the DataLoader must wrap a TensorDataset.
    """
    local_model = copy.deepcopy(global_model)
    local_model = local_model.to(device)
    local_model.train()

    optimizer = optim(local_model.parameters(), lr=lr)

    if dp is not None:
        _train_dp(local_model, optimizer, training_data.dataset.tensors, num_local_epochs, dp)
        return local_model

    for epoch in range(num_local_epochs):
        for (i, (x,y)) in enumerate(training_data):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            out = local_model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
    return local_model


def _train_dp(model, optimizer, tensors, num_local_epochs, dp):
    x_all, y_all = tensors
    n = len(x_all)
    shapes = {k: v.shape for k, v in model.named_parameters()}
    for _ in range(num_local_epochs * dp.steps_per_epoch()):
        mask = torch.rand(n) < dp.sample_rate
        x, y = x_all[mask].to(device), y_all[mask].to(device)
        grads = per_example_grads(model, x, y) if len(x) else {}
        noisy = clip_and_add_noise(grads, shapes, dp.clip_norm, dp.noise_multiplier,
                                   expected_batch_size=dp.sample_rate * n)
        optimizer.zero_grad()
        for name, p in model.named_parameters():
            p.grad = noisy[name].to(p.device)
        optimizer.step()
