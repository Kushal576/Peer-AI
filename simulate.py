"""Simulate a PeerAI training run in one process.

N training nodes each hold an IID share of MNIST and train the MLP locally
(optionally with DP-SGD). The aggregator screens the updates with Multi-Krum
(optional) and averages the survivors with FedAvg. Some nodes can be made
Byzantine to test the screening.

Example:
    python simulate.py --clients 10 --byzantine 2 --attack signflip --aggregator krum --krum-f 3
"""
import argparse
import json
import time

import torch
from torch.utils.data import DataLoader, TensorDataset

from Algorithms.krum import flatten, multi_krum
from model.base import MLP
from model.dp import DPConfig, epsilon_spent, noise_multiplier_for
from model.FedAVG import fed_avg, validate
from model.train import train_client
from utils.data import iid_split, mnist_tensors

OPTIMIZERS = {"sgd": torch.optim.SGD, "adagrad": torch.optim.Adagrad}
ATTACKS = ("none", "gaussian", "signflip")


def byzantine_update(attack, global_sd, honest_sd, gen):
    """What a Byzantine node sends instead of its honest update."""
    if attack == "gaussian":  # random weights, std 1
        return {k: torch.randn(v.shape, generator=gen) for k, v in global_sd.items()}
    if attack == "signflip":  # the honest step reversed and scaled by 4
        return {k: global_sd[k] - 4.0 * (honest_sd[k] - global_sd[k]) for k in global_sd}
    raise ValueError(f"unknown attack {attack!r}")


def run(clients=4, rounds=10, local_epochs=1, batch_size=32, lr=0.05, optimizer="sgd",
        aggregator="fedavg", krum_f=0, byzantine=0, attack="none",
        dp_epsilon=None, dp_delta=1e-5, dp_clip=1.0, seed=0, data_root="./data", log=print):
    if byzantine and attack == "none":
        raise ValueError("Byzantine nodes need an attack")
    config = {k: v for k, v in locals().items() if k != "log"}
    torch.manual_seed(seed)

    (x_tr, y_tr), (x_te, y_te) = mnist_tensors(data_root)
    shards = iid_split(x_tr, y_tr, clients, seed)
    loaders = [DataLoader(s, batch_size=batch_size, shuffle=True) for s in shards]
    test_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=1000)
    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=1000)

    dp, dp_report = None, None
    if dp_epsilon is not None:
        # batch_size becomes the expected size of a Poisson-sampled batch.
        q = batch_size / len(shards[0])
        steps = rounds * local_epochs * round(1 / q)
        sigma = noise_multiplier_for(dp_epsilon, q, steps, dp_delta)
        dp = DPConfig(noise_multiplier=sigma, sample_rate=q, clip_norm=dp_clip)
        eps, order = epsilon_spent(q, sigma, steps, dp_delta)
        dp_report = {"noise_multiplier": sigma, "sample_rate": q, "clip_norm": dp_clip,
                     "steps_per_node": steps, "epsilon": eps, "delta": dp_delta, "rdp_order": order}
        log(f"DP-SGD: sigma={sigma:.2f}, q={q:.4f}, {steps} steps per node -> "
            f"epsilon={eps:.3f} at delta={dp_delta}")

    byzantine_ids = set(range(clients - byzantine, clients))
    gen = torch.Generator().manual_seed(seed + 1)
    global_model = MLP()
    history = []
    for r in range(1, rounds + 1):
        start = time.time()
        updates, weights, local = [], [], []
        global_sd = {k: v.clone() for k, v in global_model.state_dict().items()}
        for c in range(clients):
            model = train_client(loaders[c], global_model, local_epochs, lr, OPTIMIZERS[optimizer], dp=dp)
            sd = model.state_dict()
            if c in byzantine_ids:
                sd = byzantine_update(attack, global_sd, sd, gen)
            else:
                local.append({"node": c, "train_acc": validate(model, loaders[c]),
                              "test_acc": validate(model, test_loader)})
            updates.append(sd)
            weights.append(len(shards[c]))

        selected = list(range(clients))
        if aggregator == "krum":
            selected = sorted(multi_krum([flatten(u) for u in updates], krum_f))
        global_model.load_state_dict(fed_avg([updates[i] for i in selected],
                                             [weights[i] for i in selected]))
        record = {"round": r, "test_acc": validate(global_model, test_loader),
                  "train_acc": validate(global_model, train_loader), "local": local,
                  "selected": selected, "seconds": round(time.time() - start, 2)}
        history.append(record)
        dropped = sorted(set(range(clients)) - set(selected))
        log(f"round {r:3d}  global test {record['test_acc']:.4f}  train {record['train_acc']:.4f}"
            + (f"  dropped {dropped}" if aggregator == "krum" else ""))
    return {"config": config, "dp": dp_report, "history": history}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clients", type=int, default=4)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--optimizer", choices=OPTIMIZERS, default="sgd")
    p.add_argument("--aggregator", choices=("fedavg", "krum"), default="fedavg")
    p.add_argument("--krum-f", type=int, default=0, help="Byzantine nodes Krum is set to tolerate")
    p.add_argument("--byzantine", type=int, default=0, help="number of Byzantine nodes")
    p.add_argument("--attack", choices=ATTACKS, default="none")
    p.add_argument("--dp-epsilon", type=float, help="turn on DP-SGD with this total epsilon per node")
    p.add_argument("--dp-delta", type=float, default=1e-5)
    p.add_argument("--dp-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the run as JSON to this path")
    args = vars(p.parse_args())
    out = args.pop("out")
    result = run(**args)
    if out:
        with open(out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
