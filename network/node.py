"""What a training node and the aggregating node do in the HTTP network.

Round r: the aggregator sends the global model to every training node; each
trains on its own share of MNIST and sends its weights back; once all have
arrived, the aggregator screens them with Multi-Krum (if KRUM_F is set),
averages them with FedAvg, tests the result and starts round r + 1.
"""
import json
import os
import threading

import torch
from torch.utils.data import DataLoader, TensorDataset

from Algorithms.krum import flatten, multi_krum
from model.base import MLP
from model.dp import DPConfig, epsilon_spent
from model.FedAVG import fed_avg, validate
from model.train import train_client
from network.client import send_model
from utils.data import iid_split, mnist_tensors

OPTIMIZERS = {"sgd": torch.optim.SGD, "adagrad": torch.optim.Adagrad}


def peers_from_env():
    def split(name):
        return [p for p in os.getenv(name, "").split(",") if p]
    return {"training": split("TRAINING_PEERS"), "aggregating": split("AGGREGATING_PEERS"),
            "verification": [], "other": []}


class Trainer:
    def __init__(self, peers):
        self.peers = peers
        self.index = int(os.environ["NODE_INDEX"])
        (x, y), _ = mnist_tensors(os.getenv("DATA_ROOT", "./data"))
        self.data = iid_split(x, y, len(peers["training"]))[self.index]
        self.dp_steps = 0

    def on_global_model(self, state_dict, fields):
        threading.Thread(target=self._train, args=(state_dict, fields), daemon=True).start()
        return "training started"

    def _train(self, state_dict, fields):
        params = json.loads(fields["params"])
        model = MLP()
        model.load_state_dict(state_dict)
        loader = DataLoader(self.data, batch_size=int(params["batch_size"]), shuffle=True)
        dp = None
        if params.get("dp_noise"):
            dp = DPConfig(noise_multiplier=float(params["dp_noise"]),
                          sample_rate=int(params["batch_size"]) / len(self.data),
                          clip_norm=float(params.get("dp_clip", 1.0)))
        local = train_client(loader, model, int(params["epoch"]), float(params["learning_rate"]),
                             OPTIMIZERS[params["optimizer"]], dp=dp)
        if dp:
            self.dp_steps += int(params["epoch"]) * dp.steps_per_epoch()
            eps, _ = epsilon_spent(dp.sample_rate, dp.noise_multiplier, self.dp_steps, 1e-5)
            print(f"node {self.index}: epsilon spent so far {eps:.3f} (delta=1e-5)")
        send_model(self.peers["aggregating"][0], local.state_dict(),
                   round=fields["round"], node=self.index, samples=len(self.data))


class Aggregator:
    def __init__(self, peers):
        self.peers = peers
        krum_f = os.getenv("KRUM_F", "")
        self.krum_f = int(krum_f) if krum_f else None
        _, (x, y) = mnist_tensors(os.getenv("DATA_ROOT", "./data"))
        self.test_loader = DataLoader(TensorDataset(x, y), batch_size=1000)
        self.lock = threading.Lock()
        self.round, self.rounds, self.params = 0, 0, {}
        self.expected, self.updates, self.history = [], {}, []
        self.global_model = MLP()

    def start(self, params):
        with self.lock:
            self.rounds = int(params.pop("rounds", 10))
            self.params = params
            self.round, self.updates, self.history = 1, {}, []
            torch.manual_seed(0)
            self.global_model = MLP()
        self._broadcast()

    def status(self):
        return {"round": self.round, "rounds": self.rounds, "history": self.history}

    def _broadcast(self):
        self.expected = list(self.peers["training"])
        state_dict = self.global_model.state_dict()
        for peer in self.expected:
            send_model(peer, state_dict, round=self.round, params=json.dumps(self.params))

    def on_local_model(self, state_dict, fields):
        with self.lock:
            if int(fields["round"]) != self.round:
                return "stale update ignored"
            self.updates[int(fields["node"])] = (state_dict, int(fields["samples"]))
            if len(self.updates) < len(self.expected):
                return "update stored"
            nodes = sorted(self.updates)
            sds = [self.updates[n][0] for n in nodes]
            weights = [self.updates[n][1] for n in nodes]
            keep = range(len(sds))
            if self.krum_f is not None:
                keep = sorted(multi_krum([flatten(sd) for sd in sds], self.krum_f))
            self.global_model.load_state_dict(fed_avg([sds[i] for i in keep], [weights[i] for i in keep]))
            acc = validate(self.global_model, self.test_loader)
            self.history.append({"round": self.round, "test_acc": acc, "selected_nodes": [nodes[i] for i in keep]})
            print(f"round {self.round}: global test accuracy {acc:.4f}")
            torch.save(self.global_model.state_dict(), "global_model.pth")
            with open("history.json", "w") as f:
                json.dump(self.history, f, indent=1)
            self.updates = {}
            finished = self.round >= self.rounds
            self.round += 1
        if not finished:
            threading.Thread(target=self._broadcast, daemon=True).start()
        return "round complete"
