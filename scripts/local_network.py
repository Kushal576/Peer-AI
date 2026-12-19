"""Start a PeerAI network on this machine and run a few rounds over HTTP.

One aggregating node (port 8000) and N training nodes (8001...) run as
separate processes, each in its own folder under runs/local_network/.

Example:
    python scripts/local_network.py --trainers 4 --rounds 3
    python scripts/local_network.py --trainers 5 --krum-f 1
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parent.parent


def wait_until_up(addresses, timeout=60):
    deadline = time.time() + timeout
    for addr in addresses:
        while True:
            try:
                if requests.get(f"http://{addr}/ping", timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            if time.time() > deadline:
                raise RuntimeError(f"{addr} did not start")
            time.sleep(0.5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trainers", type=int, default=4)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--krum-f", default="", help="screen updates with Multi-Krum for this many Byzantine nodes")
    p.add_argument("--dp-noise", type=float, help="DP-SGD noise multiplier on every training node")
    p.add_argument("--timeout", type=int, default=900)
    args = p.parse_args()

    aggregator = "127.0.0.1:8000"
    trainers = [f"127.0.0.1:{8001 + i}" for i in range(args.trainers)]
    base_env = dict(os.environ, TRAINING_PEERS=",".join(trainers), AGGREGATING_PEERS=aggregator,
                    IP="127.0.0.1", DATA_ROOT=str(REPO / "data"), KRUM_F=str(args.krum_f))
    roles = [("aggregating", aggregator, None)] + [("training", t, i) for i, t in enumerate(trainers)]

    procs = []
    try:
        for role, addr, index in roles:
            folder = REPO / "runs" / "local_network" / (f"node_{index}" if role == "training" else "aggregator")
            folder.mkdir(parents=True, exist_ok=True)
            env = dict(base_env, TYPE=role, PORT=addr.split(":")[1], NODE_INDEX=str(index or 0))
            log = open(folder / "node.log", "w")
            procs.append(subprocess.Popen([sys.executable, str(REPO / "main.py")], cwd=folder, env=env,
                                          stdout=log, stderr=subprocess.STDOUT))
        wait_until_up([aggregator] + trainers)

        params = {"optimizer": "sgd", "learning_rate": 0.05, "epoch": 1, "batch_size": 32, "rounds": args.rounds}
        if args.dp_noise:
            params["dp_noise"] = args.dp_noise
        # Ask a training node, so the request is passed on to the aggregator as in the 2024 design.
        print(requests.post(f"http://{trainers[0]}/start_train", json=params, timeout=30).json())

        deadline = time.time() + args.timeout
        seen = 0
        while time.time() < deadline:
            history = requests.get(f"http://{aggregator}/status", timeout=10).json()["history"]
            for h in history[seen:]:
                print(f"round {h['round']}: global test accuracy {h['test_acc']:.4f}, "
                      f"updates kept from nodes {h['selected_nodes']}")
            seen = len(history)
            if seen >= args.rounds:
                break
            time.sleep(2)
        else:
            sys.exit("timed out; see runs/local_network/*/node.log")

        accs = [h["test_acc"] for h in history]
        print(json.dumps({"rounds": seen, "first": accs[0], "last": accs[-1]}))
        if accs[-1] <= accs[0] and seen > 1:
            sys.exit("global accuracy did not improve: the model is not reaching the trainers")
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            proc.wait(timeout=10)


if __name__ == "__main__":
    main()
