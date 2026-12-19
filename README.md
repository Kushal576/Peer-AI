# Peer-AI: distributed training with Krum screening and differential privacy

Peer-AI trains one model across several machines that each keep their own
data. Training nodes train a copy of the model locally and send back only
the weights. An aggregating node screens those updates with Multi-Krum to
reject outliers from faulty or malicious nodes, averages the remaining ones
with FedAvg, and sends the new global model back for the next round.
Training nodes can optionally use DP-SGD (Gaussian noise on clipped
gradients) with a privacy accountant that reports the ε actually spent.

It began as a minor project at the Department of Electronics and Computer
Engineering, Pulchowk Campus (Institute of Engineering, Tribhuvan
University), in 2024. The project report describes the full design; this
repository implements the parts listed below.

## Results

All numbers come from `python experiments.py` (MNIST, MLP 784-200-200-10,
IID split). Full table: [results/summary.md](results/summary.md).

**Report setting (4 training nodes, FedAvg, 20 rounds).**

![Global and local accuracy, with and without DP](results/accuracy.png)

After 20 rounds the global model reaches **98.0%** test accuracy without
DP and **89.6%** with DP-SGD at **ε = 1** (δ = 10⁻⁵, per node, over the
whole run; σ = 3.02, clipping norm 1, expected batch 256). The DP learning
rate, 0.5, was the better of the two tried (0.1 gave 89.2%).

**Byzantine nodes (10 nodes, 10 rounds, Multi-Krum set to tolerate f = 3).**

![FedAvg vs Multi-Krum under two attacks](results/byzantine.png)

With one, two or three of ten nodes sending random weights, plain FedAvg
falls to 58%, 34% and 23%; when they send their step reversed and scaled
by 4, it falls to 94%, 16% and 10%. Multi-Krum rejected all 120 Byzantine
updates (60 per attack) and stayed at 96.4–96.5%, against 96.6% for plain
FedAvg with no attackers. That small gap is the cost of dropping three
honest updates each round when no one attacks.

## What is implemented

| Part | File | Notes |
|---|---|---|
| Model | [model/base.py](model/base.py) | MLP 784-200-200-10 |
| Local training (SGD or AdaGrad) | [model/train.py](model/train.py) | DP-SGD path when a `DPConfig` is given |
| DP-SGD and privacy accountant | [model/dp.py](model/dp.py) | Poisson sampling, per-example clipping, Gaussian noise; RDP of the sampled Gaussian mechanism (Mironov et al., 2019) converted to (ε, δ). Written by hand: no DP library. |
| FedAvg | [model/FedAVG.py](model/FedAVG.py) | Weighted mean of the round's updates (McMahan et al., 2017) |
| Krum / Multi-Krum | [Algorithms/krum.py](Algorithms/krum.py) | Blanchard et al., 2017; needs n > 2f + 2 updates |
| Training and aggregating nodes | [network/node.py](network/node.py), [network/app.py](network/app.py) | Flask over HTTP; weights only, loaded with `weights_only=True` |
| Simulator | [simulate.py](simulate.py) | Whole run in one process, with optional Byzantine nodes |
| Local network | [scripts/local_network.py](scripts/local_network.py) | 1 aggregator + N trainers as separate processes |
| Experiments | [experiments.py](experiments.py) | Re-runs everything above and redraws the figures |

### One round

1. The aggregating node sends the current global model and the training
   settings to every training node.
2. Each training node trains on its own share of the data (DP-SGD if
   enabled) and sends its weights back.
3. When all updates have arrived, the aggregator scores them with Krum
   (sum of squared distances to the n − f − 2 nearest other updates), keeps
   the n − f lowest scores, averages those with FedAvg weighted by sample
   count, and tests the result on the MNIST test set.

### Differential privacy

Each DP-SGD step samples every local example with probability q, clips
each example's gradient to L2 norm C, adds N(0, σ²C²) noise to the sum
and divides by the expected batch size qn. Given a target ε and δ, the
simulator finds the smallest σ whose total cost over all of a node's steps
stays within the target. The guarantee is per training node, for its own
data, under add/remove-one-example adjacency.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests                      # 16 unit tests, about 5 s

python simulate.py --clients 4 --rounds 10     # downloads MNIST to ./data once
python simulate.py --clients 4 --rounds 20 --batch-size 256 --lr 0.5 --dp-epsilon 1
python simulate.py --clients 10 --byzantine 3 --attack signflip --aggregator krum --krum-f 3

python scripts/local_network.py --trainers 4 --rounds 3      # real HTTP nodes on localhost
python experiments.py                                        # all results, about 20-25 min on CPU
```

### Running nodes on separate machines

On each machine, copy [.env.example](.env.example) to `.env` next to
`main.py`, set `TYPE`, `IP`, `PORT`, the peer lists and (for training nodes)
`NODE_INDEX`, then run `python main.py`. Start training by POSTing to any
node:

```bash
curl -X POST http://<node>/start_train -H 'Content-Type: application/json' \
     -d '{"optimizer": "sgd", "learning_rate": 0.05, "epoch": 1, "rounds": 10, "batch_size": 32}'
```

Add `"dp_noise": <σ>` to turn on DP-SGD; each training node prints the ε
it has spent so far. `GET /status` on the aggregator returns the history.

## Not implemented yet

These parts of the report's design are not in the code:

- **Verifier nodes and signatures.** Krum runs inside the aggregator. The
  report's separate pool of verifying nodes, which sign accepted updates,
  is not built.
- **Blockchain ledger of global models.** [network/blockchain.py](network/blockchain.py)
  is an unused coin-transaction prototype (it needs `pycryptodome`).
- **Authentication and encryption.** Nodes talk over plain HTTP without
  authentication. Use them only on a trusted network.
- **Fault tolerance within a round.** The aggregator waits for every
  trainer it sent the model to; there is no round timeout yet. Peers that
  stop answering pings are dropped from later rounds.
- **Secure aggregation** (e.g. Shamir secret sharing).
  [Algorithms/ShamirSecretShares.py](Algorithms/ShamirSecretShares.py) is a
  standalone demo on one integer.
- **5G.** The report's 5G D2D study (throughput and delay against distance)
  is in the report only; this repository has no 5G simulation code.
- **Measured speed-up over centralized training** and non-IID data.
- The React interface in [frontend/](frontend/) is not yet wired to the
  current API.

[Algorithms/ByzantineTolerance.py](Algorithms/ByzantineTolerance.py) and
[Algorithms/LinkedList.py](Algorithms/LinkedList.py) are an earlier prototype
of the verification step; training uses [Algorithms/krum.py](Algorithms/krum.py).

## References

- Blanchard, El Mhamdi, Guerraoui, Stainer. *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent.* NeurIPS 2017.
- McMahan, Moore, Ramage, Hampson, Agüera y Arcas. *Communication-Efficient Learning of Deep Networks from Decentralized Data.* AISTATS 2017.
- Abadi, Chu, Goodfellow, McMahan, Mironov, Talwar, Zhang. *Deep Learning with Differential Privacy.* CCS 2016.
- Mironov, Talwar, Zhang. *Rényi Differential Privacy of the Sampled Gaussian Mechanism.* arXiv:1908.10530, 2019.
- Shayan, Fung, Yoon, Beschastnikh. *Biscotti: A Ledger for Private and Secure Peer-to-Peer Machine Learning.* arXiv:1811.09904, 2018.

## Citation

If you use Peer-AI, please cite the original project report and acknowledge
the Department of Electronics and Computer Engineering, Pulchowk Campus,
Institute of Engineering.
