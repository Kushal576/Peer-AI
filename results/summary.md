# Results

Produced by `python experiments.py`. Accuracy is on the 10,000-image MNIST test set.

## Report setting: 4 nodes, FedAvg, 20 rounds

| Run | Global test acc. | Global train acc. | Best round | DP |
|---|---|---|---|---|
| fedavg_4nodes | 98.01% | 99.67% | 17 (98.13%) | off |
| fedavg_4nodes_dp_eps1 | 89.60% | 89.19% | 16 (89.83%) | ε = 1.00, δ = 1e-05, σ = 3.02, C = 1.0, q = 0.0171 |

## Byzantine nodes: 10 nodes, 10 rounds, Multi-Krum set to f = 3

| Attack | Byzantine | FedAvg | Multi-Krum + FedAvg | Byzantine updates Krum let through |
|---|---|---|---|---|
| - | 0 | 96.60% | 96.50% | 0 of 0 |
| gaussian | 1 | 58.18% | 96.48% | 0 of 10 |
| gaussian | 2 | 34.44% | 96.40% | 0 of 20 |
| gaussian | 3 | 23.38% | 96.36% | 0 of 30 |
| - | 0 | 96.60% | 96.50% | 0 of 0 |
| signflip | 1 | 94.23% | 96.48% | 0 of 10 |
| signflip | 2 | 16.21% | 96.40% | 0 of 20 |
| signflip | 3 | 9.80% | 96.36% | 0 of 30 |

Multi-Krum's accuracy is the same under both attacks because it rejected every
Byzantine update in both, so the same honest updates were averaged.
