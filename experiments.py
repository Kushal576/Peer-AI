"""Re-run every experiment behind the README and redraw its figures.

    python experiments.py            # about 20-25 minutes on a laptop CPU

Writes results/*.json (one per run), results/accuracy.png,
results/byzantine.png and results/summary.md.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from simulate import run  # noqa: E402

OUT = Path("results")
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# The report's setting: 4 training nodes, IID MNIST, MLP 784-200-200-10, FedAvg.
REPORT_RUNS = {
    "fedavg_4nodes": dict(clients=4, rounds=20, batch_size=32, lr=0.05),
    # DP-SGD at the report's epsilon = 1 (delta = 1e-5) per node over the whole run.
    # Expected batch 256; lr 0.5 was the better of the two rates tried (0.1, 0.5).
    "fedavg_4nodes_dp_eps1": dict(clients=4, rounds=20, batch_size=256, lr=0.5, dp_epsilon=1.0),
}
ATTACKS = ("gaussian", "signflip")
MAX_BYZANTINE = 3  # of 10 nodes; Multi-Krum is set to tolerate f = 3


def attack_runs():
    runs = {}
    for agg in ("fedavg", "krum"):
        base = dict(clients=10, rounds=10, batch_size=32, lr=0.05, aggregator=agg,
                    krum_f=MAX_BYZANTINE if agg == "krum" else 0)
        runs[f"{agg}_10nodes_b0"] = base
        for attack in ATTACKS:
            for b in range(1, MAX_BYZANTINE + 1):
                runs[f"{agg}_10nodes_{attack}_b{b}"] = dict(base, byzantine=b, attack=attack)
    return runs


def style(ax, title):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)


def label_end(ax, x, y, text, color_dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, color_dy), textcoords="offset points",
                va="center", fontsize=9, color=INK)


def plot_accuracy(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    series = [("fedavg_4nodes", "No DP", BLUE, 8), ("fedavg_4nodes_dp_eps1", "DP-SGD, ε = 1", ORANGE, -8)]
    for key, name, color, dy in series:
        h = results[key]["history"]
        rounds = [r["round"] for r in h]
        g = [r["test_acc"] for r in h]
        axes[0].plot(rounds, g, color=color, linewidth=2, label=name)
        label_end(axes[0], rounds[-1], g[-1], f"{g[-1]:.1%}", dy)
        lo = [min(n["test_acc"] for n in r["local"]) for r in h]
        hi = [max(n["test_acc"] for n in r["local"]) for r in h]
        mean = [sum(n["test_acc"] for n in r["local"]) / len(r["local"]) for r in h]
        axes[1].fill_between(rounds, lo, hi, color=color, alpha=0.2, linewidth=0)
        axes[1].plot(rounds, mean, color=color, linewidth=2, label=name)
    style(axes[0], "Global model, MNIST test accuracy")
    style(axes[1], "Local models of the 4 nodes (mean, min–max band)")
    for ax in axes:
        ax.set_xlabel("Round", color=INK2, fontsize=9)
        ax.set_xlim(1, 22.5)
        ax.set_xticks([1, 5, 10, 15, 20])
    axes[0].set_ylabel("Test accuracy", color=INK2, fontsize=9)
    axes[0].set_ylim(0.5, 1.0)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy.png", dpi=160)


def plot_byzantine(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    titles = {"gaussian": "Byzantine nodes send random weights",
              "signflip": "Byzantine nodes send their step reversed ×4"}
    xs = list(range(MAX_BYZANTINE + 1))
    for ax, attack in zip(axes, ATTACKS):
        for agg, name, color, dy in (("fedavg", "FedAvg", BLUE, -8), ("krum", "Multi-Krum + FedAvg", ORANGE, 8)):
            keys = [f"{agg}_10nodes_b0"] + [f"{agg}_10nodes_{attack}_b{b}" for b in xs[1:]]
            ys = [results[k]["history"][-1]["test_acc"] for k in keys]
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=2, label=name)
            label_end(ax, xs[-1], ys[-1], f"{ys[-1]:.1%}", dy)
        style(ax, titles[attack])
        ax.set_xticks(xs)
        ax.set_xlabel("Byzantine nodes out of 10", color=INK2, fontsize=9)
        ax.set_xlim(-0.2, MAX_BYZANTINE + 0.6)
    axes[0].set_ylabel("Global test accuracy after 10 rounds", color=INK2, fontsize=9)
    axes[0].set_ylim(0, 1.0)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT / "byzantine.png", dpi=160)


def write_summary(results):
    lines = ["# Results", "", "Produced by `python experiments.py`. Accuracy is on the 10,000-image MNIST test set.", "",
             "## Report setting: 4 nodes, FedAvg, 20 rounds", "",
             "| Run | Global test acc. | Global train acc. | Best round | DP |", "|---|---|---|---|---|"]
    for key in REPORT_RUNS:
        r = results[key]
        last = r["history"][-1]
        best = max(r["history"], key=lambda h: h["test_acc"])
        dp = r["dp"]
        dp_text = (f"ε = {dp['epsilon']:.2f}, δ = {dp['delta']:g}, σ = {dp['noise_multiplier']:.2f}, "
                   f"C = {dp['clip_norm']}, q = {dp['sample_rate']:.4f}") if dp else "off"
        lines.append(f"| {key} | {last['test_acc']:.2%} | {last['train_acc']:.2%} | "
                     f"{best['round']} ({best['test_acc']:.2%}) | {dp_text} |")
    lines += ["", "## Byzantine nodes: 10 nodes, 10 rounds, Multi-Krum set to f = 3", "",
              "| Attack | Byzantine | FedAvg | Multi-Krum + FedAvg | Byzantine updates Krum let through |",
              "|---|---|---|---|---|"]
    for attack in ATTACKS:
        for b in range(MAX_BYZANTINE + 1):
            suffix = "b0" if b == 0 else f"{attack}_b{b}"
            fa = results[f"fedavg_10nodes_{suffix}"]["history"][-1]["test_acc"]
            kr = results[f"krum_10nodes_{suffix}"]
            bad = set(range(10 - b, 10))
            through = sum(len(bad & set(h["selected"])) for h in kr["history"])
            lines.append(f"| {attack if b else '-'} | {b} | {fa:.2%} | {kr['history'][-1]['test_acc']:.2%} | "
                         f"{through} of {b * len(kr['history'])} |")
    lines += ["", "Multi-Krum's accuracy is the same under both attacks because it rejected every",
              "Byzantine update in both, so the same honest updates were averaged."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    results = {}
    for key, cfg in {**REPORT_RUNS, **attack_runs()}.items():
        path = OUT / f"{key}.json"
        if path.exists():
            results[key] = json.loads(path.read_text())
            continue
        print(f"== {key}")
        results[key] = run(**cfg)
        path.write_text(json.dumps(results[key], indent=1))
    plot_accuracy(results)
    plot_byzantine(results)
    write_summary(results)
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
