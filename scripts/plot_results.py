"""Render figures from archived JSON metrics without re-running a GPU job."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOURS = ["#364f6b", "#3f72af", "#7895ad", "#008378", "#b46d26", "#9b4e75"]


def read(path):
    return json.loads(path.read_bytes())


def plot_training(report, destination):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), layout="constrained", sharex=True)
    labels = ["LoRA, seed 17", "QLoRA, seed 17", "LoRA, seed 31", "LoRA, rank 4"]
    configs = ["sft", "qlora", "sft-seed31", "sft-rank4"]
    for label, config, color in zip(labels, configs, COLOURS):
        path = report / "training" / config / "metrics-step-60.json"
        if not path.exists():
            continue
        history = read(path)["log_history"]
        for ax, metric in zip(axes, ("loss", "eval_loss")):
            points = {}
            for step in history:
                if metric in step:
                    # Final evaluation reloads the best adapter and can repeat the last step.
                    points.setdefault(step["step"], step[metric])
            if points:
                ax.plot(*zip(*sorted(points.items())), marker="o", color=color, label=label, linewidth=1.6)
    for ax, name in zip(axes, ("Training loss", "Validation loss")):
        ax.set(xlabel="Optimizer step", ylabel=name, title=name, yscale="log")
        ax.grid(True, alpha=0.22)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Assistant-token cross entropy on RTX 4060 Laptop GPU")
    fig.savefig(destination / "training-loss.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_quality(report, destination):
    order = ["zero-shot", "few-shot", "constrained", "sft", "qlora", "dpo"]
    names = ["Zero-shot", "Few-shot", "Constrained", "LoRA SFT", "QLoRA SFT", "SFT + DPO"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", sharey=True)
    for index, (method, label, color) in enumerate(zip(order, names, COLOURS)):
        path = report / "tool-eval" / f"{method}.json"
        if not path.exists():
            continue
        summary = read(path)
        for ax, key in zip(axes, ("schema_compliance", "task_success")):
            ratio = summary[key]
            n, d = ratio["numerator"], ratio["denominator"]
            bar = ax.barh(index, n / d, color=color, height=0.67)
            ax.bar_label(bar, labels=[f"{n}/{d}"], padding=4, fontsize=9)
    for ax, title in zip(axes, ("First-turn schema compliance", "End-to-end task success")):
        ax.set(xlim=(0, 1.12), xlabel="Fraction of 40 frozen cases", title=title)
        ax.grid(axis="x", alpha=0.22)
    axes[0].set_yticks(range(len(names)), labels=names)
    axes[0].invert_yaxis()
    fig.savefig(destination / "tool-evaluation.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("experiments"))
    parser.add_argument("--output", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_training(args.evidence, args.output)
    plot_quality(args.evidence, args.output)


if __name__ == "__main__":
    main()
