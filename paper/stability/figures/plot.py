"""Rebuild the paper figure from validated paired outcomes."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "experiments/optimizers/stability/results"


def plot():
    df = pd.read_csv(OUT / "audits.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.95), sharex=True, sharey=True)
    for ax, task, label in zip(
        axes, ["cifar10", "fashion"], ["CIFAR-10", "Fashion-MNIST"], strict=True
    ):
        for i, (arm, color) in enumerate(
            [("stable", "#00766a"), ("short", "#a14515"), ("random", "#335781")]
        ):
            rows = df[(df.task == task) & (df.policy == arm)]
            by_seed = 100 * rows.groupby("seed").persistent.mean()
            if len(by_seed) != 10:
                raise ValueError("Incomplete grid")
            m = by_seed.mean()
            err = t.ppf(0.975, 9) * by_seed.sem()
            ax.errorbar(m, i, xerr=err, fmt="o", color=color, ms=7, capsize=4)
            ax.text(m + err + 1, i, f"{m:.1f}%", va="center", fontsize=9, color=color)
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set_yticks(range(3), ["Two horizons", "Three steps", "Random sign"])
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", alpha=0.23)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 36)
        ax.set_ylim(2.5, -0.5)
        ax.tick_params(length=0, pad=6)
    fig.supxlabel(
        "Decisions with lower validation loss at all three checks (%)", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(HERE / "persistence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot()
