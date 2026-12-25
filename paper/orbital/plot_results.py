"""Figures 5–7 from observed traces and paired endpoint tables."""

from pathlib import Path
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "experiments/optimizers/orbital/results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
INK, TEAL, ORANGE, BLUE = "#17324D", "#008779", "#C75128", "#5479A3"
COLORS = {
    "orbital": TEAL,
    "AdamW": INK,
    "matched": ORANGE,
    "SGD+Momentum": BLUE,
    "fixed": "#9D6499",
}
NAMES = {
    "orbital": "OrbitalAdamW",
    "AdamW": "AdamW",
    "matched": "Length only",
    "SGD+Momentum": "Heavy ball",
    "fixed": "Fixed budget",
}
mpl.rcParams.update(
    {
        "font.size": 8.5,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ABBAC5",
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#E2E9EF",
        "grid.linewidth": 0.65,
    }
)


def finish(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(
            FIG / f"{name}.{ext}", dpi=360, bbox_inches="tight", pad_inches=0.07
        )
    plt.close(fig)


def series(folder, arm, column):
    return [
        pd.DataFrame(json.loads(p.read_text())["trace"])[column].values
        for p in sorted(folder.glob(arm + "-*.json"))
    ]


def stability(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.05), layout="constrained")
    a, b, c, d = axes.flat
    task = "rosenbrock_10d"
    folder = OUT / "synthetic/main" / task
    df = data[(data.phase == "main") & (data.task == task)]
    for i, arm in enumerate(COLORS):
        color = COLORS[arm]
        rows = df[df.arm == arm]
        traces = series(folder, arm, "loss")
        if len(set(map(len, traces))) == 1:
            x = series(folder, arm, "step")[0]
            q, mid, r = np.percentile(traces, [25, 50, 75], axis=0)
            a.plot(x, mid, c=color, label=NAMES[arm], lw=1.35)
            a.fill_between(x, q, r, color=color, alpha=0.11)
        y = rows.steps_to_target
        b.errorbar(
            y.mean(),
            i,
            xerr=t.ppf(0.975, len(y) - 1) * y.std() / np.sqrt(len(y)),
            color=color,
            fmt="o",
            capsize=2,
        )
        b.scatter(y, np.full(len(y), i) + 0.13, color=color, s=7, alpha=0.6)
    a.set(
        yscale="log",
        xlabel="Gradient step",
        ylabel="Loss",
        title="A   Coupled Rosenbrock · 10D",
    )
    a.legend(fontsize=7, ncol=2, loc="lower left")
    b.set(
        yticks=range(5),
        yticklabels=list(NAMES.values()),
        xlabel="First hit or cap (3,500)",
        title="B   Steps to $10^{-3}$",
    )
    b.invert_yaxis()
    rates = data[(data.phase == "rates") & (data.task == task)].copy()
    rates["family"] = rates.arm.str.rsplit("_", n=1).str[0]
    for arm, group in rates.groupby("family"):
        color = COLORS.get(arm, "#955D90")
        byrate = group.groupby("rate")
        label = NAMES.get(arm, "Angular HB")
        style = dict(color=color, marker="o", markersize=4)
        if arm in ("AdamW", "HB-angular"):
            style.update(
                marker="s", markersize=7, markerfacecolor="none", linewidth=2.4
            )
        c.plot(byrate.diverged.mean() * 100, label=label, **style)
        d.plot(byrate.steps_to_target.mean(), **style)
    c.set(
        title="C   Divergence · tuning seeds",
        xlabel="Learning rate multiplier",
        ylabel="Failed (%)",
        ylim=(-5, 106),
    )
    c.legend(fontsize=7, ncol=2, loc="upper left")
    d.set(
        title="D   Rate sensitivity",
        xlabel="Learning rate multiplier",
        ylabel="Mean capped steps",
    )
    finish(fig, "fig5-stability")


def neural(data):
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.6), layout="constrained")
    names = [
        ("val_acc", "A   Validation (%)", 100),
        ("train_loss", "B   Training loss", 1),
        ("gap", "C   Clean gap (pp)", 100),
        ("lambda_max", "D   Curvature", 1),
        ("total_sec", "E   Seconds", 1),
        ("state_bytes", "F   State (MiB)", 1 / 2**20),
    ]
    df = data[(data.phase == "evaluation") & (data.task == "cifar10")]
    for ax, (field, title, scale) in zip(axes.flat, names):
        pivot = (
            df.pivot(index="seed", columns="arm", values=field)[["AdamW", "orbital"]]
            * scale
        )
        for _, row in pivot.iterrows():
            ax.plot([0, 1], row.values, c="#9CACB9", alpha=0.8, lw=0.9)
        for i, arm in enumerate(pivot):
            ax.scatter([i] * len(pivot), pivot[arm], c=COLORS[arm], s=16, zorder=3)
            ax.scatter(
                i,
                pivot[arm].mean(),
                marker="_",
                s=250,
                linewidth=2,
                color=COLORS[arm],
                zorder=4,
            )
        ax.set(
            title=title,
            xlim=(-0.35, 1.35),
            xticks=[0, 1],
            xticklabels=["AdamW", "Orbital"],
        )
        ax.grid(axis="x", visible=False)
        ax.ticklabel_format(axis="y", useOffset=False)
    finish(fig, "fig6-neural")


def tradeoffs(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.1), layout="constrained")
    a, b, c, d = axes.flat
    df = data[(data.phase == "evaluation") & (data.task == "cifar10")]
    for arm in ("AdamW", "orbital"):
        sub = df[df.arm == arm]
        a.scatter(sub.total_sec, 100 * sub.test_acc, c=COLORS[arm], s=13, alpha=0.5)
        a.scatter(
            sub.total_sec.mean(),
            100 * sub.test_acc.mean(),
            color=COLORS[arm],
            marker="D",
            s=34,
            label=NAMES[arm],
        )
    a.legend(fontsize=7)
    a.set(
        title="A   CIFAR-10 · five seeds",
        xlabel="Training and validation (s)",
        ylabel="Test accuracy (%)",
    )
    df = data[(data.phase == "main") & (data.task == "rosenbrock_2d")]
    folder = OUT / "synthetic/geometry/rosenbrock_2d"
    base = df[df.arm == "AdamW"].wall_ms.mean()
    for arm, col in COLORS.items():
        rows = df[df.arm == arm]
        b.scatter(
            rows.wall_ms.mean() / base,
            rows.final_loss.median(),
            s=28,
            color=col,
            label=NAMES[arm],
        )
        if arm == "matched":
            continue
        trace = pd.DataFrame(
            json.loads((folder / f"{arm}-0.json").read_text())["trace"]
        )
        c.scatter(trace.J.mean(), trace.loss.iloc[-1], color=col, s=28)
        d.scatter(
            trace.tangent_path.iloc[-1],
            trace.loss.max() / trace.loss.iloc[0],
            color=col,
            s=28,
        )
    b.set(
        yscale="log",
        title="B   Rosenbrock · five seeds",
        xlabel="Wall time / AdamW time",
        ylabel="Median final loss",
    )
    b.legend(fontsize=7, ncol=2, loc="center right")
    c.set(
        xscale="log",
        yscale="log",
        xlabel="Mean angular magnitude",
        ylabel="Loss before step 1,000",
        title="C   Angular motion · seed 0",
    )
    d.set(
        xscale="log",
        yscale="log",
        xlabel="Tangential distance",
        ylabel="Peak / initial loss",
        title="D   Excursions · seed 0",
    )
    d.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0], ["0.2", "0.5", "1", "2", "5"])
    d.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    finish(fig, "fig7-tradeoffs")


def ring():
    folder = OUT / "synthetic/ring/impulse"
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.45), layout="constrained")
    methods = [
        ("fixed", "Fixed", TEAL, "-"),
        ("gain", "Gain", ORANGE, "--"),
        ("annealed", "Annealed", BLUE, "-"),
        ("heavy", "Heavy ball", INK, "-"),
    ]
    for arm, name, color, style in methods:
        traces = [
            pd.DataFrame(json.loads(p.read_text())["trace"])
            for p in sorted(folder.glob(arm + "-*.json"))
        ]
        for ax, key in zip(axes, ["J", "low_loss_arc", "loss"]):
            q, mid, r = np.percentile([t[key] for t in traces], [25, 50, 75], axis=0)
            x = traces[0]["step"]
            ax.fill_between(x, q, r, color=color, alpha=0.10)
            ax.plot(x, mid, color=color, ls=style, lw=1.5, label=name)
    for ax, title in zip(
        axes, ["A   Angular magnitude", "B   Low-loss arc (rad)", "C   Loss"]
    ):
        ax.set(xlabel="Step", title=title, xticks=[0, 200, 400, 600])
    axes[0].legend(loc="center left", bbox_to_anchor=(.15, .44), fontsize=6.7)
    axes[2].set_yscale("log")
    axes[2].axhline(1e-4, color="#68747C", lw=0.8, ls=":")
    finish(fig, "fig8-ring")


if __name__ == "__main__":
    data = pd.read_csv(OUT / "seeds.csv")
    stability(data)
    neural(data)
    tradeoffs(data)
    ring()
