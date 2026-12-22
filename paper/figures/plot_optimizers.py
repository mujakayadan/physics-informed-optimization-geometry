r"""Deterministic publication-grade plots for Optimizer Dynamics (Suites 1-3).

Reads verified JSON outputs from experiments/optimizers/results/
and generates vector PDF + 250 DPI PNG figures in paper/figures/:
  - fig2_magnetic.{pdf,png}
  - fig3_flaso.{pdf,png}
  - fig4_foliation_bridge.{pdf,png}
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "experiments" / "optimizers" / "results"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito palette
OI = {
    "black": "#1F2937",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#D4A017",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#6B7280",
}

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Computer Modern Roman", "Times New Roman"],
    "mathtext.fontset": "cm",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 250,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 2: Magnetic Optimizers & Non-Reversible Langevin (Exp 1)
# =============================================================================

def plot_fig2_magnetic() -> None:
    d = json.load(open(RESULTS_DIR / "exp1_magnetic.json"))
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.60), gridspec_kw={"wspace": 0.34})

    # Panel (a): Suite 1A Non-Reversible Langevin
    ax = axes[0]
    s1a = d["suite_1a_langevin"]
    gammas = [0.0, 0.5, 1.0, 2.0, 3.0]
    keys = [f"gamma_{g:.1f}" for g in gammas]
    eq_m = [s1a[k]["steps_to_eq"]["mean"] for k in keys]
    eq_s = [s1a[k]["steps_to_eq"]["std"] for k in keys]
    iact_m = [s1a[k]["iact_slow"]["mean"] for k in keys]
    iact_s = [s1a[k]["iact_slow"]["std"] for k in keys]

    ax.errorbar(gammas, eq_m, yerr=eq_s, marker="o", lw=1.8, capsize=3,
                color=OI["blue"], label="Equilibration steps")
    ax.errorbar(gammas, iact_m, yerr=iact_s, marker="s", lw=1.8, capsize=3, ls="--",
                color=OI["vermilion"], label="Slow-mode IACT")
    ax.set_xlabel(r"Skew coupling $\gamma$ (block-$2\times 2$ $J$)")
    ax.set_ylabel("Steps / Autocorrelation time")
    ax.set_title("(a) 20D Non-Reversible Langevin ($\\kappa=100$)")
    ax.set_xticks(gammas)
    ax.set_ylim(0, 1220)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.annotate(
        "12.0x faster eq.\n5.7x lower IACT\n2.0x lower mean err.",
        xy=(3.0, eq_m[-1]), xytext=(1.35, 500),
        fontsize=6.9, fontweight="bold", color=OI["blue"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=OI["blue"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.0),
    )

    # Panel (b): Suite 1B 10D Rosenbrock & 10D Saddle-Ravine
    ax = axes[1]
    s1b = d["suite_1b_potentials"]
    arms_b = [
        ("SGD+Momentum", "SGD+M"),
        ("VelLorentz-Cayley(0.25)", "VL-Blk\n(0.25)"),
        ("VelLorentz-Cayley-GradAligned(0.05)", "VL-GA\n(0.05)"),
        ("AdamW", "AdamW"),
        ("Magnetic-AdamW-Annealed", "Mag-AW\n(Ann.)"),
    ]
    x = np.arange(len(arms_b))
    w = 0.36
    r10_m = [max(s1b["rosenbrock_10d"][a]["final_loss"]["mean"], 1e-16) for a, _ in arms_b]
    sr10_m = [max(s1b["saddle_ravine_10d"][a]["final_loss"]["mean"], 1e-16) for a, _ in arms_b]

    ax.bar(x - w / 2, r10_m, width=w, color=OI["blue"], alpha=0.88, edgecolor="black", lw=0.5, label="10D Rosenbrock")
    ax.bar(x + w / 2, sr10_m, width=w, color=OI["vermilion"], alpha=0.85, edgecolor="black", lw=0.5, label="10D Saddle-Ravine")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 5e3)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms_b], fontsize=7.0)
    ax.set_ylabel("Final loss (log scale, lower = better)")
    ax.set_title("(b) 10D Ravine & Saddle (5 seeds)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.annotate("Block $J$\nhurts", xy=(1 - w/2, r10_m[1]), xytext=(0.12, 180),
                fontsize=6.7, color=OI["vermilion"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=OI["vermilion"], lw=0.6),
                arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.8))
    ax.annotate("23,000x\nvs AdamW", xy=(4 - w/2, r10_m[4]), xytext=(1.55, 2e-7),
                fontsize=6.7, color=OI["blue"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.20", fc="#EFF6FF", ec=OI["blue"], lw=0.7),
                arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.9))

    # Panel (c): Suite 1C CIFAR-10 ResNet-9 (Val Acc & Sharpness)
    ax = axes[2]
    s1c = d["suite_1c_cifar10"]
    arms_c = [
        ("SGD+Momentum", "SGD+M", OI["grey"]),
        ("VelLorentz-Cayley(0.15)", "VL-Blk\n(0.15)", OI["orange"]),
        ("VelLorentz-Cayley-GradAligned", "VL-GA", OI["green"]),
        ("AdamW", "AdamW", OI["sky"]),
        ("Magnetic-AdamW-Annealed", "Mag-AW\n(Ann.)", OI["blue"]),
        ("VelLorentz-Cayley(0.55)", "Cayley\n(0.55)", OI["purple"]),
    ]
    xc = np.arange(len(arms_c))
    acc_m = [s1c[a]["val_acc"]["mean"] * 100.0 for a, _, _ in arms_c]
    acc_s = [s1c[a]["val_acc"]["std"] * 100.0 for a, _, _ in arms_c]
    lmax_m = [s1c[a]["lambda_max"]["mean"] for a, _, _ in arms_c]
    cols_c = [c for _, _, c in arms_c]

    ax.bar(xc, acc_m, yerr=acc_s, capsize=2.6, width=0.56, color=cols_c, alpha=0.88, edgecolor="black", lw=0.5)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl, _ in arms_c], fontsize=6.9)
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_ylim(38, 101)
    ax.set_title("(c) CIFAR-10 ResNet-9 (3 seeds, 15 ep)")
    for i, (m, lm) in enumerate(zip(acc_m, lmax_m)):
        ax.text(i, m + acc_s[i] + 1.2, f"{m:.1f}%\n$\\lambda_{{\\max}}$:{lm:.0f}",
                ha="center", va="bottom", fontsize=5.9)
    ax.text(
        0.03, 0.04,
        "High-$\\alpha$ ($0.55$) check:\nExplicit Euler: 100% NaN (3/3)\nCayley $R_\\alpha$: 0% div (48.3%)",
        transform=ax.transAxes, fontsize=6.3, color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#B91C1C", alpha=0.95, lw=0.7),
    )

    save_fig(fig, "fig2_magnetic")


# =============================================================================
# Figure 3: Conformal Symplectic Leapfrog (CSL) & FLASO (Exp 2)
# =============================================================================

def plot_fig3_flaso() -> None:
    d = json.load(open(RESULTS_DIR / "exp2_symplectic_flaso.json"))
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.75), gridspec_kw={"wspace": 0.34})
    lrs = ["1x", "2x", "3x", "5x", "8x"]
    x = np.arange(len(lrs))

    styles = {
        "Heavy-Ball": dict(color=OI["grey"], marker="o", ls="--", lw=1.4, label="Heavy-Ball"),
        "Nesterov": dict(color=OI["yellow"], marker="^", ls=":", lw=1.4, label="Nesterov"),
        "CSL": dict(color=OI["orange"], marker="D", ls="-.", lw=1.5, label="CSL (unthrottled)"),
        "HB+GradClip": dict(color=OI["vermilion"], marker="v", ls="--", lw=1.6, label="HB+GradClip (cap)"),
        "HB+Lapse": dict(color=OI["purple"], marker="p", ls="-.", lw=1.5, label="HB+Lapse"),
        "FLASO": dict(color=OI["blue"], marker="s", ls="-", lw=2.0, label="FLASO (CSL+Lapse)"),
        "FLASO-Relativistic": dict(color=OI["green"], marker="*", ms=7.0, ls="-", lw=2.0, label="FLASO-Relativistic"),
        "AdamW": dict(color=OI["sky"], marker="x", ls=":", lw=1.5, label="AdamW"),
    }

    def plot_lr_panel(ax, suite_dict, arm_list, title, ylim):
        for arm in arm_list:
            ys, es, xs_ok = [], [], []
            for idx, lr in enumerate(lrs):
                entry = suite_dict[arm][lr]
                div = entry["div_rate"]
                acc = entry["val_acc"]["mean"]
                std = entry["val_acc"]["std"]
                if div < 1.0 and math.isfinite(acc):
                    xs_ok.append(idx)
                    ys.append(acc * 100.0)
                    es.append(std * 100.0 if math.isfinite(std) else 0.0)
            st = styles[arm]
            if xs_ok:
                ax.errorbar(xs_ok, ys, yerr=es, capsize=2.2, **st)
                for idx, lr in enumerate(lrs):
                    entry = suite_dict[arm][lr]
                    if 0.0 < entry["div_rate"] < 1.0 and math.isfinite(entry["val_acc"]["mean"]):
                        ax.scatter([idx], [entry["val_acc"]["mean"] * 100.0],
                                   s=52, facecolors="none", edgecolors="#DC2626", lw=1.3, zorder=6)
        ax.set_xticks(x)
        ax.set_xticklabels(lrs)
        ax.set_xlabel("Learning-rate multiplier")
        ax.set_ylabel("Validation accuracy (%)")
        ax.set_ylim(*ylim)
        ax.set_title(title)

    # Panel (a): Fashion-MNIST 2B
    plot_lr_panel(
        axes[0], d["suite_2b_fashion"],
        ["Heavy-Ball", "Nesterov", "CSL", "HB+GradClip", "HB+Lapse", "FLASO", "FLASO-Relativistic", "AdamW"],
        "(a) Fashion-MNIST No-BN (3 seeds)", (75.5, 92.5),
    )
    axes[0].text(
        0.03, 0.04,
        "Red ring = partial div. (1/3 or 2/3 NaN)\n@8x: HB/Nest/CSL 100% div;\nHB+Clip 33% div; FLASO 0% div",
        transform=axes[0].transAxes, fontsize=6.2,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=OI["grey"], alpha=0.94, lw=0.6),
    )

    # Panel (b): CIFAR-10 2C
    plot_lr_panel(
        axes[1], d["suite_2c_cifar"],
        ["Heavy-Ball", "Nesterov", "CSL", "HB+GradClip", "FLASO", "AdamW"],
        "(b) CIFAR-10 No-BN (3 seeds)", (44.0, 81.5),
    )
    axes[1].annotate(
        "FLASO #1 @8x\n70.5% (0% div)",
        xy=(4, 70.52), xytext=(2.10, 76.2),
        fontsize=6.8, fontweight="bold", color=OI["blue"],
        bbox=dict(boxstyle="round,pad=0.20", fc="#EFF6FF", ec=OI["blue"], lw=0.7),
        arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=1.0),
    )
    axes[1].annotate(
        "AdamW drops\n63.5% @8x",
        xy=(4, 63.54), xytext=(0.45, 46.8),
        fontsize=6.5, color="#0369A1",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=OI["sky"], lw=0.6),
        arrowprops=dict(arrowstyle="->", color=OI["sky"], lw=0.9, connectionstyle="arc3,rad=0.12"),
    )

    # Panel (c): Hessian Sharpness Tr(H) at 8x super-critical LR (2B & 2C)
    ax = axes[2]
    arms_h = [
        ("AdamW", "AdamW"),
        ("HB+GradClip", "HB+Clip"),
        ("FLASO", "FLASO"),
        ("FLASO-Relativistic", "FLASO-Rel"),
    ]
    xh = np.arange(len(arms_h))
    tr_2b = [d["suite_2b_fashion"][a]["8x"]["hessian_trace"]["mean"] for a, _ in arms_h]
    tr_2c = [d["suite_2c_cifar"][a]["8x"]["hessian_trace"]["mean"] if a in d["suite_2c_cifar"] else np.nan for a, _ in arms_h]

    w = 0.36
    ax.bar(xh - w/2, tr_2b, width=w, color=OI["blue"], alpha=0.88, edgecolor="black", lw=0.5, label="FMNIST @8x $\\mathrm{Tr}(H)$")
    valid_c = [i for i, v in enumerate(tr_2c) if math.isfinite(v)]
    ax.bar([xh[i] + w/2 for i in valid_c], [tr_2c[i] for i in valid_c], width=w,
           color=OI["vermilion"], alpha=0.85, edgecolor="black", lw=0.5, label="CIFAR-10 @8x $\\mathrm{Tr}(H)$")
    ax.set_yscale("log")
    ax.set_ylim(10, 1450)
    ax.set_xticks(xh)
    ax.set_xticklabels([lbl for _, lbl in arms_h], fontsize=7.2)
    ax.set_ylabel("Hessian trace $\\mathrm{Tr}(H)$ at $8\\times$ LR (log)")
    ax.set_title("(c) Convergence Flatness at $8\\times$ LR")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    for i, v in enumerate(tr_2b):
        ax.text(i - w/2, v * 1.12, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, color=OI["blue"], fontweight="bold")
    for i in valid_c:
        v = tr_2c[i]
        ax.text(i + w/2, v * 1.12, f"{v:.0f}", ha="center", va="bottom", fontsize=6.4, color=OI["vermilion"], fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               ncol=4, frameon=True, framealpha=0.95, fontsize=7.4)

    save_fig(fig, "fig3_flaso")


# =============================================================================
# Figure 4: 11D Foliation Bridge (Cholesky SPD + Lapse, Exp 3)
# =============================================================================

def plot_fig4_foliation_bridge() -> None:
    d = json.load(open(RESULTS_DIR / "exp3_foliation_bridge.json"))
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.60), gridspec_kw={"wspace": 0.34})

    # Panel (a): Suite 3A Areal & GP Metric MAE
    ax = axes[0]
    arms_a = [
        ("SGD", "SGD"),
        ("Lapse-GD(P=I)", "Lapse\n($P{=}I$)"),
        ("Adam", "Adam"),
        ("Cholesky-Lapse(BFGS)", "CL\n(BFGS)"),
        ("Cholesky-Lapse(GN)", "CL\n(GN)"),
    ]
    xa = np.arange(len(arms_a))
    w = 0.27
    areal_f = [d["suite_3a_areal"][a]["f_mae"]["mean"] for a, _ in arms_a]
    gp_f = [d["suite_3a_gp"][a]["f_mae"]["mean"] for a, _ in arms_a]
    gp_b = [d["suite_3a_gp"][a]["beta_mae"]["mean"] for a, _ in arms_a]

    ax.bar(xa - w, areal_f, width=w, color=OI["blue"], edgecolor="black", lw=0.45, label="Areal $f$-MAE")
    ax.bar(xa, gp_f, width=w, color=OI["green"], edgecolor="black", lw=0.45, label="GP $f$-MAE")
    ax.bar(xa + w, gp_b, width=w, color=OI["vermilion"], edgecolor="black", lw=0.45, label="GP shift $\\beta$-MAE")
    ax.set_yscale("log")
    ax.set_ylim(5e-7, 2.5)
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in arms_a], fontsize=7.0)
    ax.set_ylabel("Metric recovery MAE (log scale)")
    ax.set_title("(a) 11D Areal & GP Discovery (5 seeds)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

    # Panel (b): Suite 3A Steps to 1e-6 Residual
    ax = axes[1]
    st_areal = [d["suite_3a_areal"][a]["steps_to_1e6"]["mean"] for a, _ in arms_a]
    st_gp = [d["suite_3a_gp"][a]["steps_to_1e6"]["mean"] for a, _ in arms_a]
    w2 = 0.36
    ax.bar(xa - w2/2, st_areal, width=w2, color=OI["blue"], alpha=0.88, edgecolor="black", lw=0.45, label="Areal ($\\kappa{=}8{\\times}10^{10}$)")
    ax.bar(xa + w2/2, st_gp, width=w2, color=OI["vermilion"], alpha=0.85, edgecolor="black", lw=0.45, label="GP ($\\kappa{=}7{\\times}10^{12}$)")
    ax.set_yscale("log")
    ax.set_ylim(1, 3200)
    ax.axhline(800, color=OI["grey"], ls=":", lw=1.0)
    ax.text(2.55, 960, "800-step budget cap", fontsize=6.5, color=OI["grey"])
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in arms_a], fontsize=7.0)
    ax.set_ylabel("Steps to residual $<10^{-6}$ (log)")
    ax.set_title("(b) Convergence Speed vs. Conditioning")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.8)
    for i in [2, 3, 4]:
        ax.text(i - w2/2, st_areal[i] * 1.15, f"{st_areal[i]:.1f}", ha="center", va="bottom", fontsize=6.2, color=OI["blue"], fontweight="bold")
        ax.text(i + w2/2, st_gp[i] * 1.15, f"{st_gp[i]:.1f}", ha="center", va="bottom", fontsize=6.2, color=OI["vermilion"], fontweight="bold")

    # Panel (c): Suite 3B Near-Horizon Neural OOD Metric Recovery
    ax = axes[2]
    arms_b = [
        ("SGD", "SGD"),
        ("Adam", "Adam"),
        ("Cholesky-Lapse(Fisher)", "CL\n(Fisher)"),
        ("Cholesky-Lapse(BFGS)", "CL\n(BFGS)"),
        ("Cholesky-SPD(BFGS,c=0)", "SPD\n($c{=}0$)"),
    ]
    xb = np.arange(len(arms_b))
    f_m = [d["suite_3b_neural"][a]["f_ood_mae"]["mean"] for a, _ in arms_b]
    f_s = [d["suite_3b_neural"][a]["f_ood_mae"]["std"] for a, _ in arms_b]
    g_m = [d["suite_3b_neural"][a]["grr_ood_mae"]["mean"] for a, _ in arms_b]
    g_s = [d["suite_3b_neural"][a]["grr_ood_mae"]["std"] for a, _ in arms_b]

    ax.bar(xb - w2/2, f_m, yerr=f_s, capsize=2.5, width=w2, color=OI["green"], alpha=0.88, edgecolor="black", lw=0.45, label="OOD $f(r)$ MAE")
    ax.bar(xb + w2/2, g_m, yerr=g_s, capsize=2.5, width=w2, color=OI["sky"], alpha=0.88, edgecolor="black", lw=0.45, label="OOD $g_{rr}(r)$ MAE")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in arms_b], fontsize=7.0)
    ax.set_ylabel("OOD strong-field MAE (lower = better)")
    ax.set_ylim(0, 1.35)
    ax.set_title("(c) Neural OOD Field ($r\\in[2.1,3.5]\\,r_s$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)
    ax.annotate(
        "4.2x lower $f$-MAE\n126x lower loss\nvs. Adam",
        xy=(3 - w2/2, f_m[3] + f_s[3] + 0.02), xytext=(2.48, 0.72),
        fontsize=6.5, fontweight="bold", color=OI["green"],
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=OI["green"], lw=0.7),
        arrowprops=dict(arrowstyle="->", color=OI["green"], lw=0.9),
    )

    save_fig(fig, "fig4_foliation_bridge")


if __name__ == "__main__":
    plot_fig2_magnetic()
    plot_fig3_flaso()
    plot_fig4_foliation_bridge()
    print("Saved fig2_magnetic, fig3_flaso, fig4_foliation_bridge (PDF + 250 DPI PNG).")
