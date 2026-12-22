r"""Deterministic publication-grade plots for Structural Geometry & Pruning (Suites 4-6).

Reads verified JSON outputs from experiments/structure/results/
and generates vector PDF + 250 DPI PNG figures in paper/figures/:
  - fig5_gauge_lmc.{pdf,png}
  - fig6_fermionic_moe.{pdf,png}
  - fig7_rg_pruning.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "experiments" / "structure" / "results"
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
    "font.size": 8.4,
    "axes.titlesize": 8.9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.9,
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
# Figure 5: Weight-Space Gauge Fixing & LMC (Suite 4 / structure Suite 1)
# =============================================================================

def plot_fig5_gauge_lmc() -> None:
    d = json.load(open(RESULTS_DIR / "suite1_gauge_fixing.json"))
    tr = {(r["setting"], r["arm"]): r for r in d["summary_training"]}
    lmc = {(r["setting"], r["arm"]): r for r in d["summary_lmc"]}

    # Place twin-axis panel on rightmost (c) so right y-label has unobstructed margin
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.65), gridspec_kw={"wspace": 0.34})

    # Panel (a): Gauge-Imbalanced SGD Rescue (FMNIST MLP, 5 seeds)
    ax = axes[0]
    arms_a = [
        ("standard", "Std\nSGD+M", OI["vermilion"]),
        ("orbit_proj_step", "Orbit\nProj.", OI["orange"]),
        ("balanced_layer", "Bal.\nLayer", OI["sky"]),
        ("balanced_neuron_covariant", "Bal.\nCov.", OI["blue"]),
        ("balanced_neuron_rms", "Bal.\nRMS", OI["green"]),
    ]
    xa = np.arange(len(arms_a))
    accs = [tr[("fmnist_mlp_sgd_imbal_init", a)]["val_acc"]["mean"] * 100.0 for a, _, _ in arms_a]
    stds = [tr[("fmnist_mlp_sgd_imbal_init", a)]["val_acc"]["std"] * 100.0 for a, _, _ in arms_a]
    cols = [c for _, _, c in arms_a]

    ax.bar(xa, accs, yerr=stds, capsize=2.8, width=0.58, color=cols, alpha=0.88, edgecolor="black", lw=0.5)
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl, _ in arms_a], fontsize=6.9)
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(a) Gauge-Imbalanced SGD Rescue (5 seeds)")
    for i, (m, s) in enumerate(zip(accs, stds)):
        ax.text(i, m + s + 2.0, f"{m:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.text(
        0.03, 0.62,
        "Same $f_\\theta(x)$ under $(4,\\frac{1}{4},4)$:\nStd & OrbitProj collapse;\nCoulomb rescues to 88.3%",
        transform=ax.transAxes, fontsize=6.1,
        bbox=dict(boxstyle="round,pad=0.20", fc="#FEF2F2", ec="#B91C1C", alpha=0.95, lw=0.6),
    )

    # Panel (b): Post-Hoc Coulomb LMC Barrier Elimination
    ax = axes[1]
    arms_b = [
        ("standard", "Std"),
        ("balanced_layer", "Bal.\nLayer"),
        ("balanced_neuron_covariant", "Bal.\nCov."),
        ("balanced_neuron_rms", "Bal.\nRMS"),
        ("orbit_proj_step", "Orbit\nStep"),
    ]
    xb = np.arange(len(arms_b))
    w = 0.36
    drifted = [lmc[("fmnist_mlp_lmc_fork_adamw", a)]["gauge_drifted_max_loss_barrier"]["mean"] for a, _ in arms_b]
    drifted_s = [lmc[("fmnist_mlp_lmc_fork_adamw", a)]["gauge_drifted_max_loss_barrier"]["std"] for a, _ in arms_b]
    posthoc = [lmc[("fmnist_mlp_lmc_fork_adamw", a)]["posthoc_coulomb_max_loss_barrier"]["mean"] for a, _ in arms_b]

    ax.bar(xb - w/2, drifted, yerr=drifted_s, capsize=2.4, width=w, color=OI["vermilion"], alpha=0.88,
           edgecolor="black", lw=0.5, label="Gauge-drifted branch B")
    ax.bar(xb + w/2, [max(p, 0.004) for p in posthoc], width=w, color=OI["green"], alpha=0.90,
           edgecolor="black", lw=0.5, label="After post-hoc Coulomb")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in arms_b], fontsize=7.0)
    ax.set_ylabel("Max linear interpolation loss barrier")
    ax.set_ylim(0, 0.44)
    ax.set_title("(b) Post-Hoc Coulomb LMC Barrier (5 seeds)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)
    for i in range(len(posthoc)):
        ax.text(i + w/2, 0.015, "0.000", ha="center", va="bottom", fontsize=6.0, color=OI["green"], fontweight="bold", rotation=90)
    ax.text(
        0.04, 0.80,
        "100% barrier removed\nwith zero retraining",
        transform=ax.transAxes, fontsize=6.3, fontweight="bold", color=OI["green"],
        bbox=dict(boxstyle="round,pad=0.20", fc="#ECFDF5", ec=OI["green"], alpha=0.95, lw=0.6),
    )

    # Panel (c): CIFAR-10 Pure-ReLU ConvNet Acc & Orbit Drift (twin-y on outer right)
    ax = axes[2]
    xc = np.arange(len(arms_b))
    acc_c = [tr[("cifar10_conv_relu_adamw", a)]["val_acc"]["mean"] * 100.0 for a, _ in arms_b]
    std_c = [tr[("cifar10_conv_relu_adamw", a)]["val_acc"]["std"] * 100.0 for a, _ in arms_b]
    orb_c = [tr[("cifar10_conv_relu_adamw", a)]["mean_gauge_orbit_energy_frac"]["mean"] * 100.0 for a, _ in arms_b]

    ax.bar(xc, acc_c, yerr=std_c, capsize=2.6, width=0.55, color=OI["blue"], alpha=0.85, edgecolor="black", lw=0.5, label="Val acc (%)")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in arms_b], fontsize=7.0)
    ax.set_ylabel("Validation accuracy (%)", color=OI["blue"])
    ax.set_ylim(64, 78.8)
    ax.set_title("(c) CIFAR-10 Pure-ReLU ConvNet (3 seeds)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(xc, orb_c, color=OI["vermilion"], marker="D", ms=5.5, lw=1.8, ls="--", label="Orbit energy (%)")
    ax2.set_ylabel("Gauge-orbit update energy (%)", color=OI["vermilion"])
    ax2.set_ylim(0, 26)
    for i, m in enumerate(acc_c):
        ax.text(i, m + std_c[i] + 0.35, f"{m:.1f}%", ha="center", va="bottom", fontsize=6.3, color=OI["blue"], fontweight="bold")
    ax2.annotate("17x lower\ndrift", xy=(2, orb_c[2]), xytext=(2.45, 7.2),
                 fontsize=6.4, fontweight="bold", color=OI["vermilion"],
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=OI["vermilion"], lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.9))

    save_fig(fig, "fig5_gauge_lmc")


# =============================================================================
# Figure 6: Fermionic Slater MoE & Multi-Head Attention (Suite 5 / structure Suite 2)
# =============================================================================

def plot_fig6_fermionic_moe() -> None:
    d = json.load(open(RESULTS_DIR / "suite2_fermionic_moe.json"))
    by_arm = {r["arm"]: r for r in d["summary"]}

    arms = [
        ("unreg_moe", "Unreg."),
        ("switch_lb", "Switch\nLB"),
        ("fermi_expert", "Fermi\nExp."),
        ("fermi_attn", "Fermi\nAttn."),
        ("fermi_dual_pure", "Fermi\nDual"),
        ("switch_plus_fermi_exp", "Sw.+\nF.Exp"),
        ("switch_plus_fermi_both", "Sw.+\nBoth"),
    ]
    x = np.arange(len(arms))

    # Place twin-axis panel on rightmost (c) for unobstructed right y-label
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.65), gridspec_kw={"wspace": 0.33})

    # Panel (a): Functional Diversity (Expert & Attention Off-Diagonal Cosine)
    ax = axes[0]
    ecos = [by_arm[a]["expert_offdiag_cos"]["mean"] for a, _ in arms]
    ecos_s = [by_arm[a]["expert_offdiag_cos"]["std"] for a, _ in arms]
    hcos = [by_arm[a]["head_offdiag_cos"]["mean"] for a, _ in arms]
    hcos_s = [by_arm[a]["head_offdiag_cos"]["std"] for a, _ in arms]
    w = 0.38

    ax.bar(x - w/2, ecos, yerr=ecos_s, capsize=2.0, width=w, color=OI["blue"], alpha=0.88, edgecolor="black", lw=0.45, label="Expert $|\\cos|$ (lower=diverse)")
    ax.bar(x + w/2, hcos, yerr=hcos_s, capsize=2.0, width=w, color=OI["green"], alpha=0.88, edgecolor="black", lw=0.45, label="Attn. head $|\\cos|$")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms], fontsize=6.4)
    ax.set_ylabel("Mean pairwise $|\\cos|$ similarity")
    ax.set_ylim(0, 0.355)
    ax.set_title("(a) Representation Orthogonality (4 seeds)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.5)
    ax.annotate("3.5x lower\n($\\mathrm{eRank}{=}7.99$)", xy=(2 - w/2, ecos[2] + ecos_s[2] + 0.005), xytext=(0.45, 0.13),
                fontsize=6.2, fontweight="bold", color=OI["blue"],
                bbox=dict(boxstyle="round,pad=0.18", fc="#EFF6FF", ec=OI["blue"], lw=0.6),
                arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.85))

    # Panel (b): Validation Loss Across All 7 Arms
    ax = axes[1]
    vloss = [by_arm[a]["val_loss"]["mean"] for a, _ in arms]
    vloss_s = [by_arm[a]["val_loss"]["std"] for a, _ in arms]
    cols_c = [OI["grey"], OI["sky"], OI["orange"], OI["purple"], OI["yellow"], OI["blue"], OI["green"]]

    ax.bar(x, vloss, yerr=vloss_s, capsize=2.4, width=0.58, color=cols_c, alpha=0.88, edgecolor="black", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms], fontsize=6.4)
    ax.set_ylabel("Validation cross-entropy loss (nats)")
    ax.set_ylim(1.855, 1.926)
    ax.set_title("(b) TinyShakespeare MoE Val Loss (4 seeds)")
    ax.axhline(vloss[0], color=OI["grey"], ls=":", lw=1.0)
    ax.annotate(
        "Best: 1.8794 (43.8% acc)\n0% dead, eRank 7.99",
        xy=(6, vloss[6] + vloss_s[6]), xytext=(2.45, 1.9125),
        fontsize=6.2, fontweight="bold", color=OI["green"],
        bbox=dict(boxstyle="round,pad=0.20", fc="#ECFDF5", ec=OI["green"], alpha=0.95, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=OI["green"], lw=0.9),
    )

    # Panel (c): Dead-Expert Rate & Routing Entropy (twin-y on outer right)
    ax = axes[2]
    dead = [by_arm[a]["dead_expert_rate_2p5pct"]["mean"] * 100.0 for a, _ in arms]
    ent = [by_arm[a]["routing_entropy_norm"]["mean"] for a, _ in arms]

    ax.bar(x, dead, width=0.56, color=OI["vermilion"], alpha=0.85, edgecolor="black", lw=0.5, label="Dead experts (<2.5%)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms], fontsize=6.4)
    ax.set_ylabel("Dead-expert rate (%)", color=OI["vermilion"])
    ax.set_ylim(0, 4.4)
    ax.set_title("(c) Routing Balance & Dead Experts")
    for i, v in enumerate(dead):
        ax.text(i, v + 0.10, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.0, color=OI["vermilion"], fontweight="bold")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(x, ent, color=OI["blue"], marker="o", ms=5.0, lw=1.8, label="Norm. entropy $H_{\\mathrm{route}}$")
    ax2.set_ylabel("Normalized routing entropy $H_{\\mathrm{route}}$", color=OI["blue"])
    ax2.set_ylim(0.90, 1.02)
    ax2.annotate("0% dead\n(no Switch)", xy=(4, ent[4]), xytext=(2.6, 0.913),
                 fontsize=6.2, fontweight="bold", color=OI["blue"],
                 bbox=dict(boxstyle="round,pad=0.18", fc="#EFF6FF", ec=OI["blue"], lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.8))

    save_fig(fig, "fig6_fermionic_moe")


# =============================================================================
# Figure 7: RG Spectral Relevance Pruning (Suite 6 / structure Suite 3)
# =============================================================================

def plot_fig7_rg_pruning() -> None:
    d = json.load(open(RESULTS_DIR / "suite3_rg_pruning.json"))
    by_key = {(r["setting"], r["sparsity"], r["method"]): r for r in d["summary"]}
    sps = [0.5, 0.7, 0.85, 0.9]
    xsp = [50, 70, 85, 90]

    methods = [
        ("magnitude", "Magnitude $|W|$", OI["grey"], "o", "--"),
        ("taylor_molchanov", "Taylor $\\mathbb{E}[|Wg|]$", OI["vermilion"], "^", ":"),
        ("uv_wanda", "UV Wanda", OI["orange"], "v", "-."),
        ("rg_act", "RG-Act (fwd)", OI["purple"], "D", "-."),
        ("rg_flow", "RG-Flow (gauge-inv.)", OI["blue"], "s", "-"),
        ("rg_hybrid", "RG-Hybrid (gauge-inv.)", OI["green"], "*", "-"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.70), gridspec_kw={"wspace": 0.34})

    # Panel (a): Standard FMNIST MLP Zero-Shot vs Sparsity
    ax = axes[0]
    for m, lbl, col, mk, ls in methods:
        ys = [by_key[("fmnist_mlp", sp, m)]["zeroshot_acc"]["mean"] * 100.0 for sp in sps]
        es = [by_key[("fmnist_mlp", sp, m)]["zeroshot_acc"]["std"] * 100.0 for sp in sps]
        ms = 6.5 if mk == "*" else 4.8
        ax.errorbar(xsp, ys, yerr=es, color=col, marker=mk, ms=ms, ls=ls, lw=1.7, capsize=2.2, label=lbl)
    ax.set_xticks(xsp)
    ax.set_xticklabels([f"{s}%" for s in xsp])
    ax.set_xlabel("Global sparsity")
    ax.set_ylabel("Zero-shot test accuracy (%)")
    ax.set_ylim(28, 95)
    ax.set_title("(a) Standard FMNIST MLP (5 seeds)")
    ax.annotate("RG-Act #1 @90%\n57.0% (+8.7% vs Mag)", xy=(90, 57.01), xytext=(52, 34.5),
                fontsize=6.3, fontweight="bold", color=OI["purple"],
                bbox=dict(boxstyle="round,pad=0.20", fc="#FAF5FF", ec=OI["purple"], lw=0.6),
                arrowprops=dict(arrowstyle="->", color=OI["purple"], lw=0.9))

    # Panel (b): Gauge-Imbalanced FMNIST MLP Zero-Shot vs Sparsity
    ax = axes[1]
    for m, lbl, col, mk, ls in methods:
        ys = [by_key[("fmnist_mlp_gauge_imbalanced", sp, m)]["zeroshot_acc"]["mean"] * 100.0 for sp in sps]
        es = [by_key[("fmnist_mlp_gauge_imbalanced", sp, m)]["zeroshot_acc"]["std"] * 100.0 for sp in sps]
        ms = 6.5 if mk == "*" else 4.8
        ax.errorbar(xsp, ys, yerr=es, color=col, marker=mk, ms=ms, ls=ls, lw=1.7, capsize=2.2, label=lbl)
    ax.set_xticks(xsp)
    ax.set_xticklabels([f"{s}%" for s in xsp])
    ax.set_xlabel("Global sparsity")
    ax.set_ylabel("Zero-shot test accuracy (%)")
    ax.set_ylim(4, 96)
    ax.set_title("(b) Gauge-Imbalanced MLP (5 seeds)")
    ax.annotate("RG-Flow #1 @70%\n84.4% (+11.3% vs Taylor)", xy=(70, 84.41), xytext=(50.5, 42),
                fontsize=6.3, fontweight="bold", color=OI["blue"],
                bbox=dict(boxstyle="round,pad=0.20", fc="#EFF6FF", ec=OI["blue"], lw=0.6),
                arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.9))
    ax.text(
        0.47, 0.14,
        "Mag. collapses to\n10.0% at all sparsities!",
        transform=ax.transAxes, fontsize=6.2, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#B91C1C", lw=0.6),
    )

    # Panel (c): RG Coarse-Graining Depth Signature (IR/UV Energy & eRank)
    ax = axes[2]
    fm_diags = [r["layers"] for r in d["rg_diagnostics"] if r["setting"] == "fmnist_mlp"]
    cf_diags = [r["layers"] for r in d["rg_diagnostics"] if r["setting"] == "cifar10_conv"]

    fm_layers = ["layers.0", "layers.1", "layers.2", "layers.3"]
    fm_iruv = [float(np.mean([ld[l]["in_ir_to_uv_energy_ratio"] for ld in fm_diags])) for l in fm_layers]
    fm_erank = [float(np.mean([ld[l]["in_erank_uv"] for ld in fm_diags])) for l in fm_layers]

    cf_layers = list(cf_diags[0].keys())
    cf_iruv = [float(np.mean([ld[l]["in_ir_to_uv_energy_ratio"] for ld in cf_diags])) for l in cf_layers]

    x_fm = np.linspace(0, 1, len(fm_layers))
    x_cf = np.linspace(0, 1, len(cf_layers))

    ax.plot(x_fm, fm_iruv, color=OI["blue"], marker="o", ms=5.5, lw=1.9, label="FMNIST MLP IR/UV")
    ax.plot(x_cf, cf_iruv, color=OI["green"], marker="s", ms=5.2, lw=1.9, ls="--", label="CIFAR-10 Conv IR/UV")
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["Input\n(UV)", "Middle\nlayers", "Output\n(IR)"])
    ax.set_xlabel("Normalized network depth")
    ax.set_ylabel("Coarse-grained $E_{\\mathrm{IR}}/E_{\\mathrm{UV}}$ ratio", color=OI["blue"])
    ax.set_ylim(0.32, 0.98)
    ax.set_title("(c) Depth RG Filtering Signature")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.6)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(x_fm, fm_erank, color=OI["vermilion"], marker="^", ms=5.0, lw=1.6, ls=":", label="FMNIST $\\mathrm{eRank}_{\\mathrm{UV}}$")
    ax2.set_ylabel("UV effective rank (FMNIST)", color=OI["vermilion"])
    ax2.set_ylim(0, 395)
    ax2.annotate("UV rank drops\n346 $\\rightarrow$ 47", xy=(1.0, fm_erank[-1]), xytext=(0.14, 330),
                 fontsize=6.3, fontweight="bold", color=OI["vermilion"],
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=OI["vermilion"], lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.8, connectionstyle="arc3,rad=-0.12"))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               ncol=3, frameon=True, framealpha=0.95, fontsize=7.2)

    save_fig(fig, "fig7_rg_pruning")


if __name__ == "__main__":
    plot_fig5_gauge_lmc()
    plot_fig6_fermionic_moe()
    plot_fig7_rg_pruning()
    print("Saved fig5_gauge_lmc, fig6_fermionic_moe, fig7_rg_pruning (PDF + 250 DPI PNG).")
