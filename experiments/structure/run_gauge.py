r"""
Suite 1: Gauge-Fixing in Weight Space (Balanced-Norm / Coulomb Gauge & Orbit-Orthogonal Projection)

Benchmarks:
  1A. Fashion-MNIST 4-layer ReLU MLP (5 seeds):
      - Standard init + AdamW (6 arms: standard, balanced_layer, balanced_neuron,
        balanced_neuron_covariant, orbit_proj_grad, orbit_proj_step)
      - Standard init + SGD+Momentum (4 arms: standard, balanced_layer,
        balanced_neuron_covariant, orbit_proj_step)
      - Function-identical Gauge-Imbalanced init + AdamW & SGD+Momentum (stress test)
      - Linear Mode Connectivity (LMC) barrier from shared early fork (epoch 2 -> 20)
        plus post-hoc Coulomb gauge alignment & Git Re-Basin permutation alignment
  1B. CIFAR-10 ConvNet (5 seeds):
      - Pure ReLU ConvNet (exact cross-layer scale symmetry): standard, balanced_layer,
        balanced_neuron_covariant, orbit_proj_step + LMC fork barrier
      - LayerNorm ConvNet (exact per-layer radial sphere symmetry): standard,
        balanced_sphere_covariant, orbit_proj_grad, orbit_proj_step + LMC fork barrier

Saves full raw + aggregated JSON and CSV to:
  experiments/structure/results/
"""

from __future__ import annotations

import copy
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import structure as st

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def agg_stats(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(len(arr)),
    }


@torch.no_grad()
def eval_classifier(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1024) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = x.shape[0]
    for i in range(0, total_n, batch_size):
        xb = x[i : i + batch_size]
        yb = y[i : i + batch_size]
        logits = model(xb)
        total_loss += F.cross_entropy(logits, yb, reduction="sum").item()
        total_correct += (logits.argmax(dim=-1) == yb).sum().item()
    return total_loss / total_n, total_correct / total_n


@torch.no_grad()
def apply_imbalanced_gauge_transform_mlp_(model: st.ReLUMLP, scales: Tuple[float, ...] = (4.0, 0.25, 4.0)) -> None:
    """
    Apply an exact function-preserving imbalanced scale-gauge transformation to ReLUMLP:
      h_l' = s_l * h_l  (with s_0 = s_K = 1)
      W_l' = (s_l / s_{l-1}) * W_l,   b_l' = s_l * b_l (l < K)
    Leaves f_theta(x) IDENTICALLY unchanged while introducing severe scale-gauge distortion!
    """
    layers = list(model.layers)
    K = len(layers)
    assert len(scales) == K - 1
    s_prev = 1.0
    for idx, l in enumerate(layers):
        s_curr = scales[idx] if idx < K - 1 else 1.0
        l.weight.mul_(s_curr / s_prev)
        if l.bias is not None and idx < K - 1:
            l.bias.mul_(s_curr)
        s_prev = s_curr


def _get_layers(model: nn.Module) -> Tuple[List[nn.Module], bool]:
    if isinstance(model, st.ReLUMLP):
        return list(model.layers), False
    elif isinstance(model, st.ConvNetCIFAR):
        return model.weight_layers(), model.use_layernorm
    raise TypeError(type(model))


def _apply_gauge_fix(
    model: nn.Module,
    arm: str,
    optimizer: torch.optim.Optimizer,
    target_ln_norms: Optional[Dict[str, float]] = None,
) -> None:
    if isinstance(model, st.ReLUMLP):
        if arm == "balanced_layer":
            st.balanced_norm_gauge_fix_mlp(model, mode="layer", optimizer=optimizer, covariant_moments=True)
        elif arm == "balanced_neuron":
            st.balanced_norm_gauge_fix_mlp(model, mode="neuron", n_sweeps=3, optimizer=optimizer, covariant_moments=False)
        elif arm == "balanced_neuron_covariant":
            st.balanced_norm_gauge_fix_mlp(model, mode="neuron", n_sweeps=3, optimizer=optimizer, covariant_moments=True)
        elif arm == "balanced_neuron_rms":
            st.balanced_norm_gauge_fix_mlp(model, mode="neuron_rms", n_sweeps=3, optimizer=optimizer, covariant_moments=True)
    elif isinstance(model, st.ConvNetCIFAR):
        if model.use_layernorm:
            if arm == "balanced_sphere_covariant":
                st.balanced_norm_gauge_fix_conv(
                    model, target_ln_norms=target_ln_norms, optimizer=optimizer, covariant_moments=True
                )
        else:
            if arm == "balanced_layer":
                st.balanced_norm_gauge_fix_conv(model, mode="layer", optimizer=optimizer, covariant_moments=True)
            elif arm == "balanced_neuron_covariant":
                st.balanced_norm_gauge_fix_conv(model, mode="neuron", n_sweeps=3, optimizer=optimizer, covariant_moments=True)
            elif arm == "balanced_neuron_rms":
                st.balanced_norm_gauge_fix_conv(model, mode="neuron_rms", n_sweeps=3, optimizer=optimizer, covariant_moments=True)


def train_model_with_gauge(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    arm: str,
    opt_name: str,
    lr: float,
    wd: float,
    epochs: int,
    batch_size: int,
    seed: int,
    augment_cifar: bool = False,
    gauge_every: int = 10,
    start_epoch: int = 0,
    target_ln_norms: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Train model under specified gauge-fixing / orbit-projection arm and log full geometry diagnostics."""
    device = x_train.device
    layers, use_ln = _get_layers(model)

    if target_ln_norms is None and use_ln:
        target_ln_norms = {}
        with torch.no_grad():
            for idx in range(len(layers) - 1):
                l = layers[idx]
                sq = l.weight.pow(2).sum() + (l.bias.pow(2).sum() if l.bias is not None else 0.0)
                target_ln_norms[f"l{idx}"] = float(torch.sqrt(sq).item())

    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    else:
        raise ValueError(opt_name)

    BALANCED_ARMS = (
        "balanced_layer",
        "balanced_neuron",
        "balanced_neuron_covariant",
        "balanced_neuron_rms",
        "balanced_sphere_covariant",
    )
    # Verify exact function invariance on initial gauge-fix (if applicable)
    func_inv_err = 0.0
    if arm in BALANCED_ARMS:
        model.eval()
        with torch.no_grad():
            probe_x = x_val[:64]
            y_before = model(probe_x).clone()
            _apply_gauge_fix(model, arm, optimizer, target_ln_norms=target_ln_norms)
            y_after = model(probe_x).clone()
            func_inv_err = float((y_after - y_before).abs().max().item())

    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 10007 + 13)

    N = x_train.shape[0]
    step = 0
    t0 = time.perf_counter()

    eff_step_vars = []
    eff_step_cvs = []
    orbit_fracs = []
    imbalance_hist = []
    norm_cv_hist = []

    for ep in range(start_epoch, epochs):
        model.train()
        perm = torch.randperm(N, device=device, generator=gen)
        prev_ep_w = [l.weight.detach().clone() for l in layers]

        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            if augment_cifar:
                xb = st.gpu_cifar_augment(xb, gen=gen)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda" and isinstance(model, st.ConvNetCIFAR))):
                loss = F.cross_entropy(model(xb), yb)
            if not torch.isfinite(loss):
                # Early-exit on divergence (e.g., imbalanced-init standard SGD)
                break
            loss.backward()

            if arm == "orbit_proj_grad":
                gw = [l.weight.grad for l in layers]
                gb = [l.bias.grad if l.bias is not None else None for l in layers]
                st.project_tensors_gauge_orthogonal(layers, gw, gb, use_layernorm=use_ln, n_passes=2)
                optimizer.step()
            elif arm == "orbit_proj_step":
                # Snapshot before optimizer step, compute Delta theta, project Delta theta orthogonal to gauge orbit!
                w_before = [l.weight.detach().clone() for l in layers]
                b_before = [l.bias.detach().clone() if l.bias is not None else None for l in layers]
                optimizer.step()
                with torch.no_grad():
                    dw = [l.weight.detach() - wb for l, wb in zip(layers, w_before)]
                    db = [
                        (l.bias.detach() - bb) if (l.bias is not None and bb is not None) else None
                        for l, bb in zip(layers, b_before)
                    ]
                    # Project Delta theta orthogonal to gauge tangent at w_before
                    # Temporarily restore w_before, project, then add projected delta
                    for l, wb, bb in zip(layers, w_before, b_before):
                        l.weight.copy_(wb)
                        if l.bias is not None and bb is not None:
                            l.bias.copy_(bb)
                    st.project_tensors_gauge_orthogonal(layers, dw, db, use_layernorm=use_ln, n_passes=2)
                    for l, dwi, dbi in zip(layers, dw, db):
                        l.weight.add_(dwi)
                        if l.bias is not None and dbi is not None:
                            l.bias.add_(dbi)
            else:
                optimizer.step()

            step += 1
            if arm in BALANCED_ARMS:
                if step % gauge_every == 0:
                    _apply_gauge_fix(model, arm, optimizer, target_ln_norms=target_ln_norms)

        # Check for NaN divergence after epoch
        if any(not torch.isfinite(l.weight).all() for l in layers):
            eff_step_vars.append(float("nan"))
            eff_step_cvs.append(float("nan"))
            orbit_fracs.append(float("nan"))
            imbalance_hist.append(float("nan"))
            norm_cv_hist.append(float("nan"))
            break
        # End-of-epoch gauge geometry diagnostics
        gm = st.compute_gauge_metrics(layers, prev_weights=prev_ep_w, use_layernorm=use_ln)
        eff_step_vars.append(gm["eff_step_var"])
        eff_step_cvs.append(gm["eff_step_cv"])
        orbit_fracs.append(gm["gauge_orbit_energy_frac"])
        imbalance_hist.append(gm["neuron_imbalance"])
        norm_cv_hist.append(gm["layer_norm_cv"])

    # Final exact gauge-fix check if balanced arm
    if arm in BALANCED_ARMS:
        _apply_gauge_fix(model, arm, optimizer, target_ln_norms=target_ln_norms)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_time = time.perf_counter() - t0

    train_loss, train_acc = eval_classifier(model, x_train[:10000], y_train[:10000])
    val_loss, val_acc = eval_classifier(model, x_val, y_val)
    final_gm = st.compute_gauge_metrics(layers, use_layernorm=use_ln)

    return {
        "arm": arm,
        "opt": opt_name,
        "seed": seed,
        "train_loss": float(train_loss),
        "train_acc": float(train_acc),
        "val_loss": float(val_loss),
        "val_acc": float(val_acc),
        "final_layer_norm_cv": final_gm["layer_norm_cv"],
        "final_layer_log_norm_var": final_gm["layer_log_norm_var"],
        "final_neuron_imbalance": final_gm["neuron_imbalance"],
        "final_total_weight_norm_sq": final_gm["total_weight_norm_sq"],
        "mean_eff_step_var": float(np.mean(eff_step_vars)),
        "mean_eff_step_cv": float(np.mean(eff_step_cvs)),
        "mean_gauge_orbit_energy_frac": float(np.mean(orbit_fracs)),
        "func_invariance_max_err": func_inv_err,
        "wall_time_sec": float(wall_time),
    }


def run_fmnist_mlp_suite(device: torch.device, seeds: List[int]) -> Dict[str, object]:
    print("\n=== Suite 1A: Fashion-MNIST 4-Layer ReLU MLP ===", flush=True)
    x_tr, y_tr, x_va, y_va = st.load_fashion_mnist(device=device)
    eval_fn = lambda m: eval_classifier(m, x_va, y_va)

    raw_runs = []

    # 1. Standard init + AdamW (all 7 arms, including RMS-balanced improved arm)
    adam_arms = [
        "standard",
        "balanced_layer",
        "balanced_neuron",
        "balanced_neuron_covariant",
        "balanced_neuron_rms",
        "orbit_proj_grad",
        "orbit_proj_step",
    ]
    for arm in adam_arms:
        for seed in seeds:
            st.set_seed(seed)
            model = st.ReLUMLP(784, (256, 256, 256), 10).to(device)
            res = train_model_with_gauge(
                model, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=1.5e-3, wd=1e-4,
                epochs=15, batch_size=512, seed=seed, gauge_every=15,
            )
            res["setting"] = "fmnist_mlp_adamw_stdinit"
            raw_runs.append(res)
        accs = [r["val_acc"] for r in raw_runs if r["setting"] == "fmnist_mlp_adamw_stdinit" and r["arm"] == arm]
        imbs = [r["final_neuron_imbalance"] for r in raw_runs if r["setting"] == "fmnist_mlp_adamw_stdinit" and r["arm"] == arm]
        orbs = [r["mean_gauge_orbit_energy_frac"] for r in raw_runs if r["setting"] == "fmnist_mlp_adamw_stdinit" and r["arm"] == arm]
        print(
            f"  [AdamW stdinit] {arm:26s}: acc={np.mean(accs)*100:.2f}±{np.std(accs, ddof=1)*100:.2f}% | "
            f"imb={np.mean(imbs):.4f} | orbit_frac={np.mean(orbs):.4f}",
            flush=True,
        )

    # 2. Standard init + SGD+Momentum (5 arms)
    sgd_arms = ["standard", "balanced_layer", "balanced_neuron_covariant", "balanced_neuron_rms", "orbit_proj_step"]
    for arm in sgd_arms:
        for seed in seeds:
            st.set_seed(seed)
            model = st.ReLUMLP(784, (256, 256, 256), 10).to(device)
            res = train_model_with_gauge(
                model, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="sgd", lr=0.08, wd=1e-4,
                epochs=15, batch_size=512, seed=seed, gauge_every=15,
            )
            res["setting"] = "fmnist_mlp_sgd_stdinit"
            raw_runs.append(res)
        accs = [r["val_acc"] for r in raw_runs if r["setting"] == "fmnist_mlp_sgd_stdinit" and r["arm"] == arm]
        imbs = [r["final_neuron_imbalance"] for r in raw_runs if r["setting"] == "fmnist_mlp_sgd_stdinit" and r["arm"] == arm]
        print(
            f"  [SGD   stdinit] {arm:26s}: acc={np.mean(accs)*100:.2f}±{np.std(accs, ddof=1)*100:.2f}% | "
            f"imb={np.mean(imbs):.4f}",
            flush=True,
        )

    # 3. Function-Identical Gauge-Imbalanced Init Stress Test (SGD + AdamW)
    for opt_name, lr in [("sgd", 0.08), ("adamw", 1.5e-3)]:
        setting = f"fmnist_mlp_{opt_name}_imbal_init"
        for arm in ["standard", "balanced_layer", "balanced_neuron_covariant", "balanced_neuron_rms", "orbit_proj_step"]:
            for seed in seeds:
                st.set_seed(seed)
                model = st.ReLUMLP(784, (256, 256, 256), 10).to(device)
                apply_imbalanced_gauge_transform_mlp_(model, scales=(4.0, 0.25, 4.0))
                res = train_model_with_gauge(
                    model, x_tr, y_tr, x_va, y_va,
                    arm=arm, opt_name=opt_name, lr=lr, wd=1e-4,
                    epochs=15, batch_size=512, seed=seed, gauge_every=15,
                )
                res["setting"] = setting
                raw_runs.append(res)
            accs = [r["val_acc"] for r in raw_runs if r["setting"] == setting and r["arm"] == arm]
            step_cvs = [r["mean_eff_step_cv"] for r in raw_runs if r["setting"] == setting and r["arm"] == arm]
            print(
                f"  [{opt_name.upper():5s} imbal  ] {arm:26s}: acc={np.mean(accs)*100:.2f}±{np.std(accs, ddof=1)*100:.2f}% | "
                f"eff_step_cv={np.mean(step_cvs):.3f}",
                flush=True,
            )

    # 4. Linear Mode Connectivity (LMC) Barrier from shared early fork (epoch 2 -> 15)
    print("  Running Fashion-MNIST MLP LMC Fork Barrier (5 seeds)...", flush=True)
    lmc_runs = []
    lmc_arms = ["standard", "balanced_layer", "balanced_neuron_covariant", "balanced_neuron_rms", "orbit_proj_step"]
    for arm in lmc_arms:
        for seed in seeds:
            st.set_seed(seed)
            base = st.ReLUMLP(784, (256, 256, 256), 10).to(device)
            # Shared warmup for 2 epochs
            train_model_with_gauge(
                base, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=1.5e-3, wd=1e-4,
                epochs=2, batch_size=512, seed=seed, gauge_every=15,
            )
            model_a = copy.deepcopy(base)
            model_b = copy.deepcopy(base)
            res_a = train_model_with_gauge(
                model_a, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=1.5e-3, wd=1e-4,
                epochs=15, start_epoch=2, batch_size=512, seed=seed * 100 + 1, gauge_every=15,
            )
            res_b = train_model_with_gauge(
                model_b, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=1.5e-3, wd=1e-4,
                epochs=15, start_epoch=2, batch_size=512, seed=seed * 100 + 2, gauge_every=15,
            )
            lmc_direct = st.evaluate_lmc_barrier(model_a, model_b, eval_fn, n_points=11)

            # Gauge-mismatched interpolation stress test: apply exact function-preserving
            # scale-gauge drift (2.5, 0.4, 2.5) to branch B (f_B(x) identical!)
            mb_drift = copy.deepcopy(model_b)
            apply_imbalanced_gauge_transform_mlp_(mb_drift, scales=(2.5, 0.4, 2.5))
            lmc_gauge_drifted = st.evaluate_lmc_barrier(model_a, mb_drift, eval_fn, n_points=11)

            # Post-hoc Coulomb gauge-fixing on the gauge-drifted pair (restores canonical slice!)
            ma_c = copy.deepcopy(model_a)
            mb_c = copy.deepcopy(mb_drift)
            st.balanced_norm_gauge_fix_mlp(ma_c, mode="neuron", n_sweeps=5)
            st.balanced_norm_gauge_fix_mlp(mb_c, mode="neuron", n_sweeps=5)
            lmc_posthoc_coulomb = st.evaluate_lmc_barrier(ma_c, mb_c, eval_fn, n_points=11)

            lmc_runs.append({
                "setting": "fmnist_mlp_lmc_fork_adamw",
                "arm": arm,
                "seed": seed,
                "endpoint_mean_acc": 0.5 * (res_a["val_acc"] + res_b["val_acc"]),
                "endpoint_mean_loss": 0.5 * (res_a["val_loss"] + res_b["val_loss"]),
                "direct_max_loss_barrier": lmc_direct["max_loss_barrier"],
                "direct_mid_loss_barrier": lmc_direct["midpoint_loss_barrier"],
                "direct_max_acc_drop": lmc_direct["max_acc_drop"],
                "gauge_drifted_max_loss_barrier": lmc_gauge_drifted["max_loss_barrier"],
                "gauge_drifted_max_acc_drop": lmc_gauge_drifted["max_acc_drop"],
                "posthoc_coulomb_max_loss_barrier": lmc_posthoc_coulomb["max_loss_barrier"],
                "posthoc_coulomb_max_acc_drop": lmc_posthoc_coulomb["max_acc_drop"],
                "direct_losses": lmc_direct["losses"],
            })
        bs = [r["direct_max_loss_barrier"] for r in lmc_runs if r["arm"] == arm]
        gd = [r["gauge_drifted_max_loss_barrier"] for r in lmc_runs if r["arm"] == arm]
        pc = [r["posthoc_coulomb_max_loss_barrier"] for r in lmc_runs if r["arm"] == arm]
        print(
            f"  [LMC Fork] {arm:26s}: direct={np.mean(bs):.4f}±{np.std(bs, ddof=1):.4f} | "
            f"gauge_drifted={np.mean(gd):.4f} -> posthoc_coulomb={np.mean(pc):.4f}",
            flush=True,
        )

    # 5. Independent-Init Git Re-Basin Permutation Alignment + Coulomb Gauge-Fixing (5 pairs)
    print("  Running Independent-Init Permutation-Aligned LMC (5 pairs)...", flush=True)
    rebasin_runs = []
    for arm in ["standard", "balanced_neuron_covariant", "balanced_neuron_rms"]:
        for seed in seeds:
            st.set_seed(seed * 10 + 1)
            ma = st.ReLUMLP(784, (256, 256, 256), 10).to(device)
            train_model_with_gauge(
                ma, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=1.5e-3, wd=1e-4,
                epochs=15, batch_size=512, seed=seed * 10 + 1, gauge_every=15,
            )
            st.set_seed(seed * 10 + 2)
            mb = st.ReLUMLP(784, (256, 256, 256), 10).to(device)
            train_model_with_gauge(
                mb, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=1.5e-3, wd=1e-4,
                epochs=15, batch_size=512, seed=seed * 10 + 2, gauge_every=15,
            )
            lmc_naive = st.evaluate_lmc_barrier(ma, mb, eval_fn, n_points=11)
            mb_perm = st.align_mlp_permutations(ma, mb)
            lmc_perm = st.evaluate_lmc_barrier(ma, mb_perm, eval_fn, n_points=11)
            rebasin_runs.append({
                "setting": "fmnist_mlp_lmc_rebasin_adamw",
                "arm": arm,
                "seed": seed,
                "naive_max_loss_barrier": lmc_naive["max_loss_barrier"],
                "rebasin_max_loss_barrier": lmc_perm["max_loss_barrier"],
                "rebasin_max_acc_drop": lmc_perm["max_acc_drop"],
            })
        nb = [r["naive_max_loss_barrier"] for r in rebasin_runs if r["arm"] == arm]
        rb = [r["rebasin_max_loss_barrier"] for r in rebasin_runs if r["arm"] == arm]
        print(
            f"  [Re-Basin] {arm:26s}: naive_barrier={np.mean(nb):.4f} -> perm_aligned={np.mean(rb):.4f}±{np.std(rb, ddof=1):.4f}",
            flush=True,
        )

    return {"raw_runs": raw_runs, "lmc_runs": lmc_runs, "rebasin_runs": rebasin_runs}


def run_cifar_conv_suite(device: torch.device, seeds: List[int]) -> Dict[str, object]:
    print("\n=== Suite 1B: CIFAR-10 ConvNet (Pure ReLU & LayerNorm) ===", flush=True)
    x_tr, y_tr, x_va, y_va = st.load_cifar10(device=device)
    eval_fn = lambda m: eval_classifier(m, x_va, y_va, batch_size=512)

    raw_runs = []
    lmc_runs = []

    # 1. Pure ReLU ConvNet (exact cross-layer positive homogeneity, 3 seeds)
    c_seeds = seeds[:3]
    relu_arms = ["standard", "balanced_layer", "balanced_neuron_covariant", "balanced_neuron_rms", "orbit_proj_step"]
    for arm in relu_arms:
        for seed in c_seeds:
            st.set_seed(seed)
            model = st.ConvNetCIFAR(widths=(32, 64, 64, 128), hidden_fc=128, use_layernorm=False).to(device)
            res = train_model_with_gauge(
                model, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=2e-3, wd=1e-4,
                epochs=15, batch_size=512, seed=seed, augment_cifar=True, gauge_every=15,
            )
            res["setting"] = "cifar10_conv_relu_adamw"
            raw_runs.append(res)
        accs = [r["val_acc"] for r in raw_runs if r["setting"] == "cifar10_conv_relu_adamw" and r["arm"] == arm]
        imbs = [r["final_neuron_imbalance"] for r in raw_runs if r["setting"] == "cifar10_conv_relu_adamw" and r["arm"] == arm]
        orbs = [r["mean_gauge_orbit_energy_frac"] for r in raw_runs if r["setting"] == "cifar10_conv_relu_adamw" and r["arm"] == arm]
        print(
            f"  [CIFAR ReLUConv] {arm:26s}: acc={np.mean(accs)*100:.2f}±{np.std(accs, ddof=1)*100:.2f}% | "
            f"imb={np.mean(imbs):.4f} | orbit_frac={np.mean(orbs):.4f}",
            flush=True,
        )

    # LMC Fork on Pure ReLU ConvNet (3 seeds)
    for arm in ["standard", "balanced_neuron_covariant", "balanced_neuron_rms", "orbit_proj_step"]:
        for seed in c_seeds:
            st.set_seed(seed)
            base = st.ConvNetCIFAR(widths=(32, 64, 64, 128), hidden_fc=128, use_layernorm=False).to(device)
            train_model_with_gauge(
                base, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=2e-3, wd=1e-4,
                epochs=2, batch_size=512, seed=seed, augment_cifar=True, gauge_every=15,
            )
            ma, mb = copy.deepcopy(base), copy.deepcopy(base)
            ra = train_model_with_gauge(
                ma, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=2e-3, wd=1e-4,
                epochs=15, start_epoch=2, batch_size=512, seed=seed * 100 + 1, augment_cifar=True, gauge_every=15,
            )
            rb = train_model_with_gauge(
                mb, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=2e-3, wd=1e-4,
                epochs=15, start_epoch=2, batch_size=512, seed=seed * 100 + 2, augment_cifar=True, gauge_every=15,
            )
            lmc = st.evaluate_lmc_barrier(ma, mb, eval_fn, n_points=11)
            lmc_runs.append({
                "setting": "cifar10_conv_relu_lmc_fork",
                "arm": arm,
                "seed": seed,
                "endpoint_mean_acc": 0.5 * (ra["val_acc"] + rb["val_acc"]),
                "direct_max_loss_barrier": lmc["max_loss_barrier"],
                "direct_max_acc_drop": lmc["max_acc_drop"],
            })
        bs = [r["direct_max_loss_barrier"] for r in lmc_runs if r["setting"] == "cifar10_conv_relu_lmc_fork" and r["arm"] == arm]
        print(f"  [CIFAR ReLU LMC] {arm:26s}: max_loss_barrier={np.mean(bs):.4f}±{np.std(bs, ddof=1):.4f}", flush=True)

    # 2. LayerNorm ConvNet (exact single-layer radial scale gauge, 3 seeds)
    ln_arms = ["standard", "balanced_sphere_covariant", "orbit_proj_grad", "orbit_proj_step"]
    for arm in ln_arms:
        for seed in c_seeds:
            st.set_seed(seed)
            model = st.ConvNetCIFAR(widths=(32, 64, 64, 128), hidden_fc=128, use_layernorm=True).to(device)
            res = train_model_with_gauge(
                model, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=2e-3, wd=1e-4,
                epochs=15, batch_size=512, seed=seed, augment_cifar=True, gauge_every=15,
            )
            res["setting"] = "cifar10_conv_ln_adamw"
            raw_runs.append(res)
        accs = [r["val_acc"] for r in raw_runs if r["setting"] == "cifar10_conv_ln_adamw" and r["arm"] == arm]
        orbs = [r["mean_gauge_orbit_energy_frac"] for r in raw_runs if r["setting"] == "cifar10_conv_ln_adamw" and r["arm"] == arm]
        cvs = [r["mean_eff_step_cv"] for r in raw_runs if r["setting"] == "cifar10_conv_ln_adamw" and r["arm"] == arm]
        print(
            f"  [CIFAR LN-Conv ] {arm:26s}: acc={np.mean(accs)*100:.2f}±{np.std(accs, ddof=1)*100:.2f}% | "
            f"eff_step_cv={np.mean(cvs):.3f} | orbit_frac={np.mean(orbs):.4f}",
            flush=True,
        )

    # LMC Fork on LayerNorm ConvNet (3 seeds)
    for arm in ["standard", "balanced_sphere_covariant", "orbit_proj_step"]:
        for seed in c_seeds:
            st.set_seed(seed)
            base = st.ConvNetCIFAR(widths=(32, 64, 64, 128), hidden_fc=128, use_layernorm=True).to(device)
            layers_b, _ = _get_layers(base)
            tgt_norms = {}
            with torch.no_grad():
                for idx in range(len(layers_b) - 1):
                    l = layers_b[idx]
                    sq = l.weight.pow(2).sum() + (l.bias.pow(2).sum() if l.bias is not None else 0.0)
                    tgt_norms[f"l{idx}"] = float(torch.sqrt(sq).item())
            train_model_with_gauge(
                base, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=2e-3, wd=1e-4,
                epochs=2, batch_size=512, seed=seed, augment_cifar=True, gauge_every=15, target_ln_norms=tgt_norms,
            )
            ma, mb = copy.deepcopy(base), copy.deepcopy(base)
            ra = train_model_with_gauge(
                ma, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=2e-3, wd=1e-4,
                epochs=15, start_epoch=2, batch_size=512, seed=seed * 100 + 1, augment_cifar=True, gauge_every=15, target_ln_norms=tgt_norms,
            )
            rb = train_model_with_gauge(
                mb, x_tr, y_tr, x_va, y_va,
                arm=arm, opt_name="adamw", lr=2e-3, wd=1e-4,
                epochs=15, start_epoch=2, batch_size=512, seed=seed * 100 + 2, augment_cifar=True, gauge_every=15, target_ln_norms=tgt_norms,
            )
            lmc = st.evaluate_lmc_barrier(ma, mb, eval_fn, n_points=11)
            lmc_runs.append({
                "setting": "cifar10_conv_ln_lmc_fork",
                "arm": arm,
                "seed": seed,
                "endpoint_mean_acc": 0.5 * (ra["val_acc"] + rb["val_acc"]),
                "direct_max_loss_barrier": lmc["max_loss_barrier"],
                "direct_max_acc_drop": lmc["max_acc_drop"],
            })
        bs = [r["direct_max_loss_barrier"] for r in lmc_runs if r["setting"] == "cifar10_conv_ln_lmc_fork" and r["arm"] == arm]
        print(f"  [CIFAR LN LMC  ] {arm:26s}: max_loss_barrier={np.mean(bs):.4f}±{np.std(bs, ddof=1):.4f}", flush=True)

    return {"raw_runs": raw_runs, "lmc_runs": lmc_runs}


def summarize_group(rows: List[Dict[str, object]], group_keys: List[str], metric_keys: List[str]) -> List[Dict[str, object]]:
    groups: Dict[Tuple, List[Dict[str, object]]] = {}
    for r in rows:
        k = tuple(r[gk] for gk in group_keys)
        groups.setdefault(k, []).append(r)
    summary = []
    for k, items in groups.items():
        entry = {gk: kv for gk, kv in zip(group_keys, k)}
        entry["n_seeds"] = len(items)
        for mk in metric_keys:
            if mk in items[0]:
                entry[mk] = agg_stats([float(it[mk]) for it in items])
        summary.append(entry)
    return summary


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    keys = [k for k in rows[0].keys() if not isinstance(rows[0][k], (list, dict))]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Suite 1 (Gauge-Fixing) on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    seeds = [42, 43, 44, 45, 46]

    fmnist = run_fmnist_mlp_suite(device, seeds)
    cifar = run_cifar_conv_suite(device, seeds)

    all_raw = fmnist["raw_runs"] + cifar["raw_runs"]
    all_lmc = fmnist["lmc_runs"] + cifar["lmc_runs"]
    all_rebasin = fmnist["rebasin_runs"]

    train_summary = summarize_group(
        all_raw,
        ["setting", "arm"],
        [
            "val_acc",
            "val_loss",
            "train_loss",
            "final_layer_norm_cv",
            "final_neuron_imbalance",
            "mean_eff_step_var",
            "mean_eff_step_cv",
            "mean_gauge_orbit_energy_frac",
            "func_invariance_max_err",
            "wall_time_sec",
        ],
    )
    lmc_summary = summarize_group(
        all_lmc,
        ["setting", "arm"],
        [
            "endpoint_mean_acc",
            "direct_max_loss_barrier",
            "direct_max_acc_drop",
            "gauge_drifted_max_loss_barrier",
            "posthoc_coulomb_max_loss_barrier",
        ],
    )
    rebasin_summary = summarize_group(
        all_rebasin,
        ["setting", "arm"],
        ["naive_max_loss_barrier", "rebasin_max_loss_barrier", "rebasin_max_acc_drop"],
    )

    payload = {
        "suite": "gauge_fixing",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seeds": seeds,
        "summary_training": train_summary,
        "summary_lmc": lmc_summary,
        "summary_rebasin": rebasin_summary,
        "raw_training": all_raw,
        "raw_lmc": all_lmc,
        "raw_rebasin": all_rebasin,
    }
    json_path = RESULTS_DIR / "suite1_gauge_fixing.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    write_csv(RESULTS_DIR / "suite1_gauge_training.csv", all_raw)
    write_csv(RESULTS_DIR / "suite1_gauge_lmc.csv", all_lmc)
    write_csv(RESULTS_DIR / "suite1_gauge_rebasin.csv", all_rebasin)
    print(f"\nSaved Suite 1 results to {json_path}", flush=True)


if __name__ == "__main__":
    main()
