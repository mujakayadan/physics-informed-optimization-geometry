r"""
Suite 3: Renormalization Group (RG) Spectral Relevance Pruning

Benchmarks (5 seeds each, sparsity in {0.50, 0.70, 0.85, 0.90}, global unstructured pruning):
  3A. Fashion-MNIST 4-layer ReLU MLP (784 -> 256 -> 256 -> 256 -> 10)
  3B. CIFAR-10 ConvNet (4-Conv + 2-FC, trained with GPU data augmentation)
  3C. Gauge-Imbalanced ReLU MLP (EXACT same trained function as 3A, transformed along the
      scale-gauge orbit (4, 1/4, 4)): tests gauge-invariance of pruning criteria!

Methods compared:
  - magnitude        : Static Magnitude |W_ij| (baseline)
  - taylor_molchanov : First-Order Taylor E[|W_ij * g_ij|] (strong baseline)
  - taylor_signed    : Signed-average First-Order Taylor |W_ij * E[g_ij]| (ablation)
  - uv_wanda         : Pure UV activation-weighted |W_ij| * ||A_uv_j|| (ablation, no RG)
  - uv_bilinear      : Pure UV bilinear |W_ij| * ||G_uv_i|| * ||A_uv_j|| (ablation, isolates RG!)
  - rg_act           : Forward RG Spectral Relevance (activation IR/UV survival)
  - rg_flow          : Full RG-Flow Spectral Relevance (forward + backward IR/UV survival, gauge-invariant)
  - rg_hybrid        : Hybrid UV-IR RG Spectral Relevance (blends UV energy with RG survival factor)

Measures BOTH zero-shot post-pruning accuracy/loss AND post-fine-tuning (5 epochs masked FT)
accuracy/loss across all sparsity levels and seeds, plus scoring wall-clock time and RG diagnostics.

Saves full raw + aggregated JSON and CSV to:
  experiments/structure/results/
"""

from __future__ import annotations

import copy
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
def eval_clf(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1024) -> Tuple[float, float]:
    model.eval()
    loss_sum, corr = 0.0, 0
    N = x.shape[0]
    for i in range(0, N, batch_size):
        xb, yb = x[i : i + batch_size], y[i : i + batch_size]
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        corr += (logits.argmax(dim=-1) == yb).sum().item()
    return loss_sum / N, corr / N


def train_dense_model(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    augment_cifar: bool = False,
) -> None:
    device = x_tr.device
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 1009 + 7)
    N = x_tr.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device, generator=gen)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x_tr[idx], y_tr[idx]
            if augment_cifar:
                xb = st.gpu_cifar_augment(xb, gen=gen)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda" and isinstance(model, st.ConvNetCIFAR))):
                loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()


def masked_finetune(
    model: nn.Module,
    masks: Dict[str, torch.Tensor],
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    augment_cifar: bool = False,
) -> None:
    device = x_tr.device
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 3137 + 99)
    N = x_tr.shape[0]
    prunable = st.get_prunable_layers(model)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device, generator=gen)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x_tr[idx], y_tr[idx]
            if augment_cifar:
                xb = st.gpu_cifar_augment(xb, gen=gen)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda" and isinstance(model, st.ConvNetCIFAR))):
                loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            with torch.no_grad():
                for name, m in prunable:
                    if m.weight.grad is not None:
                        m.weight.grad.mul_(masks[name])
            opt.step()
            with torch.no_grad():
                for name, m in prunable:
                    m.weight.mul_(masks[name])


@torch.no_grad()
def apply_imbalanced_gauge_mlp_(model: st.ReLUMLP, scales: Tuple[float, ...] = (4.0, 0.25, 4.0)) -> None:
    layers = list(model.layers)
    K = len(layers)
    s_prev = 1.0
    for idx, l in enumerate(layers):
        s_curr = scales[idx] if idx < K - 1 else 1.0
        l.weight.mul_(s_curr / s_prev)
        if l.bias is not None and idx < K - 1:
            l.bias.mul_(s_curr)
        s_prev = s_curr


METHODS = [
    "magnitude",
    "taylor_molchanov",
    "taylor_signed",
    "uv_wanda",
    "uv_bilinear",
    "rg_act",
    "rg_flow",
    "rg_hybrid",
]
SPARSITIES = [0.50, 0.70, 0.85, 0.90]


def compute_scores_for_method(
    method: str,
    model: nn.Module,
    x_cal: torch.Tensor,
    y_cal: torch.Tensor,
    criterion: nn.Module,
) -> Tuple[Dict[str, torch.Tensor], float, Dict[str, Dict[str, float]]]:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    diag: Dict[str, Dict[str, float]] = {}

    if method == "magnitude":
        scores = st.compute_magnitude_scores(model)
    elif method == "taylor_molchanov":
        scores = st.compute_taylor_scores(model, x_cal, y_cal, criterion, batch_size=32, mode="molchanov")
    elif method == "taylor_signed":
        scores = st.compute_taylor_scores(model, x_cal, y_cal, criterion, batch_size=32, mode="signed_avg")
    elif method in ("uv_wanda", "uv_bilinear", "rg_act", "rg_flow", "rg_hybrid"):
        scores, diag = st.compute_rg_spectral_scores(
            model, x_cal, y_cal, criterion,
            batch_size=64, coarse_block=8, gamma=0.5, mode=method,
        )
    else:
        raise ValueError(method)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return scores, elapsed, diag


def run_pruning_benchmark(
    setting: str,
    model_fn,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    seeds: List[int],
    train_epochs: int,
    ft_epochs: int,
    lr: float,
    ft_lr: float,
    augment_cifar: bool = False,
    imbalance_mlp: bool = False,
    cal_size: int = 2048,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    print(f"\n=== Suite 3 ({setting}) ===", flush=True)
    criterion = nn.CrossEntropyLoss()
    rows: List[Dict[str, object]] = []
    rg_diags_all: List[Dict[str, object]] = []

    for seed in seeds:
        st.set_seed(seed)
        base_model = model_fn()
        train_dense_model(base_model, x_tr, y_tr, epochs=train_epochs, lr=lr, batch_size=512, seed=seed, augment_cifar=augment_cifar)
        if imbalance_mlp:
            apply_imbalanced_gauge_mlp_(base_model, scales=(4.0, 0.25, 4.0))

        dense_loss, dense_acc = eval_clf(base_model, x_va, y_va)
        print(f"  Seed {seed} dense val_acc={dense_acc*100:.2f}% (loss={dense_loss:.4f})", flush=True)

        # Calibration subset strictly from TRAIN split (zero test leakage)
        cal_gen = torch.Generator(device=x_tr.device)
        cal_gen.manual_seed(seed * 557 + 11)
        cal_idx = torch.randperm(x_tr.shape[0], device=x_tr.device, generator=cal_gen)[:cal_size]
        x_cal, y_cal = x_tr[cal_idx], y_tr[cal_idx]

        for method in METHODS:
            scores, score_time, diag = compute_scores_for_method(method, base_model, x_cal, y_cal, criterion)
            if method == "rg_flow" and diag:
                rg_diags_all.append({"setting": setting, "seed": seed, "layers": diag})

            for sp in SPARSITIES:
                pruned = copy.deepcopy(base_model)
                masks = st.build_pruning_masks(pruned, scores, sparsity=sp, global_pruning=True)
                achieved_sp = st.apply_masks_(pruned, masks)
                zs_loss, zs_acc = eval_clf(pruned, x_va, y_va)

                masked_finetune(
                    pruned, masks, x_tr, y_tr,
                    epochs=ft_epochs, lr=ft_lr, batch_size=512,
                    seed=seed, augment_cifar=augment_cifar,
                )
                ft_loss, ft_acc = eval_clf(pruned, x_va, y_va)

                rows.append({
                    "setting": setting,
                    "seed": seed,
                    "method": method,
                    "sparsity": sp,
                    "achieved_sparsity": achieved_sp,
                    "dense_acc": dense_acc,
                    "dense_loss": dense_loss,
                    "zeroshot_acc": zs_acc,
                    "zeroshot_loss": zs_loss,
                    "finetuned_acc": ft_acc,
                    "finetuned_loss": ft_loss,
                    "scoring_time_sec": score_time,
                })

    # Print summary table for this setting
    for sp in SPARSITIES:
        print(f"  --- Sparsity {int(sp*100)}% ---", flush=True)
        for method in METHODS:
            sub = [r for r in rows if r["method"] == method and r["sparsity"] == sp]
            zs = [r["zeroshot_acc"] for r in sub]
            ft = [r["finetuned_acc"] for r in sub]
            st_t = [r["scoring_time_sec"] for r in sub]
            print(
                f"    {method:18s}: ZS={np.mean(zs)*100:6.2f}±{np.std(zs, ddof=1)*100:4.2f}% | "
                f"FT={np.mean(ft)*100:6.2f}±{np.std(ft, ddof=1)*100:4.2f}% | score_t={np.mean(st_t):.3f}s",
                flush=True,
            )

    return rows, rg_diags_all


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Suite 3 (RG Spectral Relevance Pruning) on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    seeds = [42, 43, 44, 45, 46]

    xf_tr, yf_tr, xf_va, yf_va = st.load_fashion_mnist(device=device)
    xc_tr, yc_tr, xc_va, yc_va = st.load_cifar10(device=device)

    rows_3a, diag_3a = run_pruning_benchmark(
        setting="fmnist_mlp",
        model_fn=lambda: st.ReLUMLP(784, (256, 256, 256), 10).to(device),
        x_tr=xf_tr, y_tr=yf_tr, x_va=xf_va, y_va=yf_va,
        seeds=seeds, train_epochs=15, ft_epochs=3, lr=1.5e-3, ft_lr=5e-4,
        augment_cifar=False, imbalance_mlp=False, cal_size=2048,
    )

    rows_3c, diag_3c = run_pruning_benchmark(
        setting="fmnist_mlp_gauge_imbalanced",
        model_fn=lambda: st.ReLUMLP(784, (256, 256, 256), 10).to(device),
        x_tr=xf_tr, y_tr=yf_tr, x_va=xf_va, y_va=yf_va,
        seeds=seeds, train_epochs=15, ft_epochs=3, lr=1.5e-3, ft_lr=5e-4,
        augment_cifar=False, imbalance_mlp=True, cal_size=2048,
    )

    rows_3b, diag_3b = run_pruning_benchmark(
        setting="cifar10_conv",
        model_fn=lambda: st.ConvNetCIFAR(widths=(32, 64, 64, 128), hidden_fc=128, use_layernorm=True).to(device),
        x_tr=xc_tr, y_tr=yc_tr, x_va=xc_va, y_va=yc_va,
        seeds=seeds[:3], train_epochs=15, ft_epochs=2, lr=2e-3, ft_lr=5e-4,
        augment_cifar=True, imbalance_mlp=False, cal_size=1024,
    )

    all_rows = rows_3a + rows_3c + rows_3b

    # Aggregate summary
    summary = []
    for setting in ["fmnist_mlp", "fmnist_mlp_gauge_imbalanced", "cifar10_conv"]:
        for sp in SPARSITIES:
            for method in METHODS:
                sub = [r for r in all_rows if r["setting"] == setting and r["sparsity"] == sp and r["method"] == method]
                if not sub:
                    continue
                summary.append({
                    "setting": setting,
                    "sparsity": sp,
                    "method": method,
                    "n_seeds": len(sub),
                    "dense_acc": agg_stats([r["dense_acc"] for r in sub]),
                    "zeroshot_acc": agg_stats([r["zeroshot_acc"] for r in sub]),
                    "zeroshot_loss": agg_stats([r["zeroshot_loss"] for r in sub]),
                    "finetuned_acc": agg_stats([r["finetuned_acc"] for r in sub]),
                    "finetuned_loss": agg_stats([r["finetuned_loss"] for r in sub]),
                    "scoring_time_sec": agg_stats([r["scoring_time_sec"] for r in sub]),
                })

    payload = {
        "suite": "rg_spectral_pruning",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seeds": seeds,
        "sparsities": SPARSITIES,
        "methods": METHODS,
        "summary": summary,
        "rg_diagnostics": diag_3a + diag_3c + diag_3b,
        "raw": all_rows,
    }
    json_path = RESULTS_DIR / "suite3_rg_pruning.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    csv_path = RESULTS_DIR / "suite3_rg_pruning.csv"
    keys = list(all_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nSaved Suite 3 results to {json_path}", flush=True)


if __name__ == "__main__":
    main()
