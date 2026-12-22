r"""
Suite 3B-Clean: Fixed Conv2d Prime-Stride RG Spectral Relevance Pruning on CIFAR-10 ConvNet.

Fixes the power-of-2 spatial stride border-aliasing bug in Conv2d patch subsampling and evaluates
BOTH global AND layer-wise pruning at 50%, 70%, 85%, 90% sparsity across 3 seeds on CIFAR-10 ConvNet.

Saves:
  - experiments/structure/results/suite3b_cifar_clean.json & .csv
  - Updates the `cifar10_conv` rows inside `suite3_rg_pruning.json` & `suite3_rg_pruning.csv` so all
    persisted artifacts reflect the clean, bug-free Conv2d RG implementation.
"""

from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import structure as st
from run_rg_pruning import agg_stats, eval_clf, train_dense_model, masked_finetune, compute_scores_for_method

RESULTS_DIR = Path(__file__).resolve().parent / "results"
METHODS = ["magnitude", "taylor_molchanov", "taylor_signed", "uv_wanda", "uv_bilinear", "rg_act", "rg_flow", "rg_hybrid"]
SPARSITIES = [0.50, 0.70, 0.85, 0.90]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Suite 3B-Clean (CIFAR-10 ConvNet Global & Layer-Wise RG Pruning) on {device}", flush=True)
    xc_tr, yc_tr, xc_va, yc_va = st.load_cifar10(device=device)
    criterion = nn.CrossEntropyLoss()
    seeds = [42, 43, 44]

    global_rows: List[Dict[str, object]] = []
    layer_rows: List[Dict[str, object]] = []
    rg_diags: List[Dict[str, object]] = []

    for seed in seeds:
        st.set_seed(seed)
        base_model = st.ConvNetCIFAR(widths=(32, 64, 64, 128), hidden_fc=128, use_layernorm=True).to(device)
        train_dense_model(base_model, xc_tr, yc_tr, epochs=15, lr=2e-3, batch_size=512, seed=seed, augment_cifar=True)
        dense_loss, dense_acc = eval_clf(base_model, xc_va, yc_va)
        print(f"  Seed {seed} dense val_acc={dense_acc*100:.2f}% (loss={dense_loss:.4f})", flush=True)

        cal_gen = torch.Generator(device=device)
        cal_gen.manual_seed(seed * 557 + 11)
        cal_idx = torch.randperm(xc_tr.shape[0], device=device, generator=cal_gen)[:1024]
        x_cal, y_cal = xc_tr[cal_idx], yc_tr[cal_idx]

        for method in METHODS:
            scores, score_time, diag = compute_scores_for_method(method, base_model, x_cal, y_cal, criterion)
            if method == "rg_flow" and diag:
                rg_diags.append({"setting": "cifar10_conv", "seed": seed, "layers": diag})

            for sp in SPARSITIES:
                # 1. Global pruning (ZS + FT)
                p_g = copy.deepcopy(base_model)
                m_g = st.build_pruning_masks(p_g, scores, sparsity=sp, global_pruning=True)
                ach_g = st.apply_masks_(p_g, m_g)
                zs_l_g, zs_a_g = eval_clf(p_g, xc_va, yc_va)
                masked_finetune(p_g, m_g, xc_tr, yc_tr, epochs=2, lr=1e-3, batch_size=1024, seed=seed, augment_cifar=False)
                ft_l_g, ft_a_g = eval_clf(p_g, xc_va, yc_va)
                global_rows.append({
                    "setting": "cifar10_conv",
                    "seed": seed,
                    "method": method,
                    "sparsity": sp,
                    "achieved_sparsity": ach_g,
                    "dense_acc": dense_acc,
                    "dense_loss": dense_loss,
                    "zeroshot_acc": zs_a_g,
                    "zeroshot_loss": zs_l_g,
                    "finetuned_acc": ft_a_g,
                    "finetuned_loss": ft_l_g,
                    "scoring_time_sec": score_time,
                })

                # 2. Layer-wise pruning (ZS + FT)
                p_l = copy.deepcopy(base_model)
                m_l = st.build_pruning_masks(p_l, scores, sparsity=sp, global_pruning=False)
                ach_l = st.apply_masks_(p_l, m_l)
                zs_l_l, zs_a_l = eval_clf(p_l, xc_va, yc_va)
                masked_finetune(p_l, m_l, xc_tr, yc_tr, epochs=2, lr=1e-3, batch_size=1024, seed=seed, augment_cifar=False)
                ft_l_l, ft_a_l = eval_clf(p_l, xc_va, yc_va)
                layer_rows.append({
                    "setting": "cifar10_conv_layerwise",
                    "seed": seed,
                    "method": method,
                    "sparsity": sp,
                    "achieved_sparsity": ach_l,
                    "dense_acc": dense_acc,
                    "dense_loss": dense_loss,
                    "zeroshot_acc": zs_a_l,
                    "zeroshot_loss": zs_l_l,
                    "finetuned_acc": ft_a_l,
                    "finetuned_loss": ft_l_l,
                    "scoring_time_sec": score_time,
                })

    def _summarize(rows, setting_name):
        print(f"\n=== {setting_name} ===", flush=True)
        out = []
        for sp in SPARSITIES:
            print(f"  --- Sparsity {int(sp*100)}% ---", flush=True)
            for method in METHODS:
                sub = [r for r in rows if r["method"] == method and r["sparsity"] == sp]
                zs = [r["zeroshot_acc"] for r in sub]
                ft = [r["finetuned_acc"] for r in sub]
                print(
                    f"    {method:18s}: ZS={np.mean(zs)*100:6.2f}±{np.std(zs, ddof=1)*100:4.2f}% | "
                    f"FT={np.mean(ft)*100:6.2f}±{np.std(ft, ddof=1)*100:4.2f}%",
                    flush=True,
                )
                out.append({
                    "setting": setting_name,
                    "sparsity": sp,
                    "method": method,
                    "n_seeds": len(sub),
                    "dense_acc": agg_stats([r["dense_acc"] for r in sub]),
                    "zeroshot_acc": agg_stats(zs),
                    "zeroshot_loss": agg_stats([r["zeroshot_loss"] for r in sub]),
                    "finetuned_acc": agg_stats(ft),
                    "finetuned_loss": agg_stats([r["finetuned_loss"] for r in sub]),
                    "scoring_time_sec": agg_stats([r["scoring_time_sec"] for r in sub]),
                })
        return out

    sum_g = _summarize(global_rows, "cifar10_conv")
    sum_l = _summarize(layer_rows, "cifar10_conv_layerwise")

    # Save standalone clean CIFAR-10 file
    clean_json = RESULTS_DIR / "suite3b_cifar_clean.json"
    with open(clean_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "suite": "rg_spectral_pruning_cifar_clean",
                "seeds": seeds,
                "summary_global": sum_g,
                "summary_layerwise": sum_l,
                "rg_diagnostics": rg_diags,
                "raw_global": global_rows,
                "raw_layerwise": layer_rows,
            },
            f,
            indent=2,
        )

    # Update suite3_rg_pruning.json & .csv cleanly (keep fmnist_mlp & fmnist_mlp_gauge_imbalanced intact,
    # replace cifar10_conv with clean fixed global + add cifar10_conv_layerwise!)
    s3_path = RESULTS_DIR / "suite3_rg_pruning.json"
    with open(s3_path, "r", encoding="utf-8") as f:
        s3 = json.load(f)

    s3["raw"] = [r for r in s3["raw"] if r["setting"] not in ("cifar10_conv", "cifar10_conv_layerwise")] + global_rows + layer_rows
    s3["summary"] = [s for s in s3["summary"] if s["setting"] not in ("cifar10_conv", "cifar10_conv_layerwise")] + sum_g + sum_l
    s3["rg_diagnostics"] = [d for d in s3["rg_diagnostics"] if d["setting"] != "cifar10_conv"] + rg_diags

    with open(s3_path, "w", encoding="utf-8") as f:
        json.dump(s3, f, indent=2)

    s3_csv = RESULTS_DIR / "suite3_rg_pruning.csv"
    keys = list(s3["raw"][0].keys())
    with open(s3_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(s3["raw"])

    # Remove superseded interim file if present
    old_lw = RESULTS_DIR / "suite3b_cifar_layerwise.json"
    if old_lw.exists():
        old_lw.unlink()
    old_lw_csv = RESULTS_DIR / "suite3b_cifar_layerwise.csv"
    if old_lw_csv.exists():
        old_lw_csv.unlink()

    print(f"\nUpdated {s3_path}, {s3_csv}, and saved {clean_json}", flush=True)


if __name__ == "__main__":
    main()
