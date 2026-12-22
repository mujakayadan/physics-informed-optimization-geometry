r"""
Suite 2: Fermionic Pauli/Slater Log-Det Repulsion for Sparse Top-2 MoE & Multi-Head Attention

Trains a 4-layer causal Transformer with Sparse Top-2 MoE layers (8 experts/layer, 4 heads/layer)
on real character-level TinyShakespeare (1.1M chars, 90/10 split) across 5 deterministic seeds.

Arms:
  (a) unreg_moe              : Unregularized Sparse Top-2 MoE (baseline — exhibits collapse/imbalance)
  (b) switch_lb              : Switch-Transformer Auxiliary Load-Balancing Loss (standard baseline)
  (c) fermi_expert           : Fermionic Slater Log-Det Repulsion on L2-normalized expert outputs
  (d) fermi_attn             : Fermionic Slater Log-Det Repulsion on L2-normalized projected attention head outputs
  (e) switch_plus_fermi_exp  : Combined Switch Load-Balancing + Fermionic Expert Output Repulsion
  (f) fermi_dual_pure        : Pure Fermionic Dual Repulsion (Expert Output + Router-Niche Slater Log-Det, NO Switch LB)
  (g) switch_plus_fermi_both : Combined Switch Load-Balancing + Fermionic Expert + Fermionic Attention Head Repulsion

Saves full raw + aggregated JSON and CSV to:
  experiments/structure/results/
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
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


def sample_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
    gen: torch.Generator,
    offsets: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_i = data.shape[0] - block_size - 1
    ix = torch.randint(0, max_i, (batch_size,), device=data.device, generator=gen)
    idx = ix.unsqueeze(1) + offsets.unsqueeze(0)
    x = data[idx]
    y = data[idx + 1]
    return x, y


@torch.no_grad()
def evaluate_moe_lm(
    model: st.MoETransformerLM,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
    n_batches: int = 40,
) -> Dict[str, float]:
    model.eval()
    eval_gen = torch.Generator(device=val_data.device)
    eval_gen.manual_seed(99991)
    offsets = torch.arange(block_size, device=val_data.device)

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    n_layers = len(model.blocks)
    n_experts = model.n_experts
    layer_f_accum = [torch.zeros(n_experts, device=device) for _ in range(n_layers)]
    exp_eranks = []
    exp_cos = []
    head_eranks = []
    head_cos = []

    for b in range(n_batches):
        x, y = sample_batch(val_data, batch_size, block_size, device, eval_gen, offsets)
        collect_rep = b < 8  # Measure representation rank & cosine over 8 batches (8*64 = 512 probe tokens/layer)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, aux_list = model(
                x,
                compute_fermi_expert=collect_rep,
                compute_fermi_attn=collect_rep,
                probe_tokens=64,
            )
        loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), y.view(-1), reduction="sum")
        total_loss += loss.item()
        total_correct += (logits.argmax(dim=-1) == y).sum().item()
        total_tokens += y.numel()

        for l_idx, aux in enumerate(aux_list):
            layer_f_accum[l_idx].add_(aux["f_e"])
            if collect_rep:
                ev = aux["expert_probe_vecs"]  # (S, E, D)
                exp_cos.append(st.mean_offdiag_cosine(ev))
                # Stack mean-across-tokens and flattened probe matrix for effective rank of expert subspace
                # Reshape (S, E, D) -> (E, S*D) to measure functional rank across the E experts!
                e_mat = ev.permute(1, 0, 2).reshape(n_experts, -1)
                e_mat = e_mat / e_mat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                exp_eranks.append(st.effective_rank(e_mat))

                hv = aux["head_probe_vecs"]  # (S, H, D)
                head_cos.append(st.mean_offdiag_cosine(hv))
                h_mat = hv.permute(1, 0, 2).reshape(model.n_heads, -1)
                h_mat = h_mat / h_mat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                head_eranks.append(st.effective_rank(h_mat))

    # Aggregate routing entropy and dead expert rates across layers
    entropies = []
    dead_1pct = 0
    dead_2p5pct = 0
    min_loads = []
    max_loads = []
    for f_acc in layer_f_accum:
        f = f_acc / n_batches
        f = f / f.sum().clamp_min(1e-12)
        ent = -(f * torch.log(f.clamp_min(1e-12))).sum().item()
        entropies.append(ent)
        dead_1pct += int((f < 0.01).sum().item())
        dead_2p5pct += int((f < 0.025).sum().item())
        min_loads.append(float(f.min().item()))
        max_loads.append(float(f.max().item()))

    total_experts = n_layers * n_experts
    val_loss = total_loss / total_tokens
    return {
        "val_loss": float(val_loss),
        "val_bpc": float(val_loss / math.log(2.0)),
        "val_acc": float(total_correct / total_tokens),
        "routing_entropy": float(np.mean(entropies)),
        "routing_entropy_norm": float(np.mean(entropies) / math.log(n_experts)),
        "dead_expert_rate_1pct": float(dead_1pct / total_experts),
        "dead_expert_rate_2p5pct": float(dead_2p5pct / total_experts),
        "min_expert_load": float(np.min(min_loads)),
        "max_expert_load": float(np.max(max_loads)),
        "expert_erank": float(np.mean(exp_eranks)),
        "expert_offdiag_cos": float(np.mean(exp_cos)),
        "head_erank": float(np.mean(head_eranks)),
        "head_offdiag_cos": float(np.mean(head_cos)),
    }


ARM_CONFIGS = {
    "unreg_moe": dict(w_lb=0.0, w_fermi_exp=0.0, w_fermi_attn=0.0, w_fermi_route=0.0),
    "switch_lb": dict(w_lb=0.02, w_fermi_exp=0.0, w_fermi_attn=0.0, w_fermi_route=0.0),
    "fermi_expert": dict(w_lb=0.0, w_fermi_exp=0.01, w_fermi_attn=0.0, w_fermi_route=0.0),
    "fermi_attn": dict(w_lb=0.0, w_fermi_exp=0.0, w_fermi_attn=0.01, w_fermi_route=0.0),
    "switch_plus_fermi_exp": dict(w_lb=0.02, w_fermi_exp=0.01, w_fermi_attn=0.0, w_fermi_route=0.0),
    "fermi_dual_pure": dict(w_lb=0.0, w_fermi_exp=0.01, w_fermi_attn=0.0, w_fermi_route=0.02),
    "switch_plus_fermi_both": dict(w_lb=0.02, w_fermi_exp=0.01, w_fermi_attn=0.01, w_fermi_route=0.0),
}


def train_one_arm(
    arm: str,
    seed: int,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    vocab_size: int,
    device: torch.device,
    steps: int = 1800,
    batch_size: int = 64,
    block_size: int = 128,
) -> Dict[str, object]:
    cfg = ARM_CONFIGS[arm]
    st.set_seed(seed)
    model = st.MoETransformerLM(
        vocab_size=vocab_size,
        block_size=block_size,
        d_model=128,
        n_layers=4,
        n_heads=4,
        d_hidden=128,
        n_experts=8,
        top_k=2,
        dropout=0.0,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=2.5e-4)

    gen = torch.Generator(device=train_data.device)
    gen.manual_seed(seed * 7919 + 17)
    offsets = torch.arange(block_size, device=train_data.device)

    need_exp = (cfg["w_fermi_exp"] > 0.0) or (cfg["w_fermi_route"] > 0.0)
    need_attn = cfg["w_fermi_attn"] > 0.0

    t0 = time.perf_counter()
    model.train()
    last_ce = 0.0
    for step in range(steps):
        x, y = sample_batch(train_data, batch_size, block_size, device, gen, offsets)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, aux_list = model(
                x,
                compute_fermi_expert=need_exp,
                compute_fermi_attn=need_attn,
                probe_tokens=48,
                fermi_eps=1e-2,
            )
            ce_loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1))
        total_loss = ce_loss.float()
        if cfg["w_lb"] > 0.0:
            lb = sum(a["lb_loss"].float() for a in aux_list) / len(aux_list)
            total_loss = total_loss + cfg["w_lb"] * lb
        if cfg["w_fermi_exp"] > 0.0:
            fe = sum(a["fermi_expert_loss"].float() for a in aux_list) / len(aux_list)
            total_loss = total_loss + cfg["w_fermi_exp"] * fe
        if cfg["w_fermi_route"] > 0.0:
            fr = sum(a["fermi_router_loss"].float() for a in aux_list) / len(aux_list)
            total_loss = total_loss + cfg["w_fermi_route"] * fr
        if cfg["w_fermi_attn"] > 0.0:
            fa = sum(a["fermi_attn_loss"].float() for a in aux_list) / len(aux_list)
            total_loss = total_loss + cfg["w_fermi_attn"] * fa

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        last_ce = float(ce_loss.item())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_time = time.perf_counter() - t0

    metrics = evaluate_moe_lm(model, val_data, block_size, batch_size, device, n_batches=40)
    metrics.update({
        "arm": arm,
        "seed": seed,
        "final_train_ce": last_ce,
        "wall_time_sec": float(wall_time),
        **cfg,
    })
    return metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Suite 2 (Fermionic MoE & Attention) on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    train_data, val_data, vocab_size, _ = st.load_tinyshakespeare()
    train_data = train_data.to(device)
    val_data = val_data.to(device)
    seeds = [42, 43, 44, 45]

    raw_runs = []
    for arm in ARM_CONFIGS:
        arm_runs = []
        for seed in seeds:
            res = train_one_arm(arm, seed, train_data, val_data, vocab_size, device, steps=450)
            raw_runs.append(res)
            arm_runs.append(res)
        vl = [r["val_loss"] for r in arm_runs]
        va = [r["val_acc"] for r in arm_runs]
        ent = [r["routing_entropy_norm"] for r in arm_runs]
        dead = [r["dead_expert_rate_2p5pct"] for r in arm_runs]
        er = [r["expert_erank"] for r in arm_runs]
        ec = [r["expert_offdiag_cos"] for r in arm_runs]
        hc = [r["head_offdiag_cos"] for r in arm_runs]
        wt = [r["wall_time_sec"] for r in arm_runs]
        print(
            f"  {arm:24s} | val_loss={np.mean(vl):.4f}±{np.std(vl, ddof=1):.4f} | "
            f"acc={np.mean(va)*100:.2f}% | H_route={np.mean(ent):.3f} | "
            f"dead={np.mean(dead)*100:.1f}% | eRank={np.mean(er):.2f} | "
            f"expCos={np.mean(ec):.3f} | headCos={np.mean(hc):.3f} | t={np.mean(wt):.1f}s",
            flush=True,
        )

    metric_keys = [
        "val_loss", "val_bpc", "val_acc", "final_train_ce",
        "routing_entropy", "routing_entropy_norm",
        "dead_expert_rate_1pct", "dead_expert_rate_2p5pct",
        "min_expert_load", "max_expert_load",
        "expert_erank", "expert_offdiag_cos",
        "head_erank", "head_offdiag_cos",
        "wall_time_sec",
    ]
    summary = []
    for arm in ARM_CONFIGS:
        items = [r for r in raw_runs if r["arm"] == arm]
        entry = {"arm": arm, "n_seeds": len(items), **ARM_CONFIGS[arm]}
        for mk in metric_keys:
            entry[mk] = agg_stats([float(it[mk]) for it in items])
        summary.append(entry)

    payload = {
        "suite": "fermionic_moe_attention",
        "dataset": "TinyShakespeare (char-level, 90/10 split)",
        "model": "MoETransformerLM(d_model=128, n_layers=4, n_heads=4, n_experts=8, top_k=2, block_size=128)",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seeds": seeds,
        "summary": summary,
        "raw": raw_runs,
    }
    json_path = RESULTS_DIR / "suite2_fermionic_moe.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    csv_path = RESULTS_DIR / "suite2_fermionic_moe.csv"
    keys = list(raw_runs[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(raw_runs)
    print(f"\nSaved Suite 2 results to {json_path}", flush=True)


if __name__ == "__main__":
    main()
