"""Experiment 2: Conformal Symplectic Leapfrog (CSL) & Foliation-Lapse Adaptive Symplectic (FLASO).

Includes full factorial ablations separating symplectic dynamics, hard gradient clipping,
smooth foliation lapse N(g), and relativistic velocity lapse N_v(v):
  Arms: Heavy-Ball, Nesterov, AdamW, HB+GradClip (cap-matched), HB+Lapse, CSL, FLASO, FLASO-Relativistic.

Suites:
  2A. Ill-Conditioned Rotated Quadratic (d=100, kappa=1000, L_max=100, 5 seeds) across 1x, 2x, 3x, 5x, 8x LR.
  2B. Fashion-MNIST Modern ConvNet (no-BN, 3 seeds, 10 epochs) across 1x, 2x, 3x, 5x, 8x LR:
      Measures divergence rate, final val acc/loss, AND Higgs Curvature / Hessian Sharpness (lambda_max, Tr(H)).
  2C. CIFAR-10 ResNet-9 (3 seeds, 15 epochs) across 1x, 2x, 3x, 5x, 8x LR (core 6 arms):
      Measures divergence rate, final val acc/loss, Hessian sharpness (lambda_max, Tr(H)), wall-clock overhead.

Saves raw metrics and summaries to results/exp2_symplectic_flaso.json and results/exp2_symplectic_flaso_summary.csv.
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data"

from optimizers import (
    ConformalSymplecticLeapfrog,
    FLASO,
    compute_hessian_sharpness,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stats_summary(vals: list[float]) -> dict[str, float]:
    arr = np.array([v for v in vals if math.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan"), "median": float("nan"), "n_finite": 0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0),
        "median": float(np.median(arr)),
        "n_finite": int(len(arr)),
    }


class HeavyBallLapse(torch.optim.Optimizer):
    """Ablation arm: standard Heavy-Ball with smooth foliation lapse N(g) = (1 + c ||g||^2)^{-1/2}.
    Isolates the effect of smooth lapse throttling on non-symplectic momentum vs CSL+Lapse (FLASO).
    """

    def __init__(self, params, lr: float, beta: float = 0.9, lapse_c: float = 1.0, weight_decay: float = 0.0):
        defaults = dict(lr=lr, beta=beta, lapse_c=lapse_c, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["beta"]
            c = group["lapse_c"]
            wd = group["weight_decay"]
            active = [p for p in group["params"] if p.grad is not None]
            if not active:
                continue
            g_sq_t = sum(torch.sum(p.grad * p.grad) for p in active)
            n_g_t = torch.rsqrt(1.0 + c * g_sq_t)
            for p in active:
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                state = self.state[p]
                if "v" not in state:
                    v = state["v"] = torch.zeros_like(p)
                else:
                    v = state["v"]
                v.mul_(beta).add_(p.grad * (-lr * n_g_t))
                p.add_(v)


# ---------------------------------------------------------------------------
# Suite 2A: Ill-Conditioned Rotated Quadratic (d=100, kappa=1000, L_max=100)
# ---------------------------------------------------------------------------

def run_suite_2a_quadratic(seeds: list[int] = [0, 1, 2, 3, 4]) -> dict:
    print("\n=== Suite 2A: Ill-Conditioned Rotated Quadratic (d=100, kappa=1000, 5 seeds) ===")
    d = 100
    L_max = 100.0
    kappa = 1000.0
    n_steps = 1000
    lr_mults = [1.0, 2.0, 3.0, 5.0, 8.0]
    # Base 1x LR = 1.0 / L_max = 0.01 -> lr*L = {1, 2, 3, 5, 8}
    # Theoretical stability thresholds: Nesterov ~1.36, GD 2.0, HB 3.8, CSL 4.0!
    base_lr = 1.0 / L_max
    adam_base_lr = 0.05
    lapse_c = 0.1  # speed cap 1/sqrt(0.1) = 3.1623
    clip_cap = 1.0 / math.sqrt(lapse_c)

    arms = [
        "Heavy-Ball",
        "Nesterov",
        "AdamW",
        "HB+GradClip",
        "HB+Lapse",
        "CSL",
        "FLASO",
        "FLASO-Relativistic",
    ]

    results = {}
    for arm in arms:
        results[arm] = {}
        for mult in lr_mults:
            per_seed = []
            for seed in seeds:
                set_seed(400 + seed)
                # Random orthogonal rotation Q so curvature is densely coupled
                M = torch.randn(d, d, dtype=torch.float64)
                Q, _ = torch.linalg.qr(M)
                eigs = torch.logspace(math.log10(L_max / kappa), math.log10(L_max), d, dtype=torch.float64)
                H = (Q * eigs.unsqueeze(0)) @ Q.T
                x0 = torch.randn(d, dtype=torch.float64) * 2.0
                p = torch.nn.Parameter(x0.clone())

                lr = (adam_base_lr if arm == "AdamW" else base_lr) * mult
                if arm == "Heavy-Ball":
                    opt = torch.optim.SGD([p], lr=lr, momentum=0.9, nesterov=False)
                elif arm == "Nesterov":
                    opt = torch.optim.SGD([p], lr=lr, momentum=0.9, nesterov=True)
                elif arm == "AdamW":
                    opt = torch.optim.AdamW([p], lr=lr, weight_decay=0.0)
                elif arm == "HB+GradClip":
                    opt = torch.optim.SGD([p], lr=lr, momentum=0.9, nesterov=False)
                elif arm == "HB+Lapse":
                    opt = HeavyBallLapse([p], lr=lr, beta=0.9, lapse_c=lapse_c)
                elif arm == "CSL":
                    opt = ConformalSymplecticLeapfrog([p], lr=lr, beta=0.9)
                elif arm == "FLASO":
                    opt = FLASO([p], lr=lr, beta=0.9, lapse_c=lapse_c, lapse_mode="global")
                elif arm == "FLASO-Relativistic":
                    opt = FLASO([p], lr=lr, beta=0.9, lapse_c=lapse_c, c_v=0.1, lapse_mode="global")
                else:
                    raise ValueError(arm)

                diverged = False
                init_loss = float((0.5 * (p @ H @ p)).item())
                t0 = time.perf_counter()
                for _ in range(n_steps):
                    opt.zero_grad()
                    loss = 0.5 * (p @ H @ p)
                    lv = float(loss.item())
                    if not math.isfinite(lv) or lv > 1e8:
                        diverged = True
                        break
                    loss.backward()
                    if arm == "HB+GradClip":
                        torch.nn.utils.clip_grad_norm_([p], max_norm=clip_cap)
                    opt.step()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with torch.no_grad():
                    final_loss = float((0.5 * (p @ H @ p)).item()) if not diverged else float("inf")
                    if not math.isfinite(final_loss) or final_loss > 1e8:
                        diverged = True
                        final_loss = float("inf")

                per_seed.append({
                    "seed": seed,
                    "diverged": diverged,
                    "init_loss": init_loss,
                    "final_loss": final_loss,
                    "wall_ms": elapsed_ms,
                })

            div_rate = sum(1 for r in per_seed if r["diverged"]) / len(per_seed)
            agg = {
                "lr_mult": mult,
                "div_rate": div_rate,
                "final_loss": stats_summary([r["final_loss"] for r in per_seed if not r["diverged"]]),
                "wall_ms": stats_summary([r["wall_ms"] for r in per_seed]),
                "per_seed": per_seed,
            }
            results[arm][f"{mult:g}x"] = agg
        summary_str = " | ".join(
            f"{m:g}x:{results[arm][f'{m:g}x']['div_rate']:.0%}/{results[arm][f'{m:g}x']['final_loss']['mean']:.1e}"
            for m in lr_mults
        )
        print(f"  {arm:<20s} | {summary_str}")
    return results


# ---------------------------------------------------------------------------
# Suite 2B: Fashion-MNIST No-BN Modern ConvNet (1x..8x LR Sweep + Hessian Sharpness)
# ---------------------------------------------------------------------------

class FashionConvNet(nn.Module):
    """Clean 4-layer ConvNet without BatchNorm (~68k params) so curvature walls & stability cliffs are genuine."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),  # 7x7
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class TensorBatchLoader:
    """Fast deterministic batch iterator keeping tensors directly on target device (zero CPU slicing bottleneck)."""

    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        batch_size: int,
        shuffle: bool,
        seed: int = 0,
        device=None,
    ):
        self.device = device if device is not None else x.device
        self.x = x.to(self.device) if x.device != self.device else x
        self.y = y.to(self.device) if y.device != self.device else y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)

    def __len__(self) -> int:
        return (self.x.size(0) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = self.x.size(0)
        if self.shuffle:
            idx = torch.randperm(n, generator=self.gen, device=self.device)
            for start in range(0, n, self.batch_size):
                sel = idx[start : start + self.batch_size]
                yield self.x[sel], self.y[sel]
        else:
            for start in range(0, n, self.batch_size):
                yield self.x[start : start + self.batch_size], self.y[start : start + self.batch_size]


def load_fashion_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    train_ds = torchvision.datasets.FashionMNIST(str(DATA_DIR), train=True, download=False)
    val_ds = torchvision.datasets.FashionMNIST(str(DATA_DIR), train=False, download=False)
    x_tr = train_ds.data.unsqueeze(1).float().div_(255.0).sub_(0.2860).div_(0.3530)
    y_tr = train_ds.targets.long()
    x_val = val_ds.data.unsqueeze(1).float().div_(255.0).sub_(0.2860).div_(0.3530)
    y_val = val_ds.targets.long()
    return x_tr, y_tr, x_val, y_val


def load_cifar_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    train_ds = torchvision.datasets.CIFAR10(str(DATA_DIR), train=True, download=False)
    val_ds = torchvision.datasets.CIFAR10(str(DATA_DIR), train=False, download=False)
    mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616], dtype=torch.float32).view(1, 3, 1, 1)
    x_tr = torch.from_numpy(train_ds.data).permute(0, 3, 1, 2).float().div_(255.0).sub_(mean).div_(std)
    y_tr = torch.tensor(train_ds.targets, dtype=torch.long)
    x_val = torch.from_numpy(val_ds.data).permute(0, 3, 1, 2).float().div_(255.0).sub_(mean).div_(std)
    y_val = torch.tensor(val_ds.targets, dtype=torch.long)
    return x_tr, y_tr, x_val, y_val


def gpu_cifar_augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    B = x.shape[0]
    flip = torch.rand(B, device=x.device, generator=gen) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(-1), x)
    # Fast GPU random crop via zero-padded shift (no slow 3D gather)
    padded = F.pad(x, (4, 4, 4, 4))
    oy = int(torch.randint(0, 9, (1,), device=x.device, generator=gen).item())
    ox = int(torch.randint(0, 9, (1,), device=x.device, generator=gen).item())
    return padded[:, :, oy : oy + 32, ox : ox + 32].contiguous()


@torch.no_grad()
def eval_model(model: nn.Module, loader: TensorBatchLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction="sum")
        total_loss += float(loss.item())
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += y.size(0)
    return total_loss / total, correct / total


def make_exp2_optimizer(
    arm: str, model: nn.Module, lr: float, wd: float, lapse_c: float, c_v: float
):
    params = model.parameters()
    if arm == "Heavy-Ball":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=False, weight_decay=wd)
    if arm == "Nesterov":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    if arm == "AdamW":
        return torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    if arm == "HB+GradClip":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=False, weight_decay=wd)
    if arm == "HB+Lapse":
        return HeavyBallLapse(params, lr=lr, beta=0.9, lapse_c=lapse_c, weight_decay=wd)
    if arm == "CSL":
        return ConformalSymplecticLeapfrog(params, lr=lr, beta=0.9, weight_decay=wd)
    if arm == "FLASO":
        return FLASO(params, lr=lr, beta=0.9, lapse_c=lapse_c, weight_decay=wd, lapse_mode="global")
    if arm == "FLASO-Relativistic":
        return FLASO(
            params, lr=lr, beta=0.9, lapse_c=lapse_c, c_v=c_v, weight_decay=wd, lapse_mode="global"
        )
    raise ValueError(arm)


def run_suite_2b_fashion(seeds: list[int] = [0, 1, 2], epochs: int = 8) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"\n=== Suite 2B: Fashion-MNIST ConvNet LR Sweep + Hessian Sharpness on {device} ({len(seeds)} seeds, {epochs} ep) ===")
    x_tr, y_tr, x_val, y_val = load_fashion_tensors()
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)
    val_loader = TensorBatchLoader(x_val, y_val, batch_size=512, shuffle=False, device=device)
    hess_loader = TensorBatchLoader(x_val[:256], y_val[:256], batch_size=256, shuffle=False, device=device)
    lr_mults = [1.0, 2.0, 3.0, 5.0, 8.0]
    base_lr = 0.08       # 1x=0.08 -> 8x=0.64 (pushes HB/Nesterov/CSL past stability cliff!)
    adam_base_lr = 1.5e-3  # 1x=1.5e-3 -> 8x=1.2e-2
    lapse_c = 1.0        # cap ||N(g) g|| < 1.0
    clip_cap = 1.0 / math.sqrt(lapse_c)
    c_v = 0.25

    arms = [
        "Heavy-Ball",
        "Nesterov",
        "AdamW",
        "HB+GradClip",
        "HB+Lapse",
        "CSL",
        "FLASO",
        "FLASO-Relativistic",
    ]
    results = {}
    for arm in arms:
        results[arm] = {}
        print(f"\n  --- Arm: {arm} ---")
        for mult in lr_mults:
            per_seed = []
            for seed in seeds:
                set_seed(500 + seed)
                train_loader = TensorBatchLoader(x_tr, y_tr, batch_size=512, shuffle=True, seed=500 + seed, device=device)
                model = FashionConvNet().to(device)
                lr = (adam_base_lr if arm == "AdamW" else base_lr) * mult
                opt = make_exp2_optimizer(arm, model, lr=lr, wd=1e-4, lapse_c=lapse_c, c_v=c_v)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

                diverged = False
                epochs_done = 0
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for ep in range(epochs):
                    model.train()
                    for x, y in train_loader:
                        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                            logits = model(x)
                            loss = F.cross_entropy(logits, y)
                        lv = float(loss.item())
                        if not math.isfinite(lv) or lv > 1e3:
                            diverged = True
                            break
                        loss.backward()
                        if arm == "HB+GradClip":
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_cap)
                        opt.step()
                    if diverged:
                        break
                    sched.step()
                    epochs_done = ep + 1

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                sec_per_ep = (time.perf_counter() - t0) / max(epochs_done, 1)

                if not diverged:
                    val_loss, val_acc = eval_model(model, val_loader, device)
                    if not math.isfinite(val_loss) or val_acc < 0.20:
                        diverged = True
                        sharp = {"lambda_max": float("nan"), "hessian_trace": float("nan")}
                    else:
                        sharp = compute_hessian_sharpness(
                            model, F.cross_entropy, hess_loader, device,
                            num_power_iters=12, num_hutchinson=6, max_batches=1, seed=seed,
                        )
                else:
                    val_loss, val_acc = float("inf"), 0.0
                    sharp = {"lambda_max": float("nan"), "hessian_trace": float("nan")}

                per_seed.append({
                    "seed": seed,
                    "diverged": diverged,
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "lambda_max": sharp["lambda_max"],
                    "hessian_trace": sharp["hessian_trace"],
                    "sec_per_epoch": sec_per_ep,
                })

            div_rate = sum(1 for r in per_seed if r["diverged"]) / len(per_seed)
            agg = {
                "lr_mult": mult,
                "lr": (adam_base_lr if arm == "AdamW" else base_lr) * mult,
                "div_rate": div_rate,
                "val_acc": stats_summary([r["val_acc"] for r in per_seed if not r["diverged"]]),
                "val_loss": stats_summary([r["val_loss"] for r in per_seed if not r["diverged"]]),
                "lambda_max": stats_summary([r["lambda_max"] for r in per_seed]),
                "hessian_trace": stats_summary([r["hessian_trace"] for r in per_seed]),
                "sec_per_epoch": stats_summary([r["sec_per_epoch"] for r in per_seed]),
                "per_seed": per_seed,
            }
            results[arm][f"{mult:g}x"] = agg
            acc_m = agg["val_acc"]["mean"] * 100 if math.isfinite(agg["val_acc"]["mean"]) else float("nan")
            acc_s = agg["val_acc"]["std"] * 100 if math.isfinite(agg["val_acc"]["std"]) else float("nan")
            print(
                f"    {mult:g}x | div={div_rate:4.0%} | acc={acc_m:5.2f}+/-{acc_s:4.2f}% "
                f"| loss={agg['val_loss']['mean']:.4f} "
                f"| lmax={agg['lambda_max']['mean']:6.1f}+/-{agg['lambda_max']['std']:5.1f} "
                f"| TrH={agg['hessian_trace']['mean']:7.1f} | {agg['sec_per_epoch']['mean']:.2f}s/ep"
            )
    del x_tr, y_tr, x_val, y_val
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Suite 2C: CIFAR-10 ResNet-9 (No-BN PreAct-style ConvNet OR Standard ResNet-9)
# ---------------------------------------------------------------------------

class CIFARConvNet(nn.Module):
    """6-layer residual ConvNet (no BN, ~160k params) so curvature walls & stability cliffs are genuine."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),  # 16x16
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.GELU(),
        )
        self.down = nn.Sequential(
            nn.Conv2d(48, 96, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),  # 8x8
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(96, 96, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(96, 96, 3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(96, num_classes),
        )
        self.res_scale = 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = x + self.res_scale * self.block1(x)
        x = self.down(x)
        x = x + self.res_scale * self.block2(x)
        return self.head(x)


def run_suite_2c_cifar(seeds: list[int] = [0, 1, 2], epochs: int = 8) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"\n=== Suite 2C: CIFAR-10 ResConvNet LR Sweep + Hessian Sharpness on {device} ({len(seeds)} seeds, {epochs} ep) ===")
    x_tr, y_tr, x_val, y_val = load_cifar_tensors()
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)
    val_loader = TensorBatchLoader(x_val, y_val, batch_size=512, shuffle=False, device=device)
    hess_loader = TensorBatchLoader(x_val[:256], y_val[:256], batch_size=256, shuffle=False, device=device)
    lr_mults = [1.0, 2.0, 3.0, 5.0, 8.0]
    base_lr = 0.05       # 1x=0.05 -> 8x=0.40 (no-BN ResConvNet hits real stability wall!)
    adam_base_lr = 1.5e-3  # 1x=1.5e-3 -> 8x=1.2e-2
    lapse_c = 0.5        # cap ||N(g) g|| < 1.414
    clip_cap = 1.0 / math.sqrt(lapse_c)
    c_v = 0.25

    arms = [
        "Heavy-Ball",
        "Nesterov",
        "AdamW",
        "HB+GradClip",
        "CSL",
        "FLASO",
    ]
    results = {}
    for arm in arms:
        results[arm] = {}
        print(f"\n  --- Arm: {arm} ---")
        for mult in lr_mults:
            per_seed = []
            for seed in seeds:
                set_seed(600 + seed)
                train_loader = TensorBatchLoader(x_tr, y_tr, batch_size=512, shuffle=True, seed=600 + seed, device=device)
                aug_gen = torch.Generator(device=device)
                aug_gen.manual_seed(1600 + seed)
                model = CIFARConvNet().to(device)
                lr = (adam_base_lr if arm == "AdamW" else base_lr) * mult
                opt = make_exp2_optimizer(arm, model, lr=lr, wd=5e-4, lapse_c=lapse_c, c_v=c_v)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

                diverged = False
                epochs_done = 0
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for ep in range(epochs):
                    model.train()
                    for x, y in train_loader:
                        x = gpu_cifar_augment(x.to(device, non_blocking=True), aug_gen)
                        y = y.to(device, non_blocking=True)
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                            logits = model(x)
                            loss = F.cross_entropy(logits, y)
                        lv = float(loss.item())
                        if not math.isfinite(lv) or lv > 1e3:
                            diverged = True
                            break
                        loss.backward()
                        if arm == "HB+GradClip":
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_cap)
                        opt.step()
                    if diverged:
                        break
                    sched.step()
                    epochs_done = ep + 1

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                sec_per_ep = (time.perf_counter() - t0) / max(epochs_done, 1)

                if not diverged:
                    val_loss, val_acc = eval_model(model, val_loader, device)
                    if not math.isfinite(val_loss) or val_acc < 0.15:
                        diverged = True
                        sharp = {"lambda_max": float("nan"), "hessian_trace": float("nan")}
                    else:
                        sharp = compute_hessian_sharpness(
                            model, F.cross_entropy, hess_loader, device,
                            num_power_iters=12, num_hutchinson=6, max_batches=1, seed=seed,
                        )
                else:
                    val_loss, val_acc = float("inf"), 0.0
                    sharp = {"lambda_max": float("nan"), "hessian_trace": float("nan")}

                per_seed.append({
                    "seed": seed,
                    "diverged": diverged,
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "lambda_max": sharp["lambda_max"],
                    "hessian_trace": sharp["hessian_trace"],
                    "sec_per_epoch": sec_per_ep,
                })

            div_rate = sum(1 for r in per_seed if r["diverged"]) / len(per_seed)
            agg = {
                "lr_mult": mult,
                "lr": (adam_base_lr if arm == "AdamW" else base_lr) * mult,
                "div_rate": div_rate,
                "val_acc": stats_summary([r["val_acc"] for r in per_seed if not r["diverged"]]),
                "val_loss": stats_summary([r["val_loss"] for r in per_seed if not r["diverged"]]),
                "lambda_max": stats_summary([r["lambda_max"] for r in per_seed]),
                "hessian_trace": stats_summary([r["hessian_trace"] for r in per_seed]),
                "sec_per_epoch": stats_summary([r["sec_per_epoch"] for r in per_seed]),
                "per_seed": per_seed,
            }
            results[arm][f"{mult:g}x"] = agg
            acc_m = agg["val_acc"]["mean"] * 100 if math.isfinite(agg["val_acc"]["mean"]) else float("nan")
            acc_s = agg["val_acc"]["std"] * 100 if math.isfinite(agg["val_acc"]["std"]) else float("nan")
            print(
                f"    {mult:g}x | div={div_rate:4.0%} | acc={acc_m:5.2f}+/-{acc_s:4.2f}% "
                f"| loss={agg['val_loss']['mean']:.4f} "
                f"| lmax={agg['lambda_max']['mean']:6.1f}+/-{agg['lambda_max']['std']:5.1f} "
                f"| TrH={agg['hessian_trace']['mean']:7.1f} | {agg['sec_per_epoch']['mean']:.2f}s/ep"
            )
    del x_tr, y_tr, x_val, y_val
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def save_csv_summary(data: dict) -> None:
    csv_path = RESULTS_DIR / "exp2_symplectic_flaso_summary.csv"
    rows = []
    for arm, mults in data["suite_2a_quadratic"].items():
        for m_key, v in mults.items():
            rows.append({
                "suite": "2A_quadratic_k1000",
                "arm": arm,
                "lr_mult": m_key,
                "div_rate": v["div_rate"],
                "val_acc_mean": float("nan"),
                "val_acc_std": float("nan"),
                "loss_mean": v["final_loss"]["mean"],
                "loss_std": v["final_loss"]["std"],
                "lambda_max_mean": float("nan"),
                "lambda_max_std": float("nan"),
                "hessian_trace_mean": float("nan"),
                "wall_time_mean": v["wall_ms"]["mean"],
            })
    for suite_key, suite_label in [("suite_2b_fashion", "2B_fashion_mnist"), ("suite_2c_cifar", "2C_cifar10")]:
        for arm, mults in data[suite_key].items():
            for m_key, v in mults.items():
                rows.append({
                    "suite": suite_label,
                    "arm": arm,
                    "lr_mult": m_key,
                    "div_rate": v["div_rate"],
                    "val_acc_mean": v["val_acc"]["mean"],
                    "val_acc_std": v["val_acc"]["std"],
                    "loss_mean": v["val_loss"]["mean"],
                    "loss_std": v["val_loss"]["std"],
                    "lambda_max_mean": v["lambda_max"]["mean"],
                    "lambda_max_std": v["lambda_max"]["std"],
                    "hessian_trace_mean": v["hessian_trace"]["mean"],
                    "wall_time_mean": v["sec_per_epoch"]["mean"],
                })
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved CSV summary to {csv_path}")


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    data = {
        "suite_2a_quadratic": run_suite_2a_quadratic(seeds=[0, 1, 2, 3, 4]),
        "suite_2b_fashion": run_suite_2b_fashion(seeds=[0, 1, 2], epochs=6),
        "suite_2c_cifar": run_suite_2c_cifar(seeds=[0, 1, 2], epochs=6),
        "total_wall_sec": 0.0,
    }
    data["total_wall_sec"] = time.perf_counter() - t0
    json_path = RESULTS_DIR / "exp2_symplectic_flaso.json"
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    save_csv_summary(data)
    print(f"\nExperiment 2 complete in {data['total_wall_sec']:.1f}s -> {json_path}")


if __name__ == "__main__":
    main()
