"""Experiment 1: Magnetic Optimizers (Skew-Symmetric Drift & Velocity-Lorentz Momentum).

Suites:
  1A. Non-Reversible Langevin Sampling on 20D anisotropic Gaussian (kappa=100, 5 seeds):
      Measures integrated autocorrelation time (IACT), ergodic mean variance, and Gibbs bias.
  1B. Escaping Narrow Ravines & Saddle-Rich Potentials (5 seeds each, fp64):
      - 2D Rosenbrock
      - 10D Coupled Rosenbrock
      - 10D Saddle-Ravine (double-well saddle coupled to curved ravine)
      Compares SGD, Magnetic-GD (unnorm & norm), SGD+Momentum, Velocity-Lorentz (Explicit vs Cayley
      at moderate & high alpha, plus Gradient-Aligned Cayley), AdamW, Magnetic-AdamW (const & annealed).
  1C. Real Neural Network Training on CUDA (CIFAR-10 ResNet-9, 3 seeds, 25 epochs):
      Compares all baseline + Magnetic + Velocity-Lorentz + improved annealed/grad-aligned arms,
      plus explicit-vs-Cayley high-alpha neural stability check and Hessian sharpness at convergence.

Saves raw metrics and summaries to results/exp1_magnetic.json and results/exp1_magnetic_summary.csv.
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
    MagneticAdamW,
    MagneticSGD,
    VelocityLorentzSGD,
    apply_skew_J,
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


# ---------------------------------------------------------------------------
# Suite 1A: Non-Reversible Langevin Sampling (Anisotropic Gaussian, kappa=100)
# ---------------------------------------------------------------------------

def integrated_autocorr_time(series: np.ndarray, max_lag: int = 800) -> float:
    x = series - np.mean(series)
    var = np.var(x)
    if var < 1e-15:
        return float("inf")
    n = len(x)
    # FFT autocorrelation
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conjugate(f))[:n] / (var * n)
    # Initial positive sequence truncation (Geyer)
    tau = 1.0
    limit = min(max_lag, n // 2)
    for k in range(1, limit):
        if acf[k] <= 0.0:
            break
        tau += 2.0 * float(acf[k])
    return tau


def run_suite_1a_langevin(seeds: list[int] = [0, 1, 2, 3, 4]) -> dict:
    print("\n=== Suite 1A: Non-Reversible Langevin Sampling (20D Gaussian, kappa=100) ===")
    d = 20
    # Alternating slow (eig=1) and fast (eig=100) modes so block-2x2 J couples slow <-> fast!
    eigs = torch.tensor([1.0 if i % 2 == 0 else 100.0 for i in range(d)], dtype=torch.float64)
    eta = 0.0025  # small step so even gamma=2-3 stays accurate
    n_steps = 12000
    burn_in = 2000
    gammas = [0.0, 0.5, 1.0, 2.0, 3.0]

    results = {}
    for gamma in gammas:
        per_seed = []
        for seed in seeds:
            set_seed(100 + seed)
            # Start far out along slow modes to measure both mixing time & steady-state IACT
            x = torch.zeros(d, dtype=torch.float64)
            x[0::2] = 5.0
            noise_scale = math.sqrt(2.0 * eta)

            slow_trace = np.empty(n_steps, dtype=np.float64)
            energy_trace = np.empty(n_steps, dtype=np.float64)
            steps_to_eq = n_steps

            t0 = time.perf_counter()
            for step in range(n_steps):
                g = eigs * x
                drift = g + gamma * apply_skew_J(g, pairing="adjacent") if gamma != 0.0 else g
                x = x - eta * drift + noise_scale * torch.randn(d, dtype=torch.float64)
                slow_mean = float(x[0::2].mean().item())
                u_val = float((0.5 * torch.sum(eigs * x * x)).item())
                slow_trace[step] = slow_mean
                energy_trace[step] = u_val
                # Equilibrium expected energy = d/2 = 10; slow_mean starts at 5.0 -> eq near 0
                if steps_to_eq == n_steps and abs(slow_mean) < 0.5:
                    steps_to_eq = step + 1
            elapsed = time.perf_counter() - t0

            post_slow = slow_trace[burn_in:]
            post_energy = energy_trace[burn_in:]
            iact_slow = integrated_autocorr_time(post_slow)
            iact_energy = integrated_autocorr_time(post_energy)
            # Slow-mode marginal variance should be 1/1.0 = 1.0 for exact Gibbs
            emp_mean_err = abs(float(np.mean(post_slow)))
            # Measure Gibbs variance bias on x_0 (should be 1.0; for mean of 10 slow modes var=0.1)
            emp_var_slow_mean = float(np.var(post_slow))
            gibbs_var_bias = abs(emp_var_slow_mean - 0.1) / 0.1
            per_seed.append({
                "seed": seed,
                "steps_to_eq": steps_to_eq,
                "iact_slow": iact_slow,
                "iact_energy": iact_energy,
                "emp_mean_abs_err": emp_mean_err,
                "gibbs_rel_var_bias": gibbs_var_bias,
                "wall_sec": elapsed,
            })

        agg = {
            "gamma": gamma,
            "steps_to_eq": stats_summary([r["steps_to_eq"] for r in per_seed]),
            "iact_slow": stats_summary([r["iact_slow"] for r in per_seed]),
            "iact_energy": stats_summary([r["iact_energy"] for r in per_seed]),
            "emp_mean_abs_err": stats_summary([r["emp_mean_abs_err"] for r in per_seed]),
            "gibbs_rel_var_bias": stats_summary([r["gibbs_rel_var_bias"] for r in per_seed]),
            "wall_sec": stats_summary([r["wall_sec"] for r in per_seed]),
            "per_seed": per_seed,
        }
        results[f"gamma_{gamma}"] = agg
        print(
            f"  gamma={gamma:<3.1f} | steps_to_eq={agg['steps_to_eq']['mean']:6.1f}+/-{agg['steps_to_eq']['std']:5.1f} "
            f"| IACT_slow={agg['iact_slow']['mean']:6.1f}+/-{agg['iact_slow']['std']:4.1f} "
            f"| mean_err={agg['emp_mean_abs_err']['mean']:.4f} "
            f"| Gibbs_bias={agg['gibbs_rel_var_bias']['mean']:.3f}"
        )
    return results


# ---------------------------------------------------------------------------
# Suite 1B: Narrow Ravines & Saddle-Rich Potentials (5 seeds, fp64)
# ---------------------------------------------------------------------------

def rosenbrock_loss(x: torch.Tensor) -> torch.Tensor:
    return torch.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


def saddle_ravine_loss(x: torch.Tensor) -> torch.Tensor:
    # 5 coupled 2D blocks: each has a degenerate saddle at (0, 0) (energy 0.5)
    # and curved narrow ravines leading to global minima at (+-1, 0.5) (energy 0).
    u = x[0::2]
    v = x[1::2]
    return torch.sum(0.5 * (u**2 - 1.0) ** 2 + 25.0 * (v - 0.5 * u**2) ** 2)


def make_synthetic_optimizer(name: str, param: torch.nn.Parameter, task: str, total_steps: int):
    # Fair, well-tuned base learning rates per task & optimizer family
    if task == "rosenbrock_2d":
        lr_gd = 1.5e-3
        lr_mom = 1.0e-3
        lr_adam = 5.0e-2
    elif task == "rosenbrock_10d":
        lr_gd = 1.0e-3
        lr_mom = 8.0e-4
        lr_adam = 5.0e-2
    else:  # saddle_ravine_10d
        lr_gd = 5.0e-3
        lr_mom = 3.0e-3
        lr_adam = 5.0e-2

    if name == "SGD":
        return torch.optim.SGD([param], lr=lr_gd, momentum=0.0)
    if name == "Magnetic-GD":
        return MagneticSGD([param], lr=lr_gd, gamma=0.5, momentum=0.0, normalize_skew=False)
    if name == "Magnetic-GD-Norm":
        return MagneticSGD([param], lr=lr_gd, gamma=0.5, momentum=0.0, normalize_skew=True)
    if name == "SGD+Momentum":
        return torch.optim.SGD([param], lr=lr_mom, momentum=0.9)
    if name == "VelLorentz-Explicit(0.25)":
        return VelocityLorentzSGD([param], lr=lr_mom, momentum=0.9, alpha=0.25, rotation="explicit")
    if name == "VelLorentz-Explicit(0.60)":
        return VelocityLorentzSGD([param], lr=lr_mom, momentum=0.9, alpha=0.60, rotation="explicit")
    if name == "VelLorentz-Cayley(0.25)":
        return VelocityLorentzSGD([param], lr=lr_mom, momentum=0.9, alpha=0.25, rotation="cayley")
    if name == "VelLorentz-Cayley(0.60)":
        return VelocityLorentzSGD([param], lr=lr_mom, momentum=0.9, alpha=0.60, rotation="cayley")
    if name == "VelLorentz-Cayley-GradAligned(0.20)":
        return VelocityLorentzSGD(
            [param],
            lr=lr_mom,
            momentum=0.9,
            alpha=0.20,
            rotation="cayley",
            pairing="gradient_aligned",
            alpha_decay_steps=total_steps,
        )
    if name == "VelLorentz-Cayley-GradAligned(0.05)":
        return VelocityLorentzSGD(
            [param],
            lr=lr_mom,
            momentum=0.9,
            alpha=0.05,
            rotation="cayley",
            pairing="gradient_aligned",
            alpha_decay_steps=total_steps,
        )
    if name == "AdamW":
        return torch.optim.AdamW([param], lr=lr_adam, weight_decay=0.0)
    if name == "Magnetic-AdamW":
        return MagneticAdamW([param], lr=lr_adam, weight_decay=0.0, gamma=0.30, normalize_skew=False)
    if name == "Magnetic-AdamW-Annealed":
        return MagneticAdamW(
            [param],
            lr=lr_adam,
            weight_decay=0.0,
            gamma=0.30,
            gamma_decay_steps=total_steps,
            normalize_skew=True,
        )
    raise ValueError(name)


def run_suite_1b_potentials(seeds: list[int] = [0, 1, 2, 3, 4]) -> dict:
    print("\n=== Suite 1B: Narrow Ravines & Saddle-Rich Potentials (5 seeds, fp64) ===")
    tasks = {
        "rosenbrock_2d": {"dim": 2, "steps": 3000, "target": 1e-4, "fn": rosenbrock_loss},
        "rosenbrock_10d": {"dim": 10, "steps": 3500, "target": 1e-3, "fn": rosenbrock_loss},
        "saddle_ravine_10d": {"dim": 10, "steps": 2000, "target": 1e-4, "fn": saddle_ravine_loss},
    }
    arms = [
        "SGD",
        "Magnetic-GD",
        "Magnetic-GD-Norm",
        "SGD+Momentum",
        "VelLorentz-Explicit(0.25)",
        "VelLorentz-Explicit(0.60)",
        "VelLorentz-Cayley(0.25)",
        "VelLorentz-Cayley(0.60)",
        "VelLorentz-Cayley-GradAligned(0.20)",
        "VelLorentz-Cayley-GradAligned(0.05)",
        "AdamW",
        "Magnetic-AdamW",
        "Magnetic-AdamW-Annealed",
    ]
    all_res = {}
    for task_name, cfg in tasks.items():
        print(f"\n  --- Task: {task_name} (d={cfg['dim']}, steps={cfg['steps']}, target={cfg['target']}) ---")
        task_res = {}
        for arm in arms:
            per_seed = []
            for seed in seeds:
                set_seed(200 + seed)
                if "rosenbrock" in task_name:
                    base = torch.tensor(
                        [-1.2 if i % 2 == 0 else 1.0 for i in range(cfg["dim"])], dtype=torch.float64
                    )
                    init = base + 0.15 * torch.randn(cfg["dim"], dtype=torch.float64)
                else:
                    # Near the unstable saddle at 0 (initial energy ~ 2.5)
                    init = 1e-3 * torch.randn(cfg["dim"], dtype=torch.float64)

                p = torch.nn.Parameter(init.clone())
                opt = make_synthetic_optimizer(arm, p, task_name, cfg["steps"])

                steps_to_target = cfg["steps"]
                saddle_escape_step = cfg["steps"]
                diverged = False
                final_loss = float("nan")
                t0 = time.perf_counter()
                for step in range(1, cfg["steps"] + 1):
                    opt.zero_grad()
                    loss = cfg["fn"](p)
                    lv = float(loss.item())
                    if not math.isfinite(lv) or lv > 1e12:
                        diverged = True
                        final_loss = float("inf")
                        break
                    if task_name == "saddle_ravine_10d" and saddle_escape_step == cfg["steps"] and lv < 2.0:
                        saddle_escape_step = step
                    if steps_to_target == cfg["steps"] and lv <= cfg["target"]:
                        steps_to_target = step
                    loss.backward()
                    opt.step()
                    final_loss = lv
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if not diverged:
                    with torch.no_grad():
                        final_loss = float(cfg["fn"](p).item())
                        if not math.isfinite(final_loss) or final_loss > 1e12:
                            diverged = True
                            final_loss = float("inf")
                per_seed.append({
                    "seed": seed,
                    "diverged": diverged,
                    "final_loss": final_loss,
                    "steps_to_target": steps_to_target,
                    "reached_target": (not diverged) and (steps_to_target < cfg["steps"] or final_loss <= cfg["target"]),
                    "saddle_escape_step": saddle_escape_step,
                    "wall_ms": elapsed_ms,
                })

            div_rate = sum(1 for r in per_seed if r["diverged"]) / len(per_seed)
            reach_rate = sum(1 for r in per_seed if r["reached_target"]) / len(per_seed)
            agg = {
                "div_rate": div_rate,
                "reach_rate": reach_rate,
                "final_loss": stats_summary([r["final_loss"] for r in per_seed]),
                "steps_to_target": stats_summary([r["steps_to_target"] for r in per_seed]),
                "saddle_escape_step": stats_summary([r["saddle_escape_step"] for r in per_seed]),
                "wall_ms": stats_summary([r["wall_ms"] for r in per_seed]),
                "per_seed": per_seed,
            }
            task_res[arm] = agg
            extra = (
                f" | esc={agg['saddle_escape_step']['mean']:5.1f}"
                if task_name == "saddle_ravine_10d"
                else ""
            )
            print(
                f"    {arm:<30s} | div={div_rate:.0%} | reach={reach_rate:.0%} "
                f"| steps={agg['steps_to_target']['mean']:6.1f}+/-{agg['steps_to_target']['std']:5.1f} "
                f"| loss={agg['final_loss']['mean']:.3e}{extra}"
            )
        all_res[task_name] = task_res
    return all_res


# ---------------------------------------------------------------------------
# Suite 1C: Real Neural Training on CUDA (CIFAR-10 ResNet-9, 3 seeds)
# ---------------------------------------------------------------------------

class ConvBNAct(nn.Module):
    def __init__(self, in_c: int, out_c: int, pool: bool = False) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResNet9(nn.Module):
    """Fast, high-accuracy ResNet-Mini for CIFAR-10 (~170k params, channels 24-48-96)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(3, 24)
        self.conv2 = ConvBNAct(24, 48, pool=True)
        self.res1 = nn.Sequential(ConvBNAct(48, 48), ConvBNAct(48, 48))
        self.conv3 = ConvBNAct(48, 96, pool=True)
        self.res2 = nn.Sequential(ConvBNAct(96, 96), ConvBNAct(96, 96))
        self.pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Linear(96, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = x + self.res1(x)
        x = self.conv3(x)
        x = x + self.res2(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def load_cifar10_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load CIFAR-10 once into normalized float32 CPU tensors (zero PIL bottleneck, zero extra VRAM)."""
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
    """Fast vectorized per-image RandomCrop(32, padding=4) + RandomHorizontalFlip on GPU."""
    B, C, H, W = x.shape
    # Random horizontal flip per image
    flip = torch.rand(B, device=x.device, generator=gen) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(-1), x)
    # Vectorized RandomCrop(32, padding=4)
    padded = F.pad(x, (4, 4, 4, 4), mode="constant", value=0.0)
    oy = torch.randint(0, 9, (B,), device=x.device, generator=gen)
    ox = torch.randint(0, 9, (B,), device=x.device, generator=gen)
    rows = oy.view(B, 1, 1) + torch.arange(H, device=x.device).view(1, H, 1)
    cols = ox.view(B, 1, 1) + torch.arange(W, device=x.device).view(1, 1, W)
    b_idx = torch.arange(B, device=x.device).view(B, 1, 1)
    # Gather over spatial dims: padded[b, :, rows, cols] -> (B, H, W, C) -> (B, C, H, W)
    cropped = padded.permute(0, 2, 3, 1)[b_idx, rows, cols].permute(0, 3, 1, 2).contiguous()
    return cropped


class TensorBatchLoader:
    """Fast deterministic batch iterator keeping tensors directly on target device (zero CPU slicing bottleneck)."""

    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        batch_size: int,
        shuffle: bool,
        seed: int = 0,
        device: torch.device | None = None,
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


@torch.no_grad()
def eval_classifier(model: nn.Module, loader: TensorBatchLoader, device: torch.device) -> tuple[float, float]:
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


def make_cifar_optimizer(arm: str, model: nn.Module, total_steps: int):
    params = model.parameters()
    if arm == "SGD":
        return torch.optim.SGD(params, lr=0.1, momentum=0.0, weight_decay=5e-4)
    if arm == "Magnetic-SGD":
        return MagneticSGD(
            params, lr=0.1, gamma=0.15, momentum=0.0, weight_decay=5e-4,
            pairing="halves", gamma_decay_steps=total_steps, normalize_skew=True,
        )
    if arm == "SGD+Momentum":
        return torch.optim.SGD(params, lr=0.03, momentum=0.9, weight_decay=5e-4)
    if arm == "VelLorentz-Explicit(0.15)":
        return VelocityLorentzSGD(
            params, lr=0.03, momentum=0.9, alpha=0.15, weight_decay=5e-4,
            rotation="explicit", pairing="halves",
        )
    if arm == "VelLorentz-Cayley(0.15)":
        return VelocityLorentzSGD(
            params, lr=0.03, momentum=0.9, alpha=0.15, weight_decay=5e-4,
            rotation="cayley", pairing="halves",
        )
    if arm == "VelLorentz-Cayley-GradAligned":
        return VelocityLorentzSGD(
            params, lr=0.03, momentum=0.9, alpha=0.05, weight_decay=5e-4,
            rotation="cayley", pairing="gradient_aligned", alpha_decay_steps=total_steps,
        )
    if arm == "AdamW":
        return torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-2)
    if arm == "Magnetic-AdamW":
        return MagneticAdamW(
            params, lr=2e-3, weight_decay=1e-2, gamma=0.15, pairing="halves", normalize_skew=False,
        )
    if arm == "Magnetic-AdamW-Annealed":
        return MagneticAdamW(
            params, lr=2e-3, weight_decay=1e-2, gamma=0.15, pairing="halves",
            gamma_decay_steps=total_steps, normalize_skew=True,
        )
    if arm == "VelLorentz-Explicit(0.55)":
        return VelocityLorentzSGD(
            params, lr=0.03, momentum=0.9, alpha=0.55, weight_decay=5e-4,
            rotation="explicit", pairing="halves",
        )
    if arm == "VelLorentz-Cayley(0.55)":
        return VelocityLorentzSGD(
            params, lr=0.03, momentum=0.9, alpha=0.55, weight_decay=5e-4,
            rotation="cayley", pairing="halves",
        )
    raise ValueError(arm)


def run_suite_1c_cifar10(seeds: list[int] = [0, 1, 2], epochs: int = 15) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"\n=== Suite 1C: CIFAR-10 ResNet-Mini on {device} ({len(seeds)} seeds, {epochs} epochs) ===")
    x_tr, y_tr, x_val, y_val = load_cifar10_tensors()
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)
    val_loader = TensorBatchLoader(x_val, y_val, batch_size=512, shuffle=False, device=device)
    hess_loader = TensorBatchLoader(x_val[:256], y_val[:256], batch_size=256, shuffle=False, device=device)
    arms = [
        "SGD",
        "Magnetic-SGD",
        "SGD+Momentum",
        "VelLorentz-Explicit(0.15)",
        "VelLorentz-Cayley(0.15)",
        "VelLorentz-Cayley-GradAligned",
        "AdamW",
        "Magnetic-AdamW",
        "Magnetic-AdamW-Annealed",
        "VelLorentz-Explicit(0.55)",
        "VelLorentz-Cayley(0.55)",
    ]
    results = {}
    for arm in arms:
        per_seed = []
        for seed in seeds:
            set_seed(300 + seed)
            train_loader = TensorBatchLoader(x_tr, y_tr, batch_size=512, shuffle=True, seed=300 + seed, device=device)
            aug_gen = torch.Generator(device=device)
            aug_gen.manual_seed(1300 + seed)
            total_steps = epochs * len(train_loader)
            model = ResNet9().to(device)
            opt = make_cifar_optimizer(arm, model, total_steps)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_acc = 0.0
            diverged = False
            final_train_loss = float("nan")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            epochs_done = 0

            for ep in range(epochs):
                model.train()
                ep_loss = 0.0
                n_seen = 0
                for x, y in train_loader:
                    x = gpu_cifar_augment(x.to(device, non_blocking=True), aug_gen)
                    y = y.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                        logits = model(x)
                        loss = F.cross_entropy(logits, y)
                    lv = float(loss.item())
                    if not math.isfinite(lv) or lv > 1e4:
                        diverged = True
                        break
                    loss.backward()
                    opt.step()
                    ep_loss += lv * y.size(0)
                    n_seen += y.size(0)
                if diverged:
                    break
                sched.step()
                epochs_done = ep + 1
                final_train_loss = ep_loss / max(n_seen, 1)
                if ep in (epochs - 1, epochs - 3, epochs // 2):
                    _, val_acc = eval_classifier(model, val_loader, device)
                    best_acc = max(best_acc, val_acc)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_sec = time.perf_counter() - t0
            sec_per_ep = total_sec / max(epochs_done, 1)

            if not diverged:
                val_loss, val_acc = eval_classifier(model, val_loader, device)
                best_acc = max(best_acc, val_acc)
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
                "best_acc": best_acc,
                "val_loss": val_loss,
                "train_loss": final_train_loss,
                "lambda_max": sharp["lambda_max"],
                "hessian_trace": sharp["hessian_trace"],
                "sec_per_epoch": sec_per_ep,
                "total_sec": total_sec,
            })

        div_rate = sum(1 for r in per_seed if r["diverged"]) / len(per_seed)
        agg = {
            "div_rate": div_rate,
            "val_acc": stats_summary([r["val_acc"] for r in per_seed if not r["diverged"]]),
            "best_acc": stats_summary([r["best_acc"] for r in per_seed if not r["diverged"]]),
            "val_loss": stats_summary([r["val_loss"] for r in per_seed if not r["diverged"]]),
            "lambda_max": stats_summary([r["lambda_max"] for r in per_seed]),
            "hessian_trace": stats_summary([r["hessian_trace"] for r in per_seed]),
            "sec_per_epoch": stats_summary([r["sec_per_epoch"] for r in per_seed]),
            "per_seed": per_seed,
        }
        results[arm] = agg
        print(
            f"  {arm:<30s} | div={div_rate:.0%} "
            f"| acc={agg['val_acc']['mean']*100:5.2f}+/-{agg['val_acc']['std']*100:4.2f}% "
            f"| loss={agg['val_loss']['mean']:.4f} "
            f"| lmax={agg['lambda_max']['mean']:6.1f} "
            f"| {agg['sec_per_epoch']['mean']:.2f}s/ep"
        )
    del x_tr, y_tr, x_val, y_val
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def save_csv_summary(data: dict) -> None:
    csv_path = RESULTS_DIR / "exp1_magnetic_summary.csv"
    rows = []
    # 1A
    for k, v in data["suite_1a_langevin"].items():
        rows.append({
            "suite": "1A_langevin",
            "task": "gaussian_20d_k100",
            "arm": k,
            "div_rate": 0.0,
            "primary_metric_name": "iact_slow",
            "primary_mean": v["iact_slow"]["mean"],
            "primary_std": v["iact_slow"]["std"],
            "secondary_metric_name": "steps_to_eq",
            "secondary_mean": v["steps_to_eq"]["mean"],
            "secondary_std": v["steps_to_eq"]["std"],
            "wall_time_mean": v["wall_sec"]["mean"],
        })
    # 1B
    for task_name, arms in data["suite_1b_potentials"].items():
        for arm, v in arms.items():
            rows.append({
                "suite": "1B_potentials",
                "task": task_name,
                "arm": arm,
                "div_rate": v["div_rate"],
                "primary_metric_name": "steps_to_target",
                "primary_mean": v["steps_to_target"]["mean"],
                "primary_std": v["steps_to_target"]["std"],
                "secondary_metric_name": "final_loss",
                "secondary_mean": v["final_loss"]["mean"],
                "secondary_std": v["final_loss"]["std"],
                "wall_time_mean": v["wall_ms"]["mean"],
            })
    # 1C
    for arm, v in data["suite_1c_cifar10"].items():
        rows.append({
            "suite": "1C_cifar10_resnet9",
            "task": "cifar10",
            "arm": arm,
            "div_rate": v["div_rate"],
            "primary_metric_name": "val_acc",
            "primary_mean": v["val_acc"]["mean"],
            "primary_std": v["val_acc"]["std"],
            "secondary_metric_name": "lambda_max",
            "secondary_mean": v["lambda_max"]["mean"],
            "secondary_std": v["lambda_max"]["std"],
            "wall_time_mean": v["sec_per_epoch"]["mean"],
        })
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved CSV summary to {csv_path}")


def main() -> None:
    torch.set_num_threads(1)  # avoids OpenMP spin-wait overhead on small 2D/10D/20D synthetic loops
    t_start = time.perf_counter()
    data = {
        "suite_1a_langevin": run_suite_1a_langevin(),
        "suite_1b_potentials": run_suite_1b_potentials(),
        "suite_1c_cifar10": run_suite_1c_cifar10(seeds=[0, 1, 2], epochs=15),
        "total_wall_sec": 0.0,
    }
    data["total_wall_sec"] = time.perf_counter() - t_start
    json_path = RESULTS_DIR / "exp1_magnetic.json"
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    save_csv_summary(data)
    print(f"\nExperiment 1 complete in {data['total_wall_sec']:.1f}s -> {json_path}")


if __name__ == "__main__":
    main()
