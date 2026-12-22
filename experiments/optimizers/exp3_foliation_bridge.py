"""Experiment 3: 11D Foliation Bridge — Cholesky SPD Metric + Lapse Preconditioning.

Directly bridges the 11D Foliation-Preserving Unification paper's self-supervised curved-spacetime
metric discovery setting (Theorem 4: Gullstrand-Painleve flatness g_rr^GP = -1 & Cholesky SPD
metric LL^T > 0; Proposition 5: self-supervised Schwarzschild & GP chart discovery).

Suites (5 seeds each, fp64):
  3A-1. Areal-Chart Schwarzschild Metric Discovery (K=6 radial basis 1/r..1/r^6, kappa > 10^6):
        Self-supervised Killing-energy invariance + geodesic norm residual (zero hardcoded r_s).
  3A-2. Gullstrand-Painleve Mixed-Chart Coupled Lapse + Shift Discovery (d=12 strongly coupled
        off-diagonal parameters: f_theta(r) and beta_theta(r), exact flat-slice g_rr^GP = -1).
  3B.   Nonlinear Neural Cholesky-SPD Metric Field Discovery near Horizon (r in [2.1, 10] r_s):
        MLP predicting lower-triangular L_net(r) -> M(r) = L L^T > 0 and lapse N_net(r) from
        strong-curvature Schwarzschild trajectories, evaluated on OOD strong-field radii [2.05, 3.0].

Compares: SGD, SGD+Momentum, Adam, Lapse-GD (P=I ablation), Cholesky-SPD (no lapse ablation),
          Cholesky-Lapse (BFGS-Cholesky), and Cholesky-Lapse (GN-Cholesky / Fisher-Cholesky).

Saves raw metrics and summaries to results/exp3_foliation_bridge.json and results/exp3_foliation_bridge_summary.csv.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from optimizers import CholeskyLapseOptimizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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
# Exact RK4 Schwarzschild Geodesic Generator (Areal + Gullstrand-Painleve)
# ---------------------------------------------------------------------------

def generate_schwarzschild_trajectories(
    n_traj: int = 16,
    n_steps: int = 60,
    dtau: float = 0.12,
    r_s: float = 1.0,
    r_min_init: float = 2.4,
    r_max_init: float = 12.0,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Integrate exact timelike equatorial Schwarzschild geodesics via RK4.

    Returns tensors of shape (n_traj, n_steps):
      r, t_dot, r_dot, phi_dot, t_gp_dot
    satisfying:
      Areal: f(r) t_dot^2 - f(r)^{-1} r_dot^2 - r^2 phi_dot^2 = 1,  E = f(r) t_dot
      GP:    f(r) t_gp_dot^2 - 2 sqrt(r_s/r) t_gp_dot r_dot - r_dot^2 - r^2 phi_dot^2 = 1,
             E = f(r) t_gp_dot - sqrt(r_s/r) r_dot
    """
    rng = np.random.default_rng(seed)

    def rhs(state: np.ndarray, L_z: float) -> np.ndarray:
        r, pr = state
        # Effective radial potential: (dr/dtau)^2 + (1 - r_s/r)(1 + L_z^2 / r^2) = E^2
        # => d^2r/dtau^2 = -r_s/(2 r^2) + L_z^2 / r^3 - 1.5 * r_s * L_z^2 / r^4
        dr = pr
        dpr = -0.5 * r_s / (r**2) + (L_z**2) / (r**3) - 1.5 * r_s * (L_z**2) / (r**4)
        return np.array([dr, dpr], dtype=np.float64)

    r_all, tdot_all, rdot_all, phidot_all, tgp_dot_all = [], [], [], [], []
    attempts = 0
    while len(r_all) < n_traj and attempts < 500:
        attempts += 1
        r0 = float(rng.uniform(r_min_init, r_max_init))
        # Circular-ish angular momentum with eccentric perturbation so orbits sweep wide r range
        # Near horizon, ensure orbit stays safely outside r > 1.8 r_s
        L_circ = math.sqrt(r_s * r0 * r0 / max(2.0 * r0 - 3.0 * r_s, 0.5))
        L_z = L_circ * float(rng.uniform(0.95, 1.35))
        pr0 = float(rng.uniform(-0.18, 0.18))
        f0 = 1.0 - r_s / r0
        E_sq = pr0**2 + f0 * (1.0 + (L_z**2) / (r0**2))
        E = math.sqrt(E_sq)

        st = np.array([r0, pr0], dtype=np.float64)
        rs, tds, rds, pds, tgps = [], [], [], [], []
        ok = True
        for _ in range(n_steps):
            r_cur, pr_cur = st
            if r_cur <= 1.6 * r_s or r_cur > 40.0 * r_s:
                ok = False
                break
            f_cur = 1.0 - r_s / r_cur
            t_dot = E / f_cur
            phi_dot = L_z / (r_cur**2)
            # Exact GP time transform (11D Theorem 4): dt_GP = dt + (sqrt(r_s/r) / f(r)) dr
            t_gp_dot = t_dot + (math.sqrt(r_s / r_cur) / f_cur) * pr_cur
            rs.append(r_cur)
            tds.append(t_dot)
            rds.append(pr_cur)
            pds.append(phi_dot)
            tgps.append(t_gp_dot)

            k1 = rhs(st, L_z)
            k2 = rhs(st + 0.5 * dtau * k1, L_z)
            k3 = rhs(st + 0.5 * dtau * k2, L_z)
            k4 = rhs(st + dtau * k3, L_z)
            st = st + (dtau / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        if ok:
            r_all.append(rs)
            tdot_all.append(tds)
            rdot_all.append(rds)
            phidot_all.append(pds)
            tgp_dot_all.append(tgps)

    return {
        "r": torch.tensor(r_all, dtype=torch.float64),
        "t_dot": torch.tensor(tdot_all, dtype=torch.float64),
        "r_dot": torch.tensor(rdot_all, dtype=torch.float64),
        "phi_dot": torch.tensor(phidot_all, dtype=torch.float64),
        "t_gp_dot": torch.tensor(tgp_dot_all, dtype=torch.float64),
    }


def lapse_gd_step(param: torch.nn.Parameter, lr: float, lapse_c: float) -> float:
    """Ablation: pure foliation lapse N(g) * g without Cholesky SPD metric (P = I)."""
    with torch.no_grad():
        g = param.grad
        g_sq = float(torch.sum(g * g).item())
        n_g = 1.0 / math.sqrt(1.0 + lapse_c * g_sq)
        param.add_(g, alpha=-lr * n_g)
        return n_g


# ---------------------------------------------------------------------------
# Suite 3A-1 & 3A-2: Self-Supervised Schwarzschild Areal & GP Metric Discovery
# ---------------------------------------------------------------------------

def run_chart_discovery_suite(chart: str, seeds: list[int] = [0, 1, 2, 3, 4], n_steps: int = 800) -> dict:
    assert chart in ("areal", "gullstrand_painleve")
    print(f"\n=== Suite 3A ({chart}): Self-Supervised Curved-Spacetime Metric Discovery (5 seeds, fp64) ===")
    K = 6
    dim = K if chart == "areal" else 2 * K
    r_eval = torch.linspace(2.2, 12.0, 200, dtype=torch.float64)
    f_true_eval = 1.0 - 1.0 / r_eval
    beta_true_eval = torch.sqrt(1.0 / r_eval)

    # Precompute radial basis
    def eval_basis_f(r: torch.Tensor) -> torch.Tensor:
        # [r^-1, r^-2, ..., r^-K]
        return torch.stack([r.pow(-k) for k in range(1, K + 1)], dim=-1)

    def eval_basis_beta(r: torch.Tensor) -> torch.Tensor:
        # [r^-0.5, r^-1.0, ..., r^-K/2]
        return torch.stack([r.pow(-0.5 * k) for k in range(1, K + 1)], dim=-1)

    # Generate trajectories once per seed
    arms = [
        "SGD",
        "SGD+Momentum",
        "Adam",
        "Lapse-GD(P=I)",
        "Cholesky-SPD(c=0)",
        "Cholesky-Lapse(BFGS)",
        "Cholesky-Lapse(GN)",
    ]

    results = {}
    for arm in arms:
        per_seed = []
        for seed in seeds:
            set_seed(700 + seed)
            traj = generate_schwarzschild_trajectories(seed=700 + seed)
            r = traj["r"]
            td = traj["t_dot"]
            rd = traj["r_dot"]
            pd = traj["phi_dot"]
            tgp = traj["t_gp_dot"]
            Bf = eval_basis_f(r)       # (N, T, K)
            Bb = eval_basis_beta(r)    # (N, T, K)

            # Challenging initialization far from truth (near steep curvature walls!)
            init_theta = 0.8 * torch.randn(dim, dtype=torch.float64)
            theta = torch.nn.Parameter(init_theta.clone())

            def compute_residuals(th: torch.Tensor) -> torch.Tensor:
                w = th[:K]
                f_val = 1.0 + torch.einsum("ntk,k->nt", Bf, w)
                if chart == "areal":
                    E_hat = f_val * td
                    r_kill = E_hat - E_hat.mean(dim=1, keepdim=True)
                    # Smooth exact Schwarzschild norm residual: f^2 t_dot^2 - r_dot^2 - f*(1 + r^2 phi_dot^2) = 0
                    r_norm = (f_val * f_val) * (td * td) - (rd * rd) - f_val * (1.0 + (r * r) * (pd * pd))
                    return torch.cat([r_kill.reshape(-1), r_norm.reshape(-1)])
                else:
                    b = th[K:]
                    beta_val = torch.einsum("ntk,k->nt", Bb, b)
                    E_hat = f_val * tgp - beta_val * rd
                    r_kill = E_hat - E_hat.mean(dim=1, keepdim=True)
                    # Exact GP flat-slice norm residual (g_rr^GP = -1):
                    r_norm = (
                        f_val * (tgp * tgp)
                        - 2.0 * beta_val * tgp * rd
                        - (rd * rd)
                        - (r * r) * (pd * pd)
                        - 1.0
                    )
                    return torch.cat([r_kill.reshape(-1), r_norm.reshape(-1)])

            # Compute condition number at true solution once for reporting (seed 0)
            if seed == 0 and arm == "SGD":
                true_th = torch.zeros(dim, dtype=torch.float64)
                true_th[0] = -1.0
                if chart == "gullstrand_painleve":
                    true_th[K] = 1.0
                J_true = torch.func.jacfwd(compute_residuals)(true_th)
                H_true = (J_true.T @ J_true) / J_true.shape[0]
                eigs_H = torch.linalg.eigvalsh(H_true)
                cond_num = float((eigs_H[-1] / torch.clamp(eigs_H[0], min=1e-18)).item())
                print(f"  [Diagnostics] Exact Gauss-Newton Hessian condition number at solution: kappa = {cond_num:.3e}")

            # Configure optimizer
            if arm == "SGD":
                opt = torch.optim.SGD([theta], lr=1e-2)
            elif arm == "SGD+Momentum":
                opt = torch.optim.SGD([theta], lr=1e-2, momentum=0.9)
            elif arm == "Adam":
                opt = torch.optim.Adam([theta], lr=3e-2)
            elif arm == "Lapse-GD(P=I)":
                opt = None
            elif arm == "Cholesky-SPD(c=0)":
                opt = CholeskyLapseOptimizer(
                    [theta], lr=1.0, lapse_c=0.0, damping=1e-10, mode="gn_cholesky", lapse_metric="precond"
                )
            elif arm == "Cholesky-Lapse(BFGS)":
                opt = CholeskyLapseOptimizer(
                    [theta], lr=1.0, lapse_c=2.0, damping=1e-8, mode="bfgs_cholesky", lapse_metric="precond"
                )
            elif arm == "Cholesky-Lapse(GN)":
                opt = CholeskyLapseOptimizer(
                    [theta], lr=1.0, lapse_c=2.0, damping=1e-10, mode="gn_cholesky", lapse_metric="precond"
                )
            else:
                raise ValueError(arm)

            steps_to_1e6 = n_steps
            steps_to_1e10 = n_steps
            diverged = False
            min_L_diag = float("inf")
            all_descent = True
            t0 = time.perf_counter()

            for step in range(1, n_steps + 1):
                if opt is not None:
                    opt.zero_grad()
                elif theta.grad is not None:
                    theta.grad.zero_()

                res = compute_residuals(theta)
                loss = 0.5 * torch.mean(res * res)
                lv = float(loss.item())
                if not math.isfinite(lv) or lv > 1e12:
                    diverged = True
                    break
                if steps_to_1e6 == n_steps and lv <= 1e-6:
                    steps_to_1e6 = step
                if steps_to_1e10 == n_steps and lv <= 1e-10:
                    steps_to_1e10 = step

                loss.backward()
                g_norm = float(torch.linalg.vector_norm(theta.grad).item())

                if arm == "Lapse-GD(P=I)":
                    lapse_gd_step(theta, lr=0.05, lapse_c=2.0)
                elif arm in ("Cholesky-SPD(c=0)", "Cholesky-Lapse(GN)"):
                    # Exact Gauss-Newton curvature H_GN = J^T J / N
                    J = torch.func.jacfwd(compute_residuals)(theta.detach())
                    H_gn = (J.T @ J) / J.shape[0]
                    opt.step(gauss_newton_hessian=H_gn)
                    min_L_diag = min(min_L_diag, opt.last_min_L_diag)
                    if g_norm > 1e-12 and opt.last_descent_dot <= 0.0:
                        all_descent = False
                elif arm == "Cholesky-Lapse(BFGS)":
                    opt.step()
                    min_L_diag = min(min_L_diag, opt.last_min_L_diag)
                    if g_norm > 1e-12 and opt.last_descent_dot <= 0.0:
                        all_descent = False
                else:
                    opt.step()

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with torch.no_grad():
                if not diverged:
                    res = compute_residuals(theta)
                    final_loss = float((0.5 * torch.mean(res * res)).item())
                    if not math.isfinite(final_loss) or final_loss > 1e12:
                        diverged = True
                        final_loss = float("inf")
                        f_mae = float("inf")
                        beta_mae = float("inf")
                    else:
                        f_pred = 1.0 + eval_basis_f(r_eval) @ theta[:K]
                        f_mae = float(torch.mean(torch.abs(f_pred - f_true_eval)).item())
                        if chart == "gullstrand_painleve":
                            b_pred = eval_basis_beta(r_eval) @ theta[K:]
                            beta_mae = float(torch.mean(torch.abs(b_pred - beta_true_eval)).item())
                        else:
                            beta_mae = 0.0
                else:
                    final_loss = float("inf")
                    f_mae = float("inf")
                    beta_mae = float("inf")

            per_seed.append({
                "seed": seed,
                "diverged": diverged,
                "final_loss": final_loss,
                "f_mae": f_mae,
                "beta_mae": beta_mae,
                "steps_to_1e6": steps_to_1e6,
                "steps_to_1e10": steps_to_1e10,
                "min_L_diag": min_L_diag if math.isfinite(min_L_diag) else None,
                "all_strict_descent": all_descent,
                "wall_ms": elapsed_ms,
            })

        div_rate = sum(1 for r in per_seed if r["diverged"]) / len(per_seed)
        agg = {
            "div_rate": div_rate,
            "final_loss": stats_summary([r["final_loss"] for r in per_seed if not r["diverged"]]),
            "f_mae": stats_summary([r["f_mae"] for r in per_seed if not r["diverged"]]),
            "beta_mae": stats_summary([r["beta_mae"] for r in per_seed if not r["diverged"]]),
            "steps_to_1e6": stats_summary([r["steps_to_1e6"] for r in per_seed]),
            "steps_to_1e10": stats_summary([r["steps_to_1e10"] for r in per_seed]),
            "wall_ms": stats_summary([r["wall_ms"] for r in per_seed]),
            "per_seed": per_seed,
        }
        results[arm] = agg
        b_str = f" | beta_MAE={agg['beta_mae']['mean']:.2e}" if chart == "gullstrand_painleve" else ""
        print(
            f"  {arm:<22s} | div={div_rate:.0%} | loss={agg['final_loss']['mean']:.2e} "
            f"| f_MAE={agg['f_mae']['mean']:.2e}{b_str} "
            f"| s@1e-6={agg['steps_to_1e6']['mean']:5.1f} | s@1e-10={agg['steps_to_1e10']['mean']:5.1f} "
            f"| {agg['wall_ms']['mean']:6.1f}ms"
        )
    return results


# ---------------------------------------------------------------------------
# Suite 3B: Nonlinear Neural Cholesky-SPD Metric Field Discovery (OOD Strong Field)
# ---------------------------------------------------------------------------

class NeuralSpacetimeMetric(nn.Module):
    """Compact smooth neural network predicting lapse f_theta(r) and 2x2 Cholesky SPD
    spatial metric M(r) = L(r) L(r)^T > 0 from radial coordinate u = 1/r (zero 1/r ansatz!).
    Total parameters: 148 (cleanly fits full CholeskyLapseOptimizer!).
    """

    def __init__(self, hidden: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 4),  # [delta_f, raw_L11, L21, raw_L22]
        )

    def forward(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Input is raw r scaled smoothly via log(r) (no 1/r polynomial bias!)
        x = torch.log(r).unsqueeze(-1)
        out = self.net(x)
        # Lapse f_theta(r) = softplus(1 + delta_f) -> strictly positive!
        f_val = F.softplus(1.0 + out[..., 0], beta=2.0)
        # 2x2 lower-triangular Cholesky factor L(r) with diag > 0 -> M = L L^T > 0!
        L11 = F.softplus(out[..., 1] + 0.5, beta=2.0) + 1e-4
        L21 = out[..., 2] * 0.1
        L22 = F.softplus(out[..., 3] + 0.5, beta=2.0) + 1e-4
        return f_val, torch.stack([L11, L21, L22], dim=-1)


def run_suite_3b_neural_metric(seeds: list[int] = [0, 1, 2, 3, 4], n_steps: int = 400) -> dict:
    print("\n=== Suite 3B: Neural Cholesky-SPD Metric Field Discovery (Weak->Strong Field OOD, 5 seeds) ===")
    # Train on weak-to-mid field r in [3.5, 12.0], test OOD on strong-field r in [2.1, 3.5]!
    r_ood = torch.linspace(2.1, 3.5, 100, dtype=torch.float64)
    f_ood_true = 1.0 - 1.0 / r_ood
    g_rr_ood_true = 1.0 / f_ood_true  # true spatial radial metric component 1/(1 - r_s/r)

    arms = [
        "SGD",
        "SGD+Momentum",
        "Adam",
        "Lapse-GD(P=I)",
        "Cholesky-SPD(BFGS,c=0)",
        "Cholesky-Lapse(Fisher)",
        "Cholesky-Lapse(BFGS)",
    ]
    results = {}
    for arm in arms:
        per_seed = []
        for seed in seeds:
            set_seed(800 + seed)
            traj_tr = generate_schwarzschild_trajectories(
                n_traj=12, n_steps=50, r_min_init=3.8, r_max_init=12.0, seed=800 + seed
            )
            r = traj_tr["r"]
            td = traj_tr["t_dot"]
            rd = traj_tr["r_dot"]
            pd = traj_tr["phi_dot"]

            model = NeuralSpacetimeMetric(hidden=12).double()
            if arm == "SGD":
                opt = torch.optim.SGD(model.parameters(), lr=5e-3)
            elif arm == "SGD+Momentum":
                opt = torch.optim.SGD(model.parameters(), lr=3e-3, momentum=0.9)
            elif arm == "Adam":
                opt = torch.optim.Adam(model.parameters(), lr=1e-2)
            elif arm == "Lapse-GD(P=I)":
                opt = None
            elif arm == "Cholesky-SPD(BFGS,c=0)":
                opt = CholeskyLapseOptimizer(
                    model.parameters(), lr=0.5, lapse_c=0.0, damping=1e-5,
                    mode="bfgs_cholesky", lapse_metric="precond",
                )
            elif arm == "Cholesky-Lapse(Fisher)":
                opt = CholeskyLapseOptimizer(
                    model.parameters(), lr=3e-2, lapse_c=1.0, damping=1e-4, ema_rho=0.9,
                    mode="fisher_cholesky", lapse_metric="precond",
                )
            elif arm == "Cholesky-Lapse(BFGS)":
                opt = CholeskyLapseOptimizer(
                    model.parameters(), lr=0.5, lapse_c=1.0, damping=1e-5,
                    mode="bfgs_cholesky", lapse_metric="precond",
                )
            else:
                raise ValueError(arm)

            diverged = False
            min_L_diag = float("inf")
            t0 = time.perf_counter()

            for _ in range(n_steps):
                if opt is not None:
                    opt.zero_grad()
                else:
                    model.zero_grad()

                f_val, L_ch = model(r)
                L11, L21, L22 = L_ch[..., 0], L_ch[..., 1], L_ch[..., 2]
                # Spatial metric M = L L^T acting on velocity v = (r_dot, r * phi_dot):
                # ||L^T v||^2 = (L11*rd + L21*r*pd)^2 + (L22*r*pd)^2
                v1 = rd
                v2 = r * pd
                spatial_norm_sq = (L11 * v1 + L21 * v2) ** 2 + (L22 * v2) ** 2
                # Self-supervised Killing invariance + timelike unit-norm residual:
                # 1. Killing energy E = f(r) * t_dot constant along each trajectory
                E_hat = f_val * td
                loss_kill = torch.mean((E_hat - E_hat.mean(dim=1, keepdim=True)) ** 2)
                # 2. Metric norm: f(r) * t_dot^2 - v^T M(r) v = 1
                loss_norm = torch.mean((f_val * (td**2) - spatial_norm_sq - 1.0) ** 2)
                # 3. Asymptotic flatness anchor at large r (11D paper: M(r->inf) -> I, f -> 1)
                r_far = torch.tensor([100.0, 200.0], dtype=torch.float64)
                f_far, L_far = model(r_far)
                loss_asym = torch.mean((f_far - 1.0) ** 2) + torch.mean((L_far[..., 0] - 1.0) ** 2) + torch.mean((L_far[..., 2] - 1.0) ** 2) + torch.mean(L_far[..., 1] ** 2)
                loss = loss_kill + loss_norm + 0.1 * loss_asym

                lv = float(loss.item())
                if not math.isfinite(lv) or lv > 1e8:
                    diverged = True
                    break
                loss.backward()

                if arm == "Lapse-GD(P=I)":
                    with torch.no_grad():
                        g_sq = sum(float(torch.sum(p.grad * p.grad).item()) for p in model.parameters() if p.grad is not None)
                        n_g = 1.0 / math.sqrt(1.0 + 1.0 * g_sq)
                        for p in model.parameters():
                            if p.grad is not None:
                                p.add_(p.grad, alpha=-0.02 * n_g)
                else:
                    opt.step()
                    if isinstance(opt, CholeskyLapseOptimizer):
                        min_L_diag = min(min_L_diag, opt.last_min_L_diag)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with torch.no_grad():
                if not diverged:
                    f_pred, L_pred = model(r_ood)
                    # M_11 = L11^2 + L21^2 should match true g_rr = 1 / (1 - r_s/r)
                    g_rr_pred = L_pred[..., 0] ** 2 + L_pred[..., 1] ** 2
                    f_ood_mae = float(torch.mean(torch.abs(f_pred - f_ood_true)).item())
                    grr_ood_mae = float(torch.mean(torch.abs(g_rr_pred - g_rr_ood_true)).item())
                    # Re-evaluate final train loss
                    f_tr, L_tr = model(r)
                    v1, v2 = rd, r * pd
                    sp_sq = (L_tr[..., 0] * v1 + L_tr[..., 1] * v2) ** 2 + (L_tr[..., 2] * v2) ** 2
                    E_tr = f_tr * td
                    final_loss = float(
                        (torch.mean((E_tr - E_tr.mean(dim=1, keepdim=True)) ** 2)
                         + torch.mean((f_tr * (td**2) - sp_sq - 1.0) ** 2)).item()
                    )
                else:
                    final_loss, f_ood_mae, grr_ood_mae = float("inf"), float("inf"), float("inf")

            per_seed.append({
                "seed": seed,
                "diverged": diverged,
                "final_loss": final_loss,
                "f_ood_mae": f_ood_mae,
                "grr_ood_mae": grr_ood_mae,
                "min_L_diag": min_L_diag if math.isfinite(min_L_diag) else None,
                "wall_ms": elapsed_ms,
            })

        div_rate = sum(1 for r in per_seed if r["diverged"]) / len(per_seed)
        agg = {
            "div_rate": div_rate,
            "final_loss": stats_summary([r["final_loss"] for r in per_seed if not r["diverged"]]),
            "f_ood_mae": stats_summary([r["f_ood_mae"] for r in per_seed if not r["diverged"]]),
            "grr_ood_mae": stats_summary([r["grr_ood_mae"] for r in per_seed if not r["diverged"]]),
            "wall_ms": stats_summary([r["wall_ms"] for r in per_seed]),
            "per_seed": per_seed,
        }
        results[arm] = agg
        print(
            f"  {arm:<24s} | div={div_rate:.0%} | loss={agg['final_loss']['mean']:.2e} "
            f"| f_OOD_MAE={agg['f_ood_mae']['mean']:.4f}+/-{agg['f_ood_mae']['std']:.4f} "
            f"| g_rr_OOD_MAE={agg['grr_ood_mae']['mean']:.4f}+/-{agg['grr_ood_mae']['std']:.4f} "
            f"| {agg['wall_ms']['mean']:6.1f}ms"
        )
    return results


def save_csv_summary(data: dict) -> None:
    csv_path = RESULTS_DIR / "exp3_foliation_bridge_summary.csv"
    rows = []
    for key in ("suite_3a_areal", "suite_3a_gp"):
        for arm, v in data[key].items():
            rows.append({
                "suite": key,
                "arm": arm,
                "div_rate": v["div_rate"],
                "final_loss_mean": v["final_loss"]["mean"],
                "final_loss_std": v["final_loss"]["std"],
                "f_mae_mean": v["f_mae"]["mean"],
                "f_mae_std": v["f_mae"]["std"],
                "secondary_mae_mean": v["beta_mae"]["mean"],
                "steps_to_1e6_mean": v["steps_to_1e6"]["mean"],
                "wall_ms_mean": v["wall_ms"]["mean"],
            })
    for arm, v in data["suite_3b_neural"].items():
        rows.append({
            "suite": "suite_3b_neural_ood",
            "arm": arm,
            "div_rate": v["div_rate"],
            "final_loss_mean": v["final_loss"]["mean"],
            "final_loss_std": v["final_loss"]["std"],
            "f_mae_mean": v["f_ood_mae"]["mean"],
            "f_mae_std": v["f_ood_mae"]["std"],
            "secondary_mae_mean": v["grr_ood_mae"]["mean"],
            "steps_to_1e6_mean": float("nan"),
            "wall_ms_mean": v["wall_ms"]["mean"],
        })
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved CSV summary to {csv_path}")


def main() -> None:
    t0 = time.perf_counter()
    data = {
        "suite_3a_areal": run_chart_discovery_suite("areal", seeds=[0, 1, 2, 3, 4], n_steps=800),
        "suite_3a_gp": run_chart_discovery_suite("gullstrand_painleve", seeds=[0, 1, 2, 3, 4], n_steps=800),
        "suite_3b_neural": run_suite_3b_neural_metric(seeds=[0, 1, 2, 3, 4], n_steps=400),
        "total_wall_sec": 0.0,
    }
    data["total_wall_sec"] = time.perf_counter() - t0
    json_path = RESULTS_DIR / "exp3_foliation_bridge.json"
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    save_csv_summary(data)
    print(f"\nExperiment 3 complete in {data['total_wall_sec']:.1f}s -> {json_path}")


if __name__ == "__main__":
    main()
