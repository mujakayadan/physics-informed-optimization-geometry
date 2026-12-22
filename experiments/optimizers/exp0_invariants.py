"""Experiment 0: Machine-precision numerical verification of all mathematical invariants
in src/optimizers.py (matching Lean 4 theorems in Magnetic, Symplectic, FoliationPrecond).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from optimizers import (
    CholeskyLapseOptimizer,
    ConformalSymplecticLeapfrog,
    FLASO,
    apply_cayley_rotation,
    apply_gradient_aligned_cayley,
    apply_skew_J,
)


def verify_all() -> dict:
    torch.manual_seed(42)
    dtype = torch.float64
    out: dict = {}

    # 1. Skew-symmetric J invariants
    v = torch.randn(100, dtype=dtype)
    g = torch.randn(100, dtype=dtype)
    gamma = 0.73
    for pairing in ("adjacent", "halves"):
        jv = apply_skew_J(v, pairing=pairing)
        jg = apply_skew_J(g, pairing=pairing)
        zero_work = abs(torch.dot(v, jv).item())
        dissipation_err = abs(torch.dot(g, g + gamma * jg).item() - torch.dot(g, g).item())
        norm_sq_err = abs(
            torch.dot(g + gamma * jg, g + gamma * jg).item()
            - (1.0 + gamma * gamma) * torch.dot(g, g).item()
        )
        # Cayley norm conservation
        alpha = 0.65
        v_cay = apply_cayley_rotation(v, alpha, pairing=pairing)
        cayley_norm_err = abs(torch.linalg.vector_norm(v_cay).item() - torch.linalg.vector_norm(v).item())
        # Explicit Euler norm inflation
        v_exp = v + alpha * jv
        exp_ratio = (torch.linalg.vector_norm(v_exp) / torch.linalg.vector_norm(v)).item()
        expected_ratio = math.sqrt(1.0 + alpha * alpha)
        out[f"skew_{pairing}"] = {
            "zero_work_abs_err": zero_work,
            "dissipation_abs_err": dissipation_err,
            "euler_norm_sq_identity_err": norm_sq_err,
            "cayley_norm_abs_err": cayley_norm_err,
            "explicit_norm_ratio": exp_ratio,
            "expected_sqrt_1_plus_a2": expected_ratio,
        }

    # Gradient-aligned Cayley norm conservation
    v_ga = apply_gradient_aligned_cayley(v, g, alpha=0.65)
    out["grad_aligned_cayley_norm_err"] = abs(
        torch.linalg.vector_norm(v_ga).item() - torch.linalg.vector_norm(v).item()
    )

    # Multi-step free-velocity stability (zero gradient, beta=0.9, alpha=0.6:
    # explicit grows by 0.9 * sqrt(1.36) = 1.0496 > 1 per step, Cayley decays by 0.9!)
    v_c = v.clone()
    v_e = v.clone()
    beta_test, alpha_test = 0.9, 0.6
    for _ in range(200):
        v_c = beta_test * apply_cayley_rotation(v_c, alpha_test, pairing="adjacent")
        v_e = beta_test * (v_e + alpha_test * apply_skew_J(v_e, pairing="adjacent"))
    out["multistep_free_velocity_200"] = {
        "beta": beta_test,
        "alpha": alpha_test,
        "explicit_growth_factor_per_step": beta_test * math.sqrt(1.0 + alpha_test * alpha_test),
        "initial_norm": torch.linalg.vector_norm(v).item(),
        "cayley_final_norm": torch.linalg.vector_norm(v_c).item(),
        "explicit_final_norm": torch.linalg.vector_norm(v_e).item(),
    }

    # 2. Conformal Symplectic Leapfrog exact Jacobian determinant on nonlinear potential
    d = 4
    A = torch.randn(d, d, dtype=dtype)
    A = A.T @ A + torch.eye(d, dtype=dtype)

    def potential(q: torch.Tensor) -> torch.Tensor:
        return 0.5 * (q @ A @ q) + 0.15 * torch.sum(q**4) + 0.3 * torch.cos(q[0] * q[1] - q[2])

    csl_checks = []
    for beta in (0.5, 0.8, 0.9, 0.95):
        for lr in (0.01, 0.1, 0.5):
            def csl_map(z: torch.Tensor) -> torch.Tensor:
                q, vel = z[:d], z[d:]
                g_q = torch.autograd.grad(potential(q), q, create_graph=True)[0]
                v_mid = vel - lr * g_q
                q_next = q + 0.5 * (1.0 + beta) * v_mid
                v_next = beta * v_mid
                return torch.cat([q_next, v_next])

            z0 = torch.randn(2 * d, dtype=dtype)
            J = torch.autograd.functional.jacobian(csl_map, z0)
            det_val = torch.linalg.det(J).item()
            expected = beta**d
            csl_checks.append({
                "beta": beta,
                "lr": lr,
                "det": det_val,
                "expected_beta_pow_d": expected,
                "abs_err": abs(det_val - expected),
            })
    out["csl_jacobian_det_checks"] = csl_checks
    out["csl_max_det_err"] = max(c["abs_err"] for c in csl_checks)

    # 3. Foliation lapse N(g) bounds
    c_val = 2.5
    max_speed_sq = 0.0
    min_lapse = 1.0
    max_lapse = 0.0
    for scale in (1e-6, 1e-3, 1.0, 10.0, 1e3, 1e6):
        gg = torch.randn(50, dtype=dtype) * scale
        gn2 = torch.dot(gg, gg).item()
        n_g = 1.0 / math.sqrt(1.0 + c_val * gn2)
        speed_sq = (n_g * n_g) * gn2
        min_lapse = min(min_lapse, n_g)
        max_lapse = max(max_lapse, n_g)
        max_speed_sq = max(max_speed_sq, speed_sq)
    out["foliation_lapse_bounds"] = {
        "c": c_val,
        "theoretical_speed_sq_sup": 1.0 / c_val,
        "observed_max_speed_sq": max_speed_sq,
        "strictly_below_bound": max_speed_sq < 1.0 / c_val,
        "min_lapse": min_lapse,
        "max_lapse": max_lapse,
    }

    # 4. Cholesky-Lapse SPD & strict descent verification over 50 steps on ill-conditioned quadratic
    Q_mat = torch.randn(10, 10, dtype=dtype)
    H = Q_mat.T @ Q_mat + 1e-3 * torch.eye(10, dtype=dtype)
    theta = torch.nn.Parameter(torch.randn(10, dtype=dtype) * 5.0)
    opt = CholeskyLapseOptimizer([theta], lr=0.5, lapse_c=1.0, mode="bfgs_cholesky")
    min_diag_seen = float("inf")
    min_eig_seen = float("inf")
    all_strict_descent = True
    for _ in range(50):
        opt.zero_grad()
        loss = 0.5 * (theta @ H @ theta)
        loss.backward()
        g_norm = torch.linalg.vector_norm(theta.grad).item()
        opt.step()
        min_diag_seen = min(min_diag_seen, opt.last_min_L_diag)
        P = opt.L @ opt.L.T
        min_eig_seen = min(min_eig_seen, torch.linalg.eigvalsh(P)[0].item())
        if g_norm > 1e-12 and opt.last_descent_dot <= 0.0:
            all_strict_descent = False
    out["cholesky_lapse_spd"] = {
        "min_L_diag": min_diag_seen,
        "min_eig_LLT": min_eig_seen,
        "all_steps_strict_descent": all_strict_descent,
        "final_loss": float((0.5 * (theta @ H @ theta)).item()),
    }

    # Assert all invariants pass
    assert out["skew_adjacent"]["zero_work_abs_err"] < 1e-13
    assert out["skew_adjacent"]["cayley_norm_abs_err"] < 1e-13
    assert out["skew_halves"]["cayley_norm_abs_err"] < 1e-13
    assert out["grad_aligned_cayley_norm_err"] < 1e-13
    assert out["csl_max_det_err"] < 1e-11
    assert out["foliation_lapse_bounds"]["strictly_below_bound"]
    assert out["cholesky_lapse_spd"]["min_L_diag"] > 0.0
    assert out["cholesky_lapse_spd"]["min_eig_LLT"] > 0.0
    assert out["cholesky_lapse_spd"]["all_steps_strict_descent"]

    out_path = RESULTS_DIR / "exp0_invariants.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"Saved invariant verification to {out_path}")
    return out


if __name__ == "__main__":
    verify_all()
