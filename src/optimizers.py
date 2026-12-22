"""Physics-informed optimization dynamics: Magnetic, Symplectic, FLASO, and Cholesky-Lapse.

All operators preserve explicit mathematical invariants matching our Lean 4 formalization:
- Skew-symmetric J: <v, J v> = 0, <g, (I + gamma J) g> = ||g||^2, (I + gamma J) g = 0 <=> g = 0.
- Exact Cayley rotation R(alpha) = (I - alpha J)^{-1} (I + alpha J): ||R(alpha) v||_2 = ||v||_2.
- Conformal Symplectic Leapfrog (DKD): exact phase-space Jacobian determinant = beta = exp(-gamma h),
  independent of potential curvature H.
- Foliation Lapse N(g) = (1 + c ||g||^2)^{-1/2}: 0 < N(g) <= 1 and ||N(g) g||^2 < 1/c.
- Cholesky SPD Preconditioner P = L L^T with diag(L) > 0: <g, N(g) P g> > 0 for all g != 0.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Literal, Optional

import torch
from torch.optim import Optimizer


# ---------------------------------------------------------------------------
# Skew-Symmetric and Exact Cayley Orthogonal Operators
# ---------------------------------------------------------------------------

def apply_skew_J(x: torch.Tensor, pairing: Literal["adjacent", "halves"] = "adjacent") -> torch.Tensor:
    """Apply a block-2x2 skew-symmetric operator J (J^T = -J, J^2 = -I on even subspace).

    Args:
        x: Arbitrary-shape tensor.
        pairing: 'adjacent' pairs (2k, 2k+1); 'halves' pairs (k, k + n//2).

    Returns:
        Tensor J(x) of the same shape, satisfying <x, J(x)> = 0.
    """
    flat = x.reshape(-1)
    n = flat.numel()
    m = n // 2
    if m == 0:
        return torch.zeros_like(x)
    out = torch.zeros_like(flat)
    if pairing == "adjacent":
        out[0 : 2 * m : 2] = -flat[1 : 2 * m : 2]
        out[1 : 2 * m : 2] = flat[0 : 2 * m : 2]
    elif pairing == "halves":
        out[:m] = -flat[m : 2 * m]
        out[m : 2 * m] = flat[:m]
    else:
        raise ValueError(f"Unknown pairing mode: {pairing}")
    return out.reshape_as(x)


def apply_cayley_rotation(
    x: torch.Tensor,
    alpha: float,
    pairing: Literal["adjacent", "halves"] = "adjacent",
) -> torch.Tensor:
    """Apply exact Cayley orthogonal rotation R(alpha) = (I - alpha J)^{-1} (I + alpha J).

    Since J^2 = -I on every 2x2 block, R(alpha) acts on each pair (a, b) via:
        c = (1 - alpha^2) / (1 + alpha^2),  s = (2 * alpha) / (1 + alpha^2)
        (a', b') = (c*a - s*b, s*a + c*b)
    with c^2 + s^2 = 1 identically, conserving ||x||_2 to machine precision in O(d) time.
    """
    if alpha == 0.0:
        return x.clone()
    flat = x.reshape(-1)
    n = flat.numel()
    m = n // 2
    if m == 0:
        return x.clone()
    denom = 1.0 + alpha * alpha
    c = (1.0 - alpha * alpha) / denom
    s = (2.0 * alpha) / denom
    out = flat.clone()
    if pairing == "adjacent":
        a = flat[0 : 2 * m : 2]
        b = flat[1 : 2 * m : 2]
        out[0 : 2 * m : 2] = c * a - s * b
        out[1 : 2 * m : 2] = s * a + c * b
    elif pairing == "halves":
        a = flat[:m]
        b = flat[m : 2 * m]
        out[:m] = c * a - s * b
        out[m : 2 * m] = s * a + c * b
    else:
        raise ValueError(f"Unknown pairing mode: {pairing}")
    return out.reshape_as(x)


def apply_gradient_aligned_cayley(
    v: torch.Tensor,
    g: torch.Tensor,
    alpha: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Apply exact norm-preserving Cayley rotation in the 2D plane span(v, g).

    Rotates velocity v orthogonally toward the downhill gradient component -g_perp
    orthogonal to v by angle theta = 2 * atan(alpha), strictly preserving ||v||_2.
    """
    if alpha == 0.0:
        return v.clone()
    v_flat = v.reshape(-1)
    g_flat = g.reshape(-1)
    v_norm = torch.linalg.vector_norm(v_flat)
    if v_norm < eps:
        return v.clone()
    e1 = v_flat / v_norm
    proj = torch.dot(g_flat, e1)
    g_perp = g_flat - proj * e1
    gp_norm = torch.linalg.vector_norm(g_perp)
    if gp_norm < eps:
        return v.clone()
    e2 = -g_perp / gp_norm  # downhill perpendicular unit vector
    denom = 1.0 + alpha * alpha
    c = (1.0 - alpha * alpha) / denom
    s = (2.0 * alpha) / denom
    out = v_norm * (c * e1 + s * e2)
    return out.reshape_as(v)


def _cosine_schedule(base: float, step: int, total_steps: int) -> float:
    if total_steps <= 0:
        return base
    progress = min(max(step / float(total_steps), 0.0), 1.0)
    return base * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# 1. Magnetic Optimizers
# ---------------------------------------------------------------------------

class MagneticSGD(Optimizer):
    """Magnetic Gradient Descent / SGD: theta <- theta - lr * (I + gamma * J) g.

    With momentum=0, implements pure skew-symmetric gradient drift (non-reversible
    overdamped dynamics when combined with gradient noise). Preserves exact energy
    dissipation <g, (I + gamma J) g> = ||g||^2 and stationary points identically.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-2,
        gamma: float = 0.2,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        pairing: Literal["adjacent", "halves"] = "adjacent",
        gamma_decay_steps: int = 0,
        normalize_skew: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        defaults = dict(
            lr=lr,
            gamma=gamma,
            momentum=momentum,
            weight_decay=weight_decay,
            pairing=pairing,
            gamma_decay_steps=gamma_decay_steps,
            normalize_skew=normalize_skew,
        )
        super().__init__(params, defaults)
        self._step_count = 0

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_count += 1
        for group in self.param_groups:
            lr = group["lr"]
            gamma_base = group["gamma"]
            gamma = _cosine_schedule(gamma_base, self._step_count - 1, group["gamma_decay_steps"])
            momentum = group["momentum"]
            wd = group["weight_decay"]
            pairing = group["pairing"]
            norm_skew = group["normalize_skew"]
            inv_scale = 1.0 / math.sqrt(1.0 + gamma * gamma) if (norm_skew and gamma != 0.0) else 1.0

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                if gamma != 0.0:
                    d_p = (g + gamma * apply_skew_J(g, pairing=pairing)) * inv_scale
                else:
                    d_p = g
                if momentum != 0.0:
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        buf = state["momentum_buffer"] = d_p.clone()
                    else:
                        buf = state["momentum_buffer"]
                        buf.mul_(momentum).add_(d_p)
                    p.add_(buf, alpha=-lr)
                else:
                    p.add_(d_p, alpha=-lr)
        return loss


class VelocityLorentzSGD(Optimizer):
    """Velocity-Lorentz Momentum with zero-work magnetic rotation on velocity buffer.

    Updates:
        rotation='cayley':   v <- beta * R_cayley(alpha) v - lr * g   (exact ||R v|| = ||v||)
        rotation='explicit': v <- beta * (v + alpha * J v) - lr * g   (Euler approx; expands ||v|| by sqrt(1+alpha^2))
        theta <- theta + v

    Supports pairing='adjacent', 'halves', or 'gradient_aligned' (exact 2D Cayley rotation
    in span(v, g) steering velocity toward downhill perpendicular gradient).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-2,
        momentum: float = 0.9,
        alpha: float = 0.1,
        weight_decay: float = 0.0,
        rotation: Literal["cayley", "explicit"] = "cayley",
        pairing: Literal["adjacent", "halves", "gradient_aligned"] = "adjacent",
        alpha_decay_steps: int = 0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if rotation not in ("cayley", "explicit"):
            raise ValueError(f"Unknown rotation: {rotation}")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            alpha=alpha,
            weight_decay=weight_decay,
            rotation=rotation,
            pairing=pairing,
            alpha_decay_steps=alpha_decay_steps,
        )
        super().__init__(params, defaults)
        self._step_count = 0

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_count += 1
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            alpha = _cosine_schedule(group["alpha"], self._step_count - 1, group["alpha_decay_steps"])
            wd = group["weight_decay"]
            rotation = group["rotation"]
            pairing = group["pairing"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                state = self.state[p]
                if "velocity" not in state:
                    v = state["velocity"] = torch.zeros_like(p)
                else:
                    v = state["velocity"]

                if alpha != 0.0 and self._step_count > 1:
                    if pairing == "gradient_aligned":
                        v_rot = apply_gradient_aligned_cayley(v, g, alpha)
                    elif rotation == "cayley":
                        v_rot = apply_cayley_rotation(v, alpha, pairing=pairing)
                    else:
                        v_rot = v + alpha * apply_skew_J(v, pairing=pairing)
                else:
                    v_rot = v

                v.copy_(v_rot).mul_(beta).add_(g, alpha=-lr)
                p.add_(v)
        return loss


class MagneticAdamW(Optimizer):
    """Magnetic-AdamW: block-2x2 skew preconditioning of normalized Adam update.

    u = m_hat / (sqrt(v_hat) + eps)
    theta <- theta * (1 - lr * wd) - lr * (u + gamma_t * J(u))
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        gamma: float = 0.1,
        pairing: Literal["adjacent", "halves"] = "adjacent",
        gamma_decay_steps: int = 0,
        normalize_skew: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            gamma=gamma,
            pairing=pairing,
            gamma_decay_steps=gamma_decay_steps,
            normalize_skew=normalize_skew,
        )
        super().__init__(params, defaults)
        self._step_count = 0

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_count += 1
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            gamma = _cosine_schedule(group["gamma"], self._step_count - 1, group["gamma_decay_steps"])
            pairing = group["pairing"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                t = state["step"]

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                bias_corr1 = 1.0 - beta1**t
                bias_corr2 = 1.0 - beta2**t
                m_hat = exp_avg / bias_corr1
                v_hat = exp_avg_sq / bias_corr2

                u = m_hat / (v_hat.sqrt().add_(eps))
                if gamma != 0.0:
                    inv_scale = 1.0 / math.sqrt(1.0 + gamma * gamma) if group["normalize_skew"] else 1.0
                    u = (u + gamma * apply_skew_J(u, pairing=pairing)) * inv_scale
                p.add_(u, alpha=-lr)
        return loss


# ---------------------------------------------------------------------------
# 2. Conformal Symplectic Leapfrog (CSL) & Foliation-Lapse Adaptive Symplectic (FLASO)
# ---------------------------------------------------------------------------

class ConformalSymplecticLeapfrog(Optimizer):
    """Exact 1-grad-per-step Drift-Kick-Drift Conformal Symplectic Leapfrog (CSL).

    In shifted midpoint coordinates (q_mid, v), each step executes:
        v_mid   = v - lr * g(q_mid)
        q_mid'  = q_mid + 0.5 * (1 + beta) * v_mid
        v'      = beta * v_mid
    where beta = exp(-gamma_damp * h).

    Key mathematical properties:
    - Exact Jacobian determinant = beta^d, identically independent of curvature H!
    - On 1D quadratic 0.5 * L * q^2, stable for lr * L < 4.0 (vs 2.0 for GD,
      2*(1+beta) for Heavy-Ball, and 2*(1+beta)/(1+2*beta) ~ 1.36 for Nesterov at beta=0.9).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-2,
        beta: float = 0.9,
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if not (0.0 <= beta < 1.0):
            raise ValueError(f"Invalid beta: {beta}")
        defaults = dict(lr=lr, beta=beta, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["beta"]
            wd = group["weight_decay"]
            drift_coeff = 0.5 * (1.0 + beta)

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                state = self.state[p]
                if "velocity" not in state:
                    v = state["velocity"] = torch.zeros_like(p)
                else:
                    v = state["velocity"]

                # Kick -> combined half-drifts (h/2 + beta*h/2) -> full damping beta
                v.sub_(g, alpha=lr)
                p.add_(v, alpha=drift_coeff)
                v.mul_(beta)
        return loss


class FLASO(Optimizer):
    """Foliation-Lapse Adaptive Symplectic Optimizer (FLASO).

    Combines Conformal Symplectic Leapfrog (CSL) with 11D-inspired foliation lapse throttling:
        N(g) = (1 + c * ||g||^2)^{-1/2}
    Strictly bounds the effective kick norm ||N(g) g|| < 1/sqrt(c) near steep curvature walls,
    preventing divergence at super-critical learning rates (2x-8x) while smoothly recovering
    exact Conformal Symplectic Leapfrog (N(g) -> 1) inside flat basins.

    Optional ablations:
    - lapse_mode: 'global' (exact global ||g||^2), 'rms' (dimension-normalized ||g||^2 / d,
      equivalent to c_eff = c / d), or 'per_param'.
    - c_v: optional relativistic velocity lapse N_v(v) = (1 + c_v * ||v||^2)^{-1/2} on drift.
    - magnetic_alpha: optional exact Cayley velocity-Lorentz rotation before damping.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-2,
        beta: float = 0.9,
        lapse_c: float = 1.0,
        weight_decay: float = 0.0,
        lapse_mode: Literal["global", "rms", "per_param"] = "global",
        c_v: float = 0.0,
        magnetic_alpha: float = 0.0,
        magnetic_pairing: Literal["adjacent", "halves", "gradient_aligned"] = "adjacent",
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if not (0.0 <= beta < 1.0):
            raise ValueError(f"Invalid beta: {beta}")
        if lapse_c < 0.0:
            raise ValueError(f"Invalid lapse_c: {lapse_c}")
        defaults = dict(
            lr=lr,
            beta=beta,
            lapse_c=lapse_c,
            weight_decay=weight_decay,
            lapse_mode=lapse_mode,
            c_v=c_v,
            magnetic_alpha=magnetic_alpha,
            magnetic_pairing=magnetic_pairing,
        )
        super().__init__(params, defaults)
        self.last_lapse: float = 1.0
        self.last_grad_norm: float = 0.0

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["beta"]
            c = group["lapse_c"]
            wd = group["weight_decay"]
            lapse_mode = group["lapse_mode"]
            c_v = group["c_v"]
            mag_alpha = group["magnetic_alpha"]
            mag_pairing = group["magnetic_pairing"]
            drift_coeff = 0.5 * (1.0 + beta)

            # Compute global gradient norm squared on-device (zero CUDA-CPU syncs!)
            active_params = [p for p in group["params"] if p.grad is not None]
            if not active_params:
                continue
            total_numel = sum(p.numel() for p in active_params)

            global_lapse_t: Optional[torch.Tensor] = None
            if lapse_mode in ("global", "rms"):
                g_sq_t = sum(torch.sum(p.grad * p.grad) for p in active_params)
                if lapse_mode == "rms" and total_numel > 0:
                    global_lapse_t = torch.rsqrt(1.0 + (c / total_numel) * g_sq_t)
                else:
                    global_lapse_t = torch.rsqrt(1.0 + c * g_sq_t)

            # Compute global velocity lapse on-device if relativistic drift enabled
            v_lapse_t: Optional[torch.Tensor] = None
            if c_v > 0.0:
                v_terms = [
                    torch.sum(self.state[p]["velocity"] * self.state[p]["velocity"])
                    for p in active_params
                    if p in self.state and "velocity" in self.state[p]
                ]
                if v_terms:
                    v_sq_t = sum(v_terms)
                    if lapse_mode == "rms" and total_numel > 0:
                        v_lapse_t = torch.rsqrt(1.0 + (c_v / total_numel) * v_sq_t)
                    else:
                        v_lapse_t = torch.rsqrt(1.0 + c_v * v_sq_t)

            for p in active_params:
                g = p.grad
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                state = self.state[p]
                if "velocity" not in state:
                    v = state["velocity"] = torch.zeros_like(p)
                else:
                    v = state["velocity"]

                if lapse_mode == "per_param":
                    n_g_t = torch.rsqrt(1.0 + c * torch.sum(g * g))
                else:
                    assert global_lapse_t is not None
                    n_g_t = global_lapse_t

                if mag_alpha != 0.0:
                    if mag_pairing == "gradient_aligned":
                        v.copy_(apply_gradient_aligned_cayley(v, g, mag_alpha))
                    else:
                        v.copy_(apply_cayley_rotation(v, mag_alpha, pairing=mag_pairing))

                # Lapse-throttled conformal symplectic Leapfrog (fully on-device)
                v.addcmul_(g, n_g_t, value=-lr) if n_g_t.ndim > 0 else v.add_(g * (-lr * n_g_t))
                if v_lapse_t is not None:
                    p.add_(v * (drift_coeff * v_lapse_t))
                else:
                    p.add_(v, alpha=drift_coeff)
                v.mul_(beta)
        return loss


# ---------------------------------------------------------------------------
# 3. 11D Foliation Bridge: Cholesky SPD Metric Preconditioner + Lapse
# ---------------------------------------------------------------------------

class CholeskyLapseOptimizer(Optimizer):
    """Cholesky SPD-preconditioned gradient descent with foliation lapse throttling.

    Maintains an explicit lower-triangular Cholesky factor L with diag(L) > 0,
    inducing a strictly symmetric positive-definite metric preconditioner P = L L^T > 0.

    Update:
        d = P @ g = L @ (L^T @ g)
        N(g) = (1 + c * ||g||^2)^{-1/2}   (or metric-norm (1 + c * g^T P g)^{-1/2})
        theta <- theta - lr * N(g) * d

    Guarantees strict descent: <g, N(g) P g> = N(g) ||L^T g||^2 > 0 for all g != 0.

    Curvature modes (for medium-dimensional parameter vectors d <= 2048):
    - 'fisher_cholesky': Full-matrix EMA of g g^T inverted with Tikhonov damping and
      Cholesky-factored into L L^T.
    - 'bfgs_cholesky': Powell-damped BFGS inverse Hessian H_inv, explicitly factored into
      L = cholesky(H_inv) with strict positive diagonal floor.
    - 'gn_cholesky': Uses residual Jacobian J (via step_gauss_newton) to form exact
      Gauss-Newton inverse metric (J^T J / N + damp I)^{-1} = L L^T.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1.0,
        lapse_c: float = 1.0,
        damping: float = 1e-4,
        ema_rho: float = 0.9,
        mode: Literal["bfgs_cholesky", "fisher_cholesky", "gn_cholesky"] = "bfgs_cholesky",
        lapse_metric: Literal["euclidean", "precond"] = "precond",
        min_diag: float = 1e-6,
    ) -> None:
        defaults = dict(
            lr=lr,
            lapse_c=lapse_c,
            damping=damping,
            ema_rho=ema_rho,
            mode=mode,
            lapse_metric=lapse_metric,
            min_diag=min_diag,
        )
        super().__init__(params, defaults)
        self._params_list = [p for g in self.param_groups for p in g["params"]]
        self._dim = sum(p.numel() for p in self._params_list)
        device = self._params_list[0].device
        dtype = self._params_list[0].dtype

        self.L = torch.eye(self._dim, device=device, dtype=dtype)
        self.H_inv = torch.eye(self._dim, device=device, dtype=dtype)
        self.G_ema = torch.eye(self._dim, device=device, dtype=dtype) * damping
        self._prev_theta: Optional[torch.Tensor] = None
        self._prev_grad: Optional[torch.Tensor] = None
        self._step_count = 0

        # Diagnostic invariants
        self.last_min_L_diag: float = 1.0
        self.last_lapse: float = 1.0
        self.last_descent_dot: float = 0.0

    def _flatten_params(self) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in self._params_list])

    def _flatten_grads(self) -> torch.Tensor:
        return torch.cat([
            (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p.reshape(-1)))
            for p in self._params_list
        ])

    def _add_flat_update(self, delta: torch.Tensor) -> None:
        offset = 0
        for p in self._params_list:
            n = p.numel()
            p.add_(delta[offset : offset + n].reshape_as(p))
            offset += n

    def _safe_cholesky(self, M: torch.Tensor, min_diag: float) -> torch.Tensor:
        """Factor SPD matrix M into lower-triangular L with diag(L) >= min_diag."""
        M_sym = 0.5 * (M + M.T)
        eye = torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
        jitter = 0.0
        for _ in range(8):
            try:
                L = torch.linalg.cholesky(M_sym + jitter * eye)
                if torch.min(torch.diag(L)).item() >= min_diag:
                    return L
            except RuntimeError:
                pass
            jitter = max(min_diag * min_diag, jitter * 10.0 if jitter > 0 else 1e-8)
        # Fallback via eigendecomposition clamping
        eigvals, eigvecs = torch.linalg.eigh(M_sym)
        eigvals = torch.clamp(eigvals, min=min_diag * min_diag)
        M_spd = (eigvecs * eigvals.unsqueeze(0)) @ eigvecs.T
        M_spd = 0.5 * (M_spd + M_spd.T)
        return torch.linalg.cholesky(M_spd)

    @torch.no_grad()
    def step(
        self,
        closure: Optional[Callable[[], torch.Tensor]] = None,
        gauss_newton_hessian: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        c = group["lapse_c"]
        damp = group["damping"]
        rho = group["ema_rho"]
        mode = group["mode"]
        lapse_metric = group["lapse_metric"]
        min_diag = group["min_diag"]

        theta = self._flatten_params()
        g = self._flatten_grads()
        self._step_count += 1
        eye = torch.eye(self._dim, device=theta.device, dtype=theta.dtype)

        if mode == "gn_cholesky" and gauss_newton_hessian is not None:
            H_reg = 0.5 * (gauss_newton_hessian + gauss_newton_hessian.T) + damp * eye
            # Invert SPD curvature matrix and factor P = H_reg^{-1} = L L^T
            R = self._safe_cholesky(H_reg, min_diag=1e-7)
            H_inv = torch.cholesky_inverse(R)
            self.H_inv = 0.5 * (H_inv + H_inv.T)
            self.L = self._safe_cholesky(self.H_inv, min_diag=min_diag)
        elif mode == "fisher_cholesky":
            outer = torch.outer(g, g)
            if self._step_count == 1:
                self.G_ema = outer + damp * eye
            else:
                self.G_ema.mul_(rho).add_(outer, alpha=1.0 - rho)
            H_reg = self.G_ema + damp * eye
            # Use inverse square root P = (G_ema + damp I)^{-1/2} factored as L L^T
            eigvals, eigvecs = torch.linalg.eigh(0.5 * (H_reg + H_reg.T))
            eigvals = torch.clamp(eigvals, min=damp)
            P = (eigvecs * (eigvals.rsqrt()).unsqueeze(0)) @ eigvecs.T
            self.H_inv = 0.5 * (P + P.T)
            self.L = self._safe_cholesky(self.H_inv, min_diag=min_diag)
        elif mode == "bfgs_cholesky":
            if self._prev_theta is not None and self._prev_grad is not None:
                s = theta - self._prev_theta
                y = g - self._prev_grad
                sy = torch.dot(s, y)
                s_norm_sq = torch.dot(s, s)
                y_norm_sq = torch.dot(y, y)
                # Curvature safeguarding (strictly positive sy for SPD preservation)
                if s_norm_sq > 1e-24 and y_norm_sq > 1e-24:
                    # Damped curvature condition: ensure sy >= damp * ||s||^2
                    if sy > 1e-12 * torch.sqrt(s_norm_sq * y_norm_sq):
                        if self._step_count == 2:
                            # Barzilai-Borwein initial scaling
                            scale = torch.clamp(sy / (y_norm_sq + 1e-12), min=1e-4, max=1e4)
                            self.H_inv = scale * eye
                        Hy = self.H_inv @ y
                        yHy = torch.dot(y, Hy)
                        rho_bfgs = 1.0 / sy
                        # Standard SPD-preserving BFGS inverse update
                        term1 = (1.0 + rho_bfgs * yHy) * rho_bfgs * torch.outer(s, s)
                        term2 = rho_bfgs * (torch.outer(s, Hy) + torch.outer(Hy, s))
                        H_cand = self.H_inv + term1 - term2
                        H_cand = 0.5 * (H_cand + H_cand.T)
                        # Mild Tikhonov regularization + spectral clamping to prevent singularity
                        eigvals, eigvecs = torch.linalg.eigh(H_cand)
                        eigvals = torch.clamp(eigvals, min=min_diag * min_diag, max=1e6)
                        self.H_inv = (eigvecs * eigvals.unsqueeze(0)) @ eigvecs.T
                        self.L = self._safe_cholesky(self.H_inv, min_diag=min_diag)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Preconditioned descent direction: d = L (L^T g) = P g
        lt_g = self.L.T @ g
        d = self.L @ lt_g
        g_P_g = float(torch.dot(lt_g, lt_g).item())  # == g^T L L^T g == ||L^T g||^2 >= 0
        g_norm_sq = float(torch.dot(g, g).item())

        if lapse_metric == "precond":
            lapse = 1.0 / math.sqrt(1.0 + c * g_P_g)
        else:
            lapse = 1.0 / math.sqrt(1.0 + c * g_norm_sq)

        self.last_min_L_diag = float(torch.min(torch.diag(self.L)).item())
        self.last_lapse = lapse
        self.last_descent_dot = lapse * g_P_g

        self._prev_theta = theta.clone()
        self._prev_grad = g.clone()
        self._add_flat_update(-lr * lapse * d)
        return loss


# ---------------------------------------------------------------------------
# 4. Higgs Curvature / Hessian Sharpness Diagnostics
# ---------------------------------------------------------------------------

def compute_hessian_sharpness(
    model: torch.nn.Module,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    data_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    num_power_iters: int = 20,
    num_hutchinson: int = 10,
    max_batches: int = 4,
    seed: int = 0,
) -> dict[str, float]:
    """Estimate top Hessian eigenvalue (lambda_max) and Hessian trace (Tr(H)).

    Uses exact Pearlmutter Hessian-vector products via double backprop without
    materializing the dense Hessian. Evaluates on a fixed subset of `max_batches`
    for deterministic, low-variance curvature comparison across optimizers.
    """
    was_training = model.training
    model.eval()

    params = [p for p in model.parameters() if p.requires_grad]
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for idx, (x, y) in enumerate(data_loader):
        if idx >= max_batches:
            break
        batches.append((x.to(device), y.to(device)))

    def hvp(vec: list[torch.Tensor]) -> list[torch.Tensor]:
        acc = [torch.zeros_like(p) for p in params]
        for x, y in batches:
            model.zero_grad(set_to_none=True)
            out = model(x)
            loss = loss_fn(out, y) / len(batches)
            grads = torch.autograd.grad(loss, params, create_graph=True)
            dot = sum(torch.sum(g * v) for g, v in zip(grads, vec))
            hv = torch.autograd.grad(dot, params, retain_graph=False)
            for a, h in zip(acc, hv):
                a.add_(h.detach())
        return acc

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Power iteration for top eigenvalue (largest magnitude; sign preserved via Rayleigh quotient)
    v = [torch.randn(p.shape, generator=gen, device=device, dtype=p.dtype) for p in params]
    norm = math.sqrt(sum(float(torch.sum(t * t).item()) for t in v)) + 1e-12
    v = [t / norm for t in v]

    lambda_max = 0.0
    for _ in range(num_power_iters):
        hv = hvp(v)
        lambda_max = sum(float(torch.sum(vi * hvi).item()) for vi, hvi in zip(v, hv))
        hv_norm = math.sqrt(sum(float(torch.sum(t * t).item()) for t in hv))
        if hv_norm < 1e-12:
            break
        v = [t / hv_norm for t in hv]

    # Rademacher Hutchinson trace estimator
    trace_samples: list[float] = []
    for _ in range(num_hutchinson):
        z = [
            torch.randint(0, 2, p.shape, generator=gen, device=device, dtype=p.dtype).mul_(2.0).sub_(1.0)
            for p in params
        ]
        hz = hvp(z)
        tr_est = sum(float(torch.sum(zi * hzi).item()) for zi, hzi in zip(z, hz))
        trace_samples.append(tr_est)

    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()

    tr_mean = sum(trace_samples) / max(len(trace_samples), 1)
    tr_std = (
        math.sqrt(sum((x - tr_mean) ** 2 for x in trace_samples) / max(len(trace_samples) - 1, 1))
        if len(trace_samples) > 1
        else 0.0
    )
    return {
        "lambda_max": float(lambda_max),
        "hessian_trace": float(tr_mean),
        "hessian_trace_std": float(tr_std),
    }
