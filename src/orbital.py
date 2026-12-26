"""Center-relative controls for dense, real-valued PyTorch optimizers.

A block is one tensor or a list of tensors in a parameter group. Only reduced
scalars are stacked, so even group-wide geometry needs no flat model copy.
See paper/orbital/algorithms.md for the definitions of units and budgets.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.optim import Optimizer

Params = Iterable[Tensor] | Iterable[dict[str, Any]]
Closure = Callable[[], Tensor]
Options = dict[str, Any]
Block = list[Tensor]


def _norm(xs: Block) -> Tensor:
    if len(xs) == 1:
        return torch.linalg.vector_norm(xs[0])
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(x) for x in xs]))


def _dot(xs: Block, ys: Block) -> Tensor:
    terms = [(x * y).sum() for x, y in zip(xs, ys, strict=True)]
    return terms[0] if len(terms) == 1 else torch.stack(terms).sum()


@dataclass
class _Plane:
    radius: Tensor
    axis: Block
    radial_speed: Tensor
    tangent: Block

    @classmethod
    def from_vectors(cls, r: Block, v: Block, eps: float) -> _Plane:
        radius = _norm(r)
        inv = torch.where(radius > eps, radius.clamp_min(eps).reciprocal(), 0.0)
        axis = [x * inv for x in r]
        speed = _dot(axis, v)
        tangent = [u - speed * e for e, u in zip(axis, v, strict=True)]
        return cls(radius, axis, speed, tangent)

    def rotate(self, v: Block, alpha: float | Tensor, eps: float) -> Block:
        # Remove the residual projection before normalizing a nearly collinear tangent.
        leakage = _dot(self.axis, self.tangent)
        tangent = [t - leakage * e for t, e in zip(self.tangent, self.axis, strict=True)]
        speed = _norm(tangent)
        valid = (self.radius > eps) & (speed > eps + 8 * torch.finfo(speed.dtype).eps * _norm(v))
        c = (1 - alpha * alpha) / (1 + alpha * alpha)
        s = 2 * alpha / (1 + alpha * alpha)
        radial = c * self.radial_speed - s * speed
        gain = c + s * self.radial_speed / speed.clamp_min(eps)
        return [
            torch.where(valid, radial * e + gain * t, u)
            for e, t, u in zip(self.axis, tangent, v, strict=True)
        ]


def _vectors(r: Tensor, v: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    if r.shape != v.shape or r.device != v.device or r.dtype != v.dtype:
        raise ValueError("radius and velocity must have the same shape, dtype and device")
    if not r.is_floating_point() or not math.isfinite(eps) or eps <= 0:
        raise ValueError("expected real floating-point vectors and a positive finite epsilon")
    if r.dtype in (torch.float16, torch.bfloat16):
        return r.float(), v.float()
    return r, v


def decompose(r: Tensor, v: Tensor, eps: float = 1e-12) -> tuple[Tensor, Tensor]:
    """Return radial and tangential components. At zero radius return (0, v)."""
    r, v = _vectors(r, v, eps)
    plane = _Plane.from_vectors([r], [v], eps)
    return plane.radial_speed * plane.axis[0], plane.tangent[0]


def angular_momentum(r: Tensor, v: Tensor, eps: float = 1e-12) -> Tensor:
    """Compute the bivector magnitude without subtracting nearly equal squares."""
    r, v = _vectors(r, v, eps)
    plane = _Plane.from_vectors([r], [v], eps)
    return torch.where(plane.radius > eps, plane.radius * _norm(plane.tangent), 0.0)


def orbital_cayley(r: Tensor, v: Tensor, alpha: float, eps: float = 1e-12) -> Tensor:
    """Rotate v in span(r,v) by 2 atan(alpha), skipping degenerate planes."""
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    r, v = _vectors(r, v, eps)
    return _Plane.from_vectors([r], [v], eps).rotate([v], alpha, eps)[0]


def schedule_factor(schedule: str, step: int, total_steps: int) -> float:
    """Time envelope, with zero-based endpoints at 0 and total_steps - 1."""
    if schedule in {"constant", "gradient", "curvature"}:
        return 1.0
    if total_steps < 2:
        raise ValueError("time-dependent schedules require at least two steps")
    progress = min(max(0, step) / (total_steps - 1), 1.0)
    if schedule == "linear":
        return 1 - progress
    if schedule == "cosine":
        return 0.5 * (1 + math.cos(math.pi * progress))
    if schedule == "exponential":
        return math.expm1(5 * (1 - progress)) / math.expm1(5)
    raise ValueError(f"invalid schedule {schedule!r}")


_CHOICES = {
    "mode": {"angular", "scale", "cayley", "random", "radial", "tangential",
             "matched", "equal_norm", "track"},
    "target": {"decay", "adaptive", "fixed"},
    "center": {"ema", "origin", "initial", "polyak", "best", "quadratic", "diagonal", "oracle"},
    "grouping": {"group", "tensor"},
    "placement": {"pre", "post", "metric"},
    "units": {"normalized", "displacement"},
    "schedule": {"constant", "linear", "cosine", "exponential", "gradient", "curvature"},
}


def _validate(group: Options) -> None:
    for key, allowed in _CHOICES.items():
        if key in group and group[key] not in allowed:
            raise ValueError(f"invalid {key}={group[key]!r}, expected one of {sorted(allowed)}")
    for key in ("lr", "weight_decay", "radial_gain", "tangential_gain"):
        if not math.isfinite(group[key]) or group[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    for key in ("strength", "rho", "momentum"):
        if key in group and not 0 <= group[key] <= 1:
            raise ValueError(f"{key} must be in [0,1]")
    if not 0 <= group["ema"] < 1:
        raise ValueError("ema must be in [0,1)")
    if not math.isfinite(group["max_gain"]) or group["max_gain"] < 1:
        raise ValueError("max_gain must be finite and at least 1")
    if "betas" in group and (len(group["betas"]) != 2 or not all(0 <= b < 1 for b in group["betas"])):
        raise ValueError("Adam coefficients must be in [0,1)")
    for key in ("geom_eps", "eps"):
        if key in group and not 0 < group[key] < math.inf:
            raise ValueError(f"{key} must be finite and positive")
    if not isinstance(group["total_steps"], int) or group["total_steps"] < 0:
        raise ValueError("total_steps must be a nonnegative integer")
    schedule_factor(group["schedule"], 0, group["total_steps"])
    params = group["params"]
    if any(not p.is_floating_point() for p in params):
        raise ValueError("only real floating-point parameters are supported")
    if group["grouping"] == "group" and len({(p.device, p.dtype) for p in params}) > 1:
        raise ValueError("group geometry requires one device and dtype per group")
    if group["center"] == "oracle":
        center = group["oracle_center"]
        if len(params) != 1 or not isinstance(center, Tensor) or center.shape != params[0].shape:
            raise ValueError("oracle_center requires one identically shaped parameter per group")


def _position(p: Tensor, state: Options) -> Tensor:
    if p.dtype not in (torch.float16, torch.bfloat16):
        return p
    if "master" not in state:
        state["master"] = p.detach().float().clone()
    return state["master"]


def _secant(x: Tensor, grad: Tensor, state: Options, group: Options) -> Tensor:
    """Positive secant center with a one-radius trust region per tensor."""
    eps = group["geom_eps"]
    if "last_x" not in state:
        state["last_x"], state["last_g"] = x.clone(), grad.clone()
        return x.clone()
    dx, dg = x - state["last_x"], grad - state["last_g"]
    state["last_x"].copy_(x)
    state["last_g"].copy_(grad)
    if group["center"] == "quadratic":
        curvature = (dx * dg).sum() / dx.square().sum().clamp_min(eps**2)
    else:
        curvature = dx * dg / dx.square().clamp_min(eps**2)
    delta = torch.where(curvature > eps, grad / curvature.clamp_min(eps), 0.0)
    trust = torch.linalg.vector_norm(x).clamp_min(1.0)
    delta.mul_((trust / torch.linalg.vector_norm(delta).clamp_min(eps)).clamp_max(1.0))
    return x - delta


def _radius(x: Tensor, grad: Tensor, state: Options, group: Options, loss: Tensor | None) -> Tensor:
    kind = group["center"]
    if kind == "origin":
        return x
    if kind == "oracle":
        if "center" not in state:
            state["center"] = group["oracle_center"].detach().to(x).clone()
    elif kind in {"quadratic", "diagonal"}:
        state["center"] = _secant(x, grad, state, group)
    elif kind == "best":
        if loss is None or loss.numel() != 1:
            raise ValueError("center='best' needs a scalar training loss via step(loss=...) or closure")
        value = loss.detach().to(x).reshape(())
        if "best_loss" not in state:
            state["best_loss"] = torch.full_like(value, math.inf)
            state["center"] = x.clone()
        state["center"] = torch.where(value < state["best_loss"], x, state["center"])
        state["best_loss"] = torch.minimum(value, state["best_loss"])
    elif "center" not in state:
        state["center"] = x.clone()
    return x - state["center"]


def _advance_center(x: Tensor, state: Options, group: Options) -> None:
    if group["center"] == "ema":
        state["center"].lerp_(x, 1 - group["ema"])
    elif group["center"] == "polyak":
        state["center"].lerp_(x, 1 / (1 + state["step"]))


@dataclass
class _Proposal:
    param: Tensor
    x: Tensor
    grad: Tensor
    state: Options
    radius: Tensor
    direction: Tensor
    divisor: Tensor | None
    factor: float


def _adapt_strength(
    proposals: list[_Proposal], group: Options, state: Options, strength: float,
) -> float | Tensor:
    kind = group["schedule"]
    if kind not in {"gradient", "curvature"}:
        return strength
    if kind == "gradient":
        signal = _norm([p.grad for p in proposals])
    else:
        dx, dg = [], []
        for p in proposals:
            memory = p.state
            if "probe_x" in memory:
                dx.append(p.x - memory["probe_x"])
                dg.append(p.grad - memory["probe_g"])
            else:
                dx.append(torch.zeros_like(p.x))
                dg.append(torch.zeros_like(p.grad))
            memory["probe_x"], memory["probe_g"] = p.x.clone(), p.grad.clone()
        signal = _norm(dg) / _norm(dx).clamp_min(group["geom_eps"])
    if "signal_ema" not in state:
        state["signal_ema"] = signal.clone()
    average = state["signal_ema"].lerp_(signal, 1 - group["ema"])
    return strength * (signal / (average + signal).clamp_min(group["geom_eps"]))


def _angular_gain(
    plane: _Plane, v: Block, state: Options, group: Options, strength: float | Tensor,
) -> Tensor:
    eps = group["geom_eps"]
    speed = _norm(plane.tangent)
    raw = plane.radius * speed
    valid = (plane.radius > eps) & (speed > eps + 8 * torch.finfo(speed.dtype).eps * _norm(v))
    previous = state.get("budget")
    if previous is None:
        previous = torch.zeros_like(raw)
    target = previous
    if group["target"] == "decay":
        target = previous * group["rho"]
    elif group["target"] == "adaptive":
        target = torch.lerp(raw, previous, group["rho"])
    target = torch.where(previous > 0, target, raw)
    ratio = (target / raw.clamp_min(torch.finfo(raw.dtype).tiny)).clamp_max(group["max_gain"])
    gain = torch.where(valid, 1 + strength * (ratio - 1), 1.0)
    realized = raw * gain
    state["budget"] = torch.where(valid, target if group["target"] == "fixed" else realized, previous)
    return gain


def _control(
    proposals: list[_Proposal], group: Options, state: Options, strength: float,
) -> Block:
    directions = [p.direction for p in proposals]
    if sum(u.numel() for u in directions) < 2:
        return directions
    amount = _adapt_strength(proposals, group, state, strength)
    plane = _Plane.from_vectors([p.radius for p in proposals], directions, group["geom_eps"])
    mode = group["mode"]
    if mode in {"cayley", "random"}:
        return plane.rotate(directions, amount, group["geom_eps"])

    active = plane.radius > group["geom_eps"]
    if mode in {"scale", "radial", "tangential"}:
        a, b = {
            "scale": (group["radial_gain"], group["tangential_gain"]),
            "radial": (1.0, 0.0),
            "tangential": (0.0, 1.0),
        }[mode]
        radial = 1 + amount * (a - 1)
        tangent = 1 + amount * (b - 1)
        return [
            torch.where(active, (radial * plane.radial_speed) * e + tangent * t, u)
            for e, t, u in zip(plane.axis, plane.tangent, directions, strict=True)
        ]

    gain = _angular_gain(plane, directions, state, group, amount)
    adjustment = gain - 1
    radial_change = amount * (group["radial_gain"] - 1) * plane.radial_speed
    corrected = [u + adjustment * t for u, t in zip(directions, plane.tangent, strict=True)]
    if group["radial_gain"] != 1:
        for u, e in zip(corrected, plane.axis, strict=True):
            u.add_(radial_change * e)
    if mode in {"matched", "equal_norm"}:
        # Compare the same angular proposal with either just its length or just its direction.
        source, reference = (directions, corrected) if mode == "matched" else (corrected, directions)
        length = _norm(source)
        ratio = _norm(reference) / length.clamp_min(group["geom_eps"])
        return [torch.where(length > group["geom_eps"], u * ratio, v)
                for u, v in zip(source, reference, strict=True)]
    return corrected


def _moments(grad: Tensor, state: Options, group: Options) -> tuple[Tensor, Tensor, float]:
    if "exp_avg" not in state:
        state["exp_avg"] = torch.zeros_like(grad)
        state["exp_avg_sq"] = torch.zeros_like(grad)
    m, s = state["exp_avg"], state["exp_avg_sq"]
    b1, b2 = group["betas"]
    m.lerp_(grad, 1 - b1)
    s.mul_(b2).addcmul_(grad, grad, value=1 - b2)
    step = state["step"]
    denom = (s.sqrt() / math.sqrt(1 - b2**step)).add_(group["eps"])
    return m, denom, 1 - b1**step


def _propose(
    p: Tensor, state: Options, group: Options, strength: float,
    loss: Tensor | None, index: int,
) -> _Proposal | None:
    x = _position(p, state)
    grad = p.grad.to(x)
    state["step"] = state.get("step", 0) + 1
    lr = group["lr"]
    decay = 1 - lr * group["weight_decay"]
    bypass = strength == 0 or group["mode"] == "track"
    radius = _radius(x, grad, state, group, loss)
    divisor = None
    factor = 1.0
    if "betas" in group:
        m, denom, correction = _moments(grad, state, group)
        if bypass:
            x.mul_(decay).addcdiv_(m, denom, value=-lr / correction)
        else:
            displacement = group["units"] == "displacement"
            factor = 1.0 if displacement else lr
            direction = m * (-(lr if displacement else 1.0) / correction)
            if group["placement"] == "pre":
                divisor = denom
            elif group["placement"] == "metric":
                divisor = denom.sqrt_()
                direction.div_(divisor)
                radius = radius * divisor
            else:
                direction.div_(denom)
    else:
        if "velocity" not in state:
            state["velocity"] = torch.zeros_like(x)
        direction = state["velocity"].mul_(group["momentum"]).add_(grad, alpha=-lr)
        if bypass:
            x.mul_(decay).add_(direction)
    if bypass:
        _advance_center(x, state, group)
        if x is not p:
            p.copy_(x)
        return None
    if group["mode"] == "random":
        if "axis" not in state:
            generator = torch.Generator(device=x.device).manual_seed(group["seed"] + index)
            state["axis"] = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        radius = state["axis"]
    return _Proposal(p, x, grad, state, radius, direction, divisor, factor)


def _commit(proposal: _Proposal, update: Tensor, group: Options) -> None:
    if proposal.divisor is not None:
        update = update / proposal.divisor
    if "betas" not in group:
        proposal.state["velocity"].copy_(update)
    x = proposal.x
    x.mul_(1 - group["lr"] * group["weight_decay"]).add_(update, alpha=proposal.factor)
    _advance_center(x, proposal.state, group)
    if x is not proposal.param:
        proposal.param.copy_(x)


class _Optimizer(Optimizer):
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore FP32 master weights and statistics without rounding through FP16."""
        super().load_state_dict(state_dict)
        for saved, group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            for key, p in zip(saved["params"], group["params"], strict=True):
                if p.dtype in (torch.float16, torch.bfloat16):
                    for name, value in state_dict["state"].get(key, {}).items():
                        if isinstance(value, Tensor):
                            self.state[p][name] = value.to(device=p.device, dtype=torch.float32, copy=True)


def _check_gradients(group: Options) -> None:
    for p in group["params"]:
        if p.grad is None:
            continue
        if p.grad.layout != torch.strided:
            raise RuntimeError("orbital optimizers require dense gradients")
        if group["check_finite"] and not torch.isfinite(p.grad).all():
            raise FloatingPointError("nonfinite orbital gradient")


class _Orbital(_Optimizer):
    def __init__(
        self, params: Params, base: Options, *, strength: float = 0.25,
        center: str = "ema", ema: float = 0.95, mode: str = "angular",
        schedule: str = "constant", total_steps: int = 0, rho: float = 0.99,
        target: str = "decay", max_gain: float = 2.0, radial_gain: float = 1.0,
        tangential_gain: float = 1.1, grouping: str = "tensor", geom_eps: float = 1e-12,
        oracle_center: Tensor | None = None, seed: int = 0, check_finite: bool = False,
    ) -> None:
        defaults = dict(
            **base, strength=strength, center=center, ema=ema, mode=mode,
            schedule=schedule, total_steps=total_steps, rho=rho, target=target,
            max_gain=max_gain, radial_gain=radial_gain, tangential_gain=tangential_gain,
            grouping=grouping, geom_eps=geom_eps, oracle_center=oracle_center,
            seed=seed, check_finite=check_finite, iterations=0,
        )
        super().__init__(params, defaults)

    def add_param_group(self, param_group: Options) -> None:
        super().add_param_group(param_group)
        try:
            _validate(self.param_groups[-1])
        except ValueError:
            self.param_groups.pop()
            raise

    @torch.no_grad()
    def step(self, closure: Closure | None = None, *, loss: Tensor | None = None) -> Tensor | None:
        """Pass a scalar training loss or a closure when using the best center."""
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            _check_gradients(group)
            if group["center"] == "best" and (loss is None or loss.numel() != 1):
                raise ValueError("center='best' needs a scalar training loss via step(loss=...) or closure")
        offset = 0
        for group in self.param_groups:
            strength = group["strength"] * schedule_factor(
                group["schedule"], group["iterations"], group["total_steps"],
            )
            group["iterations"] += 1
            block = []
            for i, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                proposal = _propose(p, self.state[p], group, strength, loss, offset + i)
                if proposal is None:
                    continue
                if group["grouping"] == "tensor":
                    update = _control([proposal], group, proposal.state, strength)[0]
                    _commit(proposal, update, group)
                else:
                    block.append(proposal)
            offset += len(group["params"])
            if block:
                state = self.state[group["params"][0]]
                for proposal, update in zip(block, _control(block, group, state, strength), strict=True):
                    _commit(proposal, update, group)
            if group["check_finite"] and any(
                not torch.isfinite(p).all() for p in group["params"] if p.grad is not None
            ):
                raise FloatingPointError("nonfinite orbital parameter after update")
        return loss


class OrbitalAdamW(_Orbital):
    """Bias-corrected AdamW with center-relative control and decoupled decay."""

    def __init__(
        self, params: Params, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8, weight_decay: float = 1e-2, *, placement: str = "post",
        units: str = "normalized", **options: Any,
    ) -> None:
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                     placement=placement, units=units), **options)


class OrbitalSGD(_Orbital):
    """Heavy-ball in displacement units with independent radial and tangential gains."""

    def __init__(
        self, params: Params, lr: float = 1e-2, momentum: float = 0.9,
        weight_decay: float = 0.0, *, mode: str = "scale", **options: Any,
    ) -> None:
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay),
                         mode=mode, **options)


class AngularMomentumSGD(OrbitalSGD):
    """Heavy-ball with bounded, blended angular-magnitude regulation."""

    def __init__(self, params: Params, *, mode: str = "angular", **options: Any) -> None:
        super().__init__(params, mode=mode, **options)


class OrbitalCayley(OrbitalSGD):
    """Heavy-ball with radial-plane Cayley rotation after each kick."""

    def __init__(self, params: Params, *, mode: str = "cayley", **options: Any) -> None:
        super().__init__(params, mode=mode, **options)


class SymplecticOrbital(_Optimizer):
    """Velocity Verlet with symmetric scalar damping and two gradient evaluations.

    lr is the physical step h. A deterministic closure must clear gradients,
    re-evaluate the objective and call backward each time. Initial velocity is
    zero unless supplied in the corresponding optimizer state as 'velocity'.
    """

    def __init__(
        self, params: Params, lr: float = 1e-2, momentum: float = 1.0, *,
        check_finite: bool = False,
    ) -> None:
        super().__init__(params, dict(lr=lr, momentum=momentum, check_finite=check_finite))
        for group in self.param_groups:
            if not 0 <= group["lr"] < math.inf or not 0 <= group["momentum"] <= 1:
                raise ValueError("expected a finite nonnegative step and damping in [0,1]")
            if any(not p.is_floating_point() for p in group["params"]):
                raise ValueError("only real floating-point parameters are supported")

    @torch.no_grad()
    def step(self, closure: Closure) -> Tensor:
        with torch.enable_grad():
            loss = closure()
        for group in self.param_groups:
            _check_gradients(group)
            h, damping = group["lr"], math.sqrt(group["momentum"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                x = _position(p, state)
                if "velocity" not in state:
                    state["velocity"] = torch.zeros_like(x)
                v = state["velocity"]
                v.mul_(damping).add_(p.grad, alpha=-0.5 * h)
                x.add_(v, alpha=h)
                if x is not p:
                    p.copy_(x)
        with torch.enable_grad():
            closure()
        for group in self.param_groups:
            _check_gradients(group)
            h, damping = group["lr"], math.sqrt(group["momentum"])
            for p in group["params"]:
                if p.grad is not None:
                    self.state[p]["velocity"].add_(p.grad, alpha=-0.5 * h).mul_(damping)
        return loss

