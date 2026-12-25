"""Per-channel positive scaling symmetry and residual-plane steering for AdamW."""

import math
import torch
from torch import Tensor, nn


def dot(x: Tensor, y: Tensor) -> Tensor:
    return (x * y).sum(dim=1, keepdim=True)


def unit(x: Tensor) -> Tensor:
    norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    return torch.where(norm > 1e-12, x / norm.clamp_min(1e-12), 0.0)


def reject(x: Tensor, axis: Tensor) -> Tensor:
    return x - dot(x, axis) * axis


def split(v: Tensor, gauge: Tensor, grad: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Rows are disjoint blocks. A signed gradient projection can point uphill."""
    s = unit(gauge)
    h = unit(reject(grad, s))
    symmetry = dot(v, s) * s
    normal = dot(v, h) * h
    return symmetry, normal, v - symmetry - normal


def steer(
    v: Tensor, gauge: Tensor, grad: Tensor, angle: float, remove: bool = True
) -> tuple[Tensor, Tensor]:
    """Cayley-equivalent rotation in the horizontal level-set tangent space."""
    sym, normal, r = split(v, gauge, grad)
    if angle:
        n = r.size(1) // 2 * 2
        pairs = r[:, :n].reshape(r.size(0), -1, 2)
        skew = torch.stack((-pairs[:, :, 1], pairs[:, :, 0]), dim=-1).flatten(1)
        if n < r.size(1):
            skew = torch.nn.functional.pad(skew, (0, 1))
        _, _, candidate = split(skew, gauge, grad)
        axis = reject(candidate, unit(r))
        size = torch.linalg.vector_norm(r, dim=1, keepdim=True)
        valid = (
            torch.linalg.vector_norm(axis, dim=1, keepdim=True) > 1e-5 * size + 1e-12
        )
        rotated = math.cos(angle) * r + math.sin(angle) * size * unit(axis)
        delta = torch.where(valid, rotated - r, 0.0)
    else:
        delta = torch.zeros_like(r)
    out = v + delta - sym if remove else v + delta
    stats = torch.stack(
        [dot(z, z).sum() for z in (v, sym, normal, r, delta, grad)]
        + [dot(grad, out - v).sum(), dot(grad, v).sum()]
    )
    return out, stats


class SymmetryAdamW(torch.optim.AdamW):
    """Correct the full AdamW displacement of a disjoint, homogeneous interface.

    Incoming affine weight rows and bias must feed only a positive-homogeneous
    activation and the outgoing linear/conv input channels. Use dense FP32 or FP64.
    """

    def __init__(
        self,
        params,
        *,
        incoming: nn.Module,
        outgoing: nn.Module,
        angle: float,
        remove: bool,
        total_steps: int,
        **kwargs,
    ):
        super().__init__(params, **kwargs)
        self.block = (incoming.weight, incoming.bias, outgoing.weight)
        if total_steps < 2 or not math.isfinite(angle):
            raise ValueError("Invalid schedule")
        if len(self.param_groups) != 1 or any(
            p is None
            or p.dtype not in (torch.float32, torch.float64)
            or not any(p is q for q in self.param_groups[0]["params"])
            for p in self.block
        ):
            raise ValueError("One dense group including the affine bias is required")
        a, b, c = self.block
        if (
            a.size(0) != b.numel()
            or c.size(1) != b.numel()
            or getattr(outgoing, "groups", 1) != 1
        ):
            raise ValueError("Expected one outgoing slice per hidden channel")
        self.param_groups[0].update(
            angle=angle, remove=remove, horizon=total_steps, index=0
        )
        self.stats = a.new_zeros(8)

    def pack(self, gradients=False):
        a, b, c = (p.grad if gradients else p for p in self.block)
        return torch.cat(
            (a.reshape(len(b), -1), b[:, None], c.transpose(0, 1).flatten(1)), 1
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if any(p.grad is None or p.grad.is_sparse for p in self.block):
            raise ValueError("Missing or sparse interface gradient")
        a, b, c = self.block
        width = a.numel() // len(b)
        x = self.pack()
        s = x.clone()
        s[:, width + 1 :].neg_()
        g = self.pack(True)
        super().step()
        group = self.param_groups[0]
        t = min(1.0, group["index"] / (group["horizon"] - 1))
        angle = group["angle"] * (1 + math.cos(math.pi * t)) / 2
        v, stats = steer(self.pack() - x, s, g, angle, group["remove"])
        y = x + v
        a.copy_(y[:, :width].reshape_as(a))
        b.copy_(y[:, width])
        c.transpose(0, 1).copy_(y[:, width + 1 :].reshape_as(c.transpose(0, 1)))
        self.stats.add_(stats)
        group["index"] += 1
        return loss
