"""Cross-minibatch residual intervention on a homogeneous interface."""

import torch
from torch import Tensor
from .symmetry import dot, unit


def tangent(x: Tensor, s: Tensor, h: Tensor) -> Tensor:
    """Second projection stabilizes nearly collinear vectors."""
    for _ in range(2):
        x = x - dot(x, s) * s
        x = x - dot(x, h) * h
    return x


def norm(x: Tensor) -> Tensor:
    return torch.linalg.vector_norm(x, dim=1, keepdim=True)


def correction(
    v: Tensor, g: Tensor, k: Tensor, gauge: Tensor, blend: float, mode: str
) -> tuple[Tensor, Tensor]:
    """Per-row correction and original residual. Keep the AdamW gauge component."""
    if not 0 <= blend <= 1 or mode not in ("guide", "mirror", "shrink"):
        raise ValueError("Invalid residual intervention")
    s = unit(gauge)
    h = unit(tangent(g, s, torch.zeros_like(s)))
    r = tangent(v, s, h)
    p = tangent(k, s, h)
    size = norm(r)
    target = -size * unit(p)
    valid = (norm(p) > 1e-6 * norm(k) + 1e-12) & (size > 1e-12)
    u = torch.where(valid, r + blend * (target - r), r)
    if mode == "mirror":
        # Reverse only the perpendicular turn. Keep residual norm and turn size.
        axis = unit(r)
        u = 2 * dot(u, axis) * axis - u
    elif mode == "shrink":
        u = norm(u) * unit(r)
    return torch.where(valid, u - r, 0.0), r


class Interface:
    """Pack disjoint input affine rows, biases and outgoing weight slices."""

    def __init__(self, incoming, outgoing):
        self.params = (incoming.weight, incoming.bias, outgoing.weight)
        a, b, c = self.params
        if (
            b is None
            or b.numel() != a.size(0)
            or c.size(1) != len(b)
            or getattr(outgoing, "groups", 1) != 1
        ):
            raise ValueError("Expected a single homogeneous path per channel")
        self.width = a.numel() // len(b)

    def pack(self, parts=None):
        a, b, c = self.params if parts is None else parts
        return torch.cat(
            [a.reshape(len(b), -1), b[:, None], c.transpose(0, 1).flatten(1)], 1
        )

    def gauge(self, x):
        s = x.clone()
        s[:, self.width + 1 :].neg_()
        return s

    @torch.no_grad()
    def put(self, x):
        a, b, c = self.params
        a.copy_(x[:, : self.width].reshape_as(a))
        b.copy_(x[:, self.width])
        c.transpose(0, 1).copy_(x[:, self.width + 1 :].reshape_as(c.transpose(0, 1)))
