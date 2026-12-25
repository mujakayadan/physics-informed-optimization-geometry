"""Opposite magnetic turns and a conservative two-horizon decision."""

import math
from copy import deepcopy

import torch
from torch import Tensor
from torch.nn.functional import pad

from .continuation import advance, score
from .residual import norm, tangent
from .symmetry import unit, dot


@torch.no_grad()
def turns(
    v: Tensor, g: Tensor, k: Tensor, gauge: Tensor, cap: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the two displacement corrections and the per-row lapse."""
    if not math.isfinite(cap) or cap < 0:
        raise ValueError("Invalid Cayley cap")
    s = unit(gauge)
    h = unit(tangent(g, s, torch.zeros_like(g)))
    r = tangent(v, s, h)
    a = unit(r)
    n = r.size(1) // 2 * 2
    pairs = r[:, :n].reshape(len(r), n // 2, 2)
    skew = pad(
        torch.stack((-pairs[:, :, 1], pairs[:, :, 0]), dim=2).flatten(1),
        (0, r.size(1) - n),
    )
    w = tangent(skew, s, h)
    w = w - dot(w, a) * a
    lapse = torch.rsqrt(1 + (norm(k) / norm(g).clamp_min(1e-12)).square())
    valid = (norm(g) > 1e-12) & (norm(w) > 1e-5 * norm(r) + 1e-12) & (norm(r) > 1e-12)
    t = torch.where(valid, cap * lapse, 0.0)
    b = 2 * t / (1 + t.square())
    shift = -t * b * r
    swing = b * norm(r) * unit(w)
    return shift + swing, shift - swing, lapse


def select(*gains: tuple[float, float]) -> int:
    """Indices 0, 1 and 2 mean baseline, positive turn and negative turn."""
    if not gains or any(
        len(row) != 2 or not all(map(math.isfinite, row)) for row in gains
    ):
        raise ValueError("Expected finite pairs of gains")
    scores = [0.0, min(row[0] for row in gains), min(row[1] for row in gains)]
    return max(range(3), key=scores.__getitem__)


def fork(model, opt, block, candidates):
    branches = []
    for params in candidates:
        net, optimizer, interface = deepcopy((model, opt, block))
        interface.put(params)
        branches.append((net, optimizer))
    return branches


def roll(branches, batches):
    for batch in batches:
        for net, optimizer in branches:
            advance(net, optimizer, batch)


def compare(branches, batch) -> tuple[float, float]:
    base, plus, minus = (score(net, batch) for net, _ in branches)
    return base - plus, base - minus
