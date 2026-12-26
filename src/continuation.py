"""Finite-horizon counterfactual scoring for deterministic classifiers without dropout."""

from copy import deepcopy
from collections.abc import Sequence
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .residual import Interface

Batch = tuple[Tensor, Tensor]


def accept(gain: float) -> bool:
    if not math.isfinite(gain):
        raise ArithmeticError("Nonfinite continuation estimate")
    return gain > 0


def advance(model: nn.Module, opt: torch.optim.Optimizer, batch: Batch) -> None:
    model.train()
    opt.zero_grad(set_to_none=True)
    x, y = batch
    with torch.amp.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()


@torch.no_grad()
def score(model: nn.Module, batch: Batch) -> float:
    model.eval()
    x, y = batch
    return float(F.cross_entropy(model(x), y))


def forecast(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    block: Interface,
    candidate: Tensor,
    future: Sequence[Batch],
    judge: Batch,
    horizon: int,
) -> tuple[dict[int, float], list]:
    """Return training-only gains and independent branch states at horizon."""
    if not 0 <= horizon <= len(future):
        raise ValueError("Invalid horizon")
    branches = []
    for guided in (False, True):
        net, optimizer, interface = deepcopy((model, opt, block))
        if guided:
            interface.put(candidate)
        branches.append((net, optimizer))
    gains = {}
    for lag in range(horizon + 1):
        if lag:
            for net, optimizer in branches:
                advance(net, optimizer, future[lag - 1])
        if lag in (0, horizon):
            gains[lag] = score(branches[0][0], judge) - score(branches[1][0], judge)
    return gains, branches
