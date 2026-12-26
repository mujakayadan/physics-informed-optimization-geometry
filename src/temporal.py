"""Temporal agreement in the current gauge and minibatch tangent space."""

import torch
from torch import Tensor
from .residual import tangent, norm
from .symmetry import dot, unit


@torch.no_grad()
def temporal_step(
    v: Tensor,
    g: Tensor,
    k: Tensor,
    gauge: Tensor,
    history: Tensor,
    cap: float,
    decay: float,
    replay: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return change, residual and coefficient per channel. Advance history in place.

    Replay supplies coefficients from a separate training-only schedule control.
    """
    if not 0 <= cap <= 1 or not 0 <= decay < 1:
        raise ValueError("Invalid cap or decay")
    s = unit(gauge)
    h = unit(tangent(g, s, torch.zeros_like(s)))
    p = tangent(k, s, h)
    r = tangent(v, s, h)
    prior = tangent(history, s, h)
    agreement = dot(unit(p), unit(prior)).clamp(0, 1)
    alpha = cap * agreement if replay is None else replay.clamp(0, 1)
    size = norm(r)
    valid = (norm(p) > 1e-6 * norm(k) + 1e-12) & (size > 1e-12)
    alpha = torch.where(valid, alpha, 0.0)
    delta = alpha * (-size * unit(p) - r)
    history.lerp_(k, 1 - decay)
    return delta, r, alpha
