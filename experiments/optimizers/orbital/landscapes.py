"""Differentiable objectives, matched starts and coordinate changes."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp1_magnetic import rosenbrock_loss, saddle_ravine_loss

ORIGINAL = {
    "rosenbrock_2d": (2, 3000, 1e-4, 0.001),
    "rosenbrock_10d": (10, 3500, 1e-3, 0.0008),
    "saddle_ravine_10d": (10, 2000, 1e-4, 0.003),
}
EXTRA = {
    "mexican": 2,
    "himmelblau": 2,
    "rastrigin": 10,
    "ackley": 10,
    "styblinski": 10,
    "double": 2,
    "spiral": 2,
    "curved": 2,
    "flat": 50,
    "saddles": 500,
    "isotropic": 1000,
    "anisotropic": 2,
    "condition_10": 10,
    "condition_1000": 100,
    "condition_10000": 1000,
    "rotated": 10,
    "translated": 10,
    "rescaled": 10,
    "permuted": 10,
    "saddle2": 2,
}


def objective(name, seed):
    gen = torch.Generator().manual_seed(200 + seed)
    d = ORIGINAL[name][0] if name in ORIGINAL else EXTRA[name]
    noise = torch.randn(d, dtype=torch.float64, generator=gen)
    initial = noise * 0.15 + torch.tensor([-1.2, 1.0] * (d // 2), dtype=noise.dtype)
    if name.startswith("rosenbrock"):
        return initial, rosenbrock_loss
    if name.startswith("saddle_") or name == "saddle2":
        return noise * 1e-3, saddle_ravine_loss
    if name == "translated":
        return initial + 7.0, lambda x: rosenbrock_loss(x - 7.0)
    if name == "rotated":
        # Fixed Householder reflection followed by a sign flip, det = +1.
        axis = torch.arange(1, d + 1, dtype=noise.dtype)
        axis /= axis.norm()
        flip = torch.ones_like(axis)
        flip[0] = -1.0

        def reflect(x):
            return x - 2 * (axis @ x) * axis

        return reflect(initial) * flip, lambda x: rosenbrock_loss(reflect(x * flip))
    if name == "permuted":
        return initial.flip(0), lambda x: rosenbrock_loss(x.flip(0))
    if name == "rescaled":
        scales = torch.logspace(-0.5, 0.5, d, dtype=noise.dtype)
        return initial * scales, lambda x: rosenbrock_loss(x / scales)
    if name == "isotropic":
        return noise, lambda x: 0.5 * (x @ x)
    if name == "anisotropic" or name.startswith("condition"):
        k = 100 if name == "anisotropic" else int(name.split("_")[1])
        eig = torch.logspace(0, math.log10(k), d, dtype=noise.dtype)
        return initial, lambda x: 0.5 * (eig * x.square()).sum()
    if name == "saddles":
        eig = torch.linspace(-1, 1, d, dtype=noise.dtype)
        return noise * 1e-3, lambda x: 0.5 * (eig * x.square()).sum()
    if name == "mexican":
        return initial, lambda x: (x @ x - 1) ** 2
    if name == "himmelblau":
        return initial, lambda x: (x[0] ** 2 + x[1] - 11) ** 2 + (
            x[0] + x[1] ** 2 - 7
        ) ** 2
    if name == "rastrigin":
        return initial, lambda x: (
            x.square() + 10 - 10 * torch.cos(2 * math.pi * x)
        ).sum()
    if name == "ackley":
        return initial, lambda x: (
            -20 * torch.exp(-0.2 * x.norm() / math.sqrt(d))
            - torch.exp(torch.cos(2 * math.pi * x).mean())
            + 20
            + math.e
        )
    if name == "styblinski":
        return initial, lambda x: 0.5 * (x**4 - 16 * x**2 + 5 * x).sum()
    if name == "double":
        return initial, lambda x: (x[0] ** 2 - 1) ** 2 + x[1] ** 2
    if name == "flat":
        return initial, lambda x: x[::2].square().sum()
    if name == "curved":
        return initial, lambda x: 0.1 * x[0] ** 2 + 10 * (x[1] - x[0].sin()) ** 2
    if name == "spiral":

        def spiral(x):
            r = x.norm()
            return 0.1 * r**2 + 5 * (
                r - x[0] * torch.cos(4 * r) - x[1] * torch.sin(4 * r)
            )

        return initial, spiral
    raise KeyError(name)
