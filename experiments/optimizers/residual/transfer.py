"""Paired FP64 test of the local transfer inequality on independently drawn inputs."""

import csv
import sys
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.residual import correction, tangent, unit

OUT = Path(__file__).resolve().parent / "results"


def scores(x, w):
    return (x @ w[:, :8].T + w[:, 8]).relu() @ w[:, 9:]


def trial(seed):
    torch.manual_seed(seed)
    teacher = torch.randn(12, 12, dtype=torch.double) * 0.4
    w = torch.randn_like(teacher) * 0.25
    x = torch.randn(64 + 1024 + 4096, 8, dtype=torch.double)
    y = scores(x, teacher).argmax(1)
    s = w.clone()
    s[:, 9:].neg_()

    def loss(theta, sl):
        return cross_entropy(scores(x[sl], theta), y[sl])

    def grad(sl):
        return torch.func.grad(lambda t: loss(t, sl))(w)

    def inner(a, b):
        return float((a * b).sum())

    a = slice(0, 64)
    c = slice(1088, None)
    g, z = grad(a), grad(c)
    axis = unit(s)
    h = unit(tangent(g, axis, torch.zeros_like(axis)))
    v = -0.002 * g / (g.abs() + 1e-8)
    oracle, r = correction(v, g, z, s, 0.15, "guide")
    oracle_gain = -inner(z, oracle)
    for n in (16, 64, 256, 1024):
        k = grad(slice(64, 64 + n))
        d, _ = correction(v, g, k, s, 0.15, "guide")
        margin = -inner(k, d)
        penalty = float((tangent(z - k, axis, h).norm(dim=1) * d.norm(dim=1)).sum())
        actual = -inner(z, d)
        regret = oracle_gain - actual
        limit = 0.30 * float(
            (tangent(z - k, axis, h).norm(dim=1) * r.norm(dim=1)).sum()
        )
        if regret < -1e-12 or regret > limit + 1e-12:
            raise ArithmeticError("Oracle bound failed")
        finite = float(loss(w + v, c) - loss(w + v + d, c))
        if (
            abs(inner(g, d)) > 1e-12
            or margin < -1e-12
            or actual < margin - penalty - 1e-12
        ):
            raise ArithmeticError("Transfer inequality failed")
        yield dict(
            seed=seed,
            size=n,
            primary_change=inner(g, d),
            reference_gain=margin,
            penalty=penalty,
            certificate=margin > penalty,
            heldout_gain=actual,
            oracle_gain=oracle_gain,
            regret=regret,
            regret_limit=limit,
            finite_gain=finite,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = [row for seed in range(100) for row in trial(seed)]
    OUT.mkdir(exist_ok=True)
    with (OUT / "transfer.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
