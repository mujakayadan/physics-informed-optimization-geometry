"""FP64 finite-step diagnostics for an exact symmetry of a ReLU network."""

import csv
import sys
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.symmetry import split, steer

OUT = Path(__file__).resolve().parent / "results"


def logits(x, theta):
    return (x @ theta[:, :8].T + theta[:, 8]).relu() @ theta[:, 9:]


def probe(seed):
    torch.manual_seed(seed)
    x = torch.randn(128, 8, dtype=torch.double)
    labels = torch.randint(3, (128,))
    theta = torch.randn(12, 12, dtype=torch.double) * 0.25
    scale = torch.linspace(0.4, 2.0, 12, dtype=torch.double)[:, None]
    y = logits(x, theta)
    transformed = torch.cat((theta[:, :9] * scale, theta[:, 9:] / scale), 1)
    gauge_error = (logits(x, transformed) - y).abs().max().item()
    theta.requires_grad_()
    loss = cross_entropy(logits(x, theta), labels)
    (grad,) = torch.autograd.grad(loss, theta)
    theta = theta.detach()
    s = theta.clone()
    s[:, 9:].neg_()
    proposal = -grad / (grad.abs() + 1e-8)
    sym, normal, r = split(proposal, s, grad)
    corrected, _ = steer(proposal, s, grad, 0.1)
    # Compare equivalent functions after an independently recomputed first step.
    alt = transformed.requires_grad_()
    (other_grad,) = torch.autograd.grad(cross_entropy(logits(x, alt), labels), alt)
    other_s = alt.detach().clone()
    other_s[:, 9:].neg_()
    other_v = -other_grad / (other_grad.abs() + 1e-8)
    other_corrected, _ = steer(other_v, other_s, other_grad, 0.1)
    _, other_normal, other_r = split(other_v, other_s, other_grad)
    other_projected = other_normal + other_r
    for name, v in (
        ("adam", proposal),
        ("vertical", sym),
        ("normal", normal),
        ("residual", r),
        ("project", proposal - sym),
        ("steer", corrected),
    ):
        for step in (0.001, 0.01, 0.1):
            for c in (0.0, 1.0):
                alpha = step / (1 + c * float(v.square().sum())) ** 0.5
                out = logits(x, theta + alpha * v)
                change = float(cross_entropy(out, labels) - loss.detach())
                slope = float((grad * v).sum())
                alt_direction = {
                    "adam": other_v,
                    "project": other_projected,
                    "steer": other_corrected,
                }.get(name)
                discrepancy = None
                if alt_direction is not None and c == 0:
                    alt_out = logits(x, alt.detach() + step * alt_direction)
                    discrepancy = float((alt_out - out).square().mean().sqrt())
                yield dict(
                    rescaled_logit_gap=discrepancy,
                    seed=seed,
                    mode=name,
                    step=step,
                    lapse_c=c,
                    actual_step=alpha,
                    gauge_error=gauge_error,
                    slope=slope,
                    loss_change=change,
                    remainder=change - alpha * slope,
                    logit_rms=float((out - y).square().mean().sqrt()),
                )


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = [r for i in range(100) for r in probe(i)]
    OUT.mkdir(exist_ok=True)
    with (OUT / "probe.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
