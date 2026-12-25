"""Directional derivatives of scores and per-example losses at initial network weights."""

import csv
import torch
import torchvision
from torch.func import functional_call, jvp
from torch.nn.functional import cross_entropy
from benchmark import ROOT, OUT, model_for
from src.symmetry import split, steer


def examples(task):
    if task == "fashion":
        ds = torchvision.datasets.FashionMNIST(ROOT / "data", train=True)
        return (ds.data[:32, None].double() / 255 - 0.286) / 0.353, ds.targets[:32]
    ds = torchvision.datasets.CIFAR10(ROOT / "data", train=True)
    x = torch.from_numpy(ds.data[:32]).permute(0, 3, 1, 2).double() / 255
    return (
        (x - x.new_tensor([0.4914, 0.4822, 0.4465])[:, None, None])
        / x.new_tensor([0.247, 0.2435, 0.2616])[:, None, None],
        torch.tensor(ds.targets[:32]),
    )


def measure(task, seed, x, y):
    torch.manual_seed(seed)
    net, a, b = model_for(task)
    net.double().eval()
    n = a.bias.numel()
    width = a.weight.numel() // n
    block = (a.weight, a.bias, b.weight)
    names = [
        next(name for name, p in net.named_parameters() if p is target)
        for target in block
    ]
    theta = torch.cat(
        [
            a.weight.reshape(n, width),
            a.bias[:, None],
            b.weight.transpose(0, 1).flatten(1),
        ],
        1,
    ).detach()

    def outputs(t):
        parts = (
            t[:, :width].reshape_as(a.weight),
            t[:, width],
            t[:, width + 1 :].reshape_as(b.weight.transpose(0, 1)).transpose(0, 1),
        )
        logits = functional_call(net, dict(zip(names, parts)), (x,))
        return logits.softmax(1), cross_entropy(logits, y, reduction="none")

    grad = torch.func.grad(lambda t: outputs(t)[1].mean())(theta)
    s = theta.clone()
    s[:, width + 1 :].neg_()
    v = -grad / (grad.abs() + 1e-8) - (0.01 if task == "cifar10" else 0.0001) * theta
    vertical, normal, r = split(v, s, grad)
    corrected, _ = steer(v, s, grad, 0.1)
    for name, direction in (
        ("gauge", s),
        ("vertical", vertical),
        ("normal", normal),
        ("residual", r),
        ("steering_change", corrected - (v - vertical)),
    ):
        unit = direction / direction.norm().clamp_min(1e-12)
        _, (dp, dl) = jvp(outputs, (theta,), (unit,))
        yield dict(
            task=task,
            seed=seed,
            mode=name,
            norm=float(direction.norm()),
            probability_rms=float(dp.square().mean().sqrt()),
            loss_slope=float(dl.mean()),
            individual_rms=float(dl.square().mean().sqrt()),
            positive=int((dl > 1e-12).sum()),
            negative=int((dl < -1e-12).sum()),
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        rows = []
        for task in ("fashion", "cifar10"):
            x, y = examples(task)
            for seed in range(9100, 9110):
                rows.extend(measure(task, seed, x, y))
    OUT.mkdir(exist_ok=True)
    with (OUT / "prediction.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
