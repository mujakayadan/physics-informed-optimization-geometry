"""Branch at one correction and follow both states under identical AdamW batches."""

import copy
import math
import os
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F
from benchmark_temporal import (
    DEVICE,
    OUT,
    Interface,
    auxiliary,
    batches,
    environment,
    hashes,
    load_data,
    loader,
    model_for,
    paper,
    save,
    temporal_step,
)

from src.residual import correction

FORK = 21
HORIZONS = (0, 1, 5, 20, 50)


def backward(model, optimizer, x, y):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = F.cross_entropy(model(x), y)
    loss.backward()


@torch.enable_grad()
def validation_gradient(model, block, valid):
    model.eval()
    x, y = (part[:512] for part in valid)
    loss = F.cross_entropy(model(x), y)
    grads = torch.autograd.grad(loss, block.params)
    model.train()
    return block.pack(grads)


def timing_stats(task, seed, weights, benefits):
    alpha = torch.stack(weights).double()
    benefit = torch.stack(benefits).double()
    centered = alpha - alpha.mean(0)
    advantage = (centered * (benefit - benefit.mean(0))).sum()
    adaptive = (alpha * benefit).sum()
    constant = (alpha.mean(0) * benefit).sum()
    torch.testing.assert_close(adaptive - constant, advantage, atol=1e-12, rtol=1e-10)
    return dict(
        task=task,
        seed=seed,
        adaptive=adaptive.item(),
        constant=constant.item(),
        advantage=advantage.item(),
    )


class GlobalMax(torch.nn.Module):
    """Deterministic global reduction with first-index tie handling."""

    def forward(self, x):
        return x.flatten(2).max(2).values[:, :, None, None]


def follow(task, seed, data, valid):
    paper.set_seed(seed)
    model, a, b = model_for(task)
    if task == "cifar10":
        model.pool = GlobalMax()
    model.cuda()
    bn = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    block = Interface(a, b)
    indices = [
        next(i for i, p in enumerate(model.parameters()) if p is q)
        for q in block.params
    ]
    history = torch.zeros_like(block.pack().detach())
    cifar = task == "cifar10"
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=0.002 if cifar else 0.0015,
        weight_decay=0.01 if cifar else 0.0001,
    )
    rng, aug, ref = [
        torch.Generator(device=DEVICE).manual_seed(seed + j) for j in (0, 1000, 2000)
    ]
    X, Y = data
    results, weights, benefits = [], [], []
    for step, (ia, ib) in enumerate(batches(data, rng), 1):
        x = paper.gpu_cifar_augment(X[ia], aug) if cifar else X[ia]
        if step <= FORK:
            xb = paper.gpu_cifar_augment(X[ib], ref) if cifar else X[ib]
            other = auxiliary(model, xb, Y[ib], bn)
            backward(model, opt, x, Y[ia])
            with torch.no_grad():
                old = block.pack()
                g = block.pack([p.grad for p in block.params])
                k = block.pack([other[i] for i in indices])
                opt.step()
                base = block.pack()
                cap = 0.075 * (
                    1 + math.cos(math.pi * (step - 1) / (1319 if cifar else 635))
                )
                delta, _, alpha = temporal_step(
                    base - old, g, k, block.gauge(old), history, cap, 0.9
                )
                z = validation_gradient(model, block, valid)
                direction, _ = correction(
                    base - old, g, k, block.gauge(old), 1.0, "guide"
                )
                weights.append(alpha.flatten())
                benefits.append(-(z * direction).sum(1))
                if step == FORK:
                    other_net, other_opt = copy.deepcopy((model, opt))
                    if not all(
                        p is q
                        for p, q in zip(
                            other_net.parameters(),
                            other_opt.param_groups[0]["params"],
                            strict=True,
                        )
                    ):
                        raise RuntimeError("Detached branch optimizer")
                block.put(base + delta)
        else:
            for net, optimizer in ((model, opt), (other_net, other_opt)):
                backward(net, optimizer, x, Y[ia])
                optimizer.step()
        lag = step - FORK
        if lag in HORIZONS:
            guided, base_loss = [
                paper.eval_classifier(net, loader(valid), DEVICE)[0]
                for net in (model, other_net)
            ]
            results.append(
                dict(
                    task=task,
                    seed=seed,
                    lag=lag,
                    base=base_loss,
                    guided=guided,
                    gain=base_loss - guided,
                )
            )
        if lag == max(HORIZONS):
            return results, timing_stats(task, seed, weights, benefits)
    raise ValueError("Insufficient suffix")


def run():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, timing = [], []
    for task in ("fashion", "cifar10"):
        full = load_data(task, True)
        ids = torch.randperm(
            len(full[1]), generator=torch.Generator().manual_seed(9103)
        )
        split = len(ids) // 10
        data = tuple(t[ids[split:]] for t in full)
        valid = tuple(t[ids[:split]] for t in full)
        for seed in range(13100, 13110):
            branch, stats = follow(task, seed, data, valid)
            rows.extend(branch)
            timing.append(stats)
        print(task, len(rows), flush=True)
    frame = pd.DataFrame(rows)
    if len(frame) != 100 or not frame.gain.map(math.isfinite).all():
        raise ArithmeticError("Incomplete continuation diagnostic")
    pd.DataFrame(timing).to_csv(OUT / "timing.csv", index=False)
    frame.to_csv(OUT / "continuation.csv", index=False)
    save(
        OUT / "continuation.json",
        dict(
            environment=environment(),
            fork=FORK,
            code=hashes(Path(__file__).resolve()),
            rows=rows,
            timing=timing,
        ),
    )


if __name__ == "__main__":
    run()
