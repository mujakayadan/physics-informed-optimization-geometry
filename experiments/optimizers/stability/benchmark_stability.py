"""Serial, seed-resumable stability benchmark on the study networks."""

import os
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "symmetry"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "residual"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "temporal"))
from continuation import GlobalMax
from benchmark_residual import auxiliary
from src.stability import turns, select, fork, roll, compare
from benchmark import (
    ROOT,
    HERE,
    PROTOCOL,
    model_for,
    load_data,
    loader,
    paper,
    hashes,
    digest,
    environment,
    save,
)
from src.residual import Interface

OUT = Path(__file__).resolve().parent / "results"
ARMS = ["AdamW", "average", "short", "stable"]
DEVICE = torch.device("cuda")


def offset(order, j, start, n):
    return order[(torch.arange(n, device=order.device) + j * 512 + start) % len(order)]


def upcoming(X, Y, indices, task, aug):
    gen = aug.clone_state()
    return [
        (paper.gpu_cifar_augment(X[i], gen) if task == "cifar10" else X[i], Y[i])
        for i in indices
    ]


def train(cfg, train_data, valid, test):
    task, arm, seed = cfg["task"], cfg["arm"], cfg["seed"]
    paper.set_seed(seed)
    net, a, b = model_for(task)
    if task == "cifar10":
        net.pool = GlobalMax()
    net.cuda()
    normalizers = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    block = Interface(a, b)
    params = list(net.parameters())
    idx = [next(i for i, x in enumerate(params) if x is p) for p in block.params]
    rng, aug, ref = [
        torch.Generator(device=DEVICE).manual_seed(seed + j) for j in (0, 1000, 2000)
    ]
    opt = torch.optim.AdamW(params, lr=cfg["rate"], weight_decay=cfg["decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    trace, probes = [], []
    X, Y = train_data
    total = cfg["epochs"] * math.ceil(len(Y) / 512)
    steps = 0
    audit_seconds = 0.0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        running = 0.0
        order = torch.randperm(len(Y), device=DEVICE, generator=rng)
        batches = order.split(512)
        for j, ia in enumerate(batches):
            decision = arm in ("short", "stable") and j in cfg["indices"]
            x = X[ia]
            if task == "cifar10":
                x = paper.gpu_cifar_augment(x, aug)
            if decision or arm == "average":
                ib = offset(order, j, len(Y) // 2, 128)
                xb = paper.gpu_cifar_augment(X[ib], ref) if task == "cifar10" else X[ib]
                other = auxiliary(net, xb, Y[ib], normalizers)
            net.train()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(net(x), Y[ia])
            val = float(loss.detach())
            if not math.isfinite(val):
                raise ArithmeticError("Nonfinite training loss")
            running += len(ia) * val
            loss.backward()
            if arm == "average":
                torch._foreach_lerp_([p.grad for p in params], list(other), 0.2)
            if decision:
                with torch.no_grad():
                    old = block.pack()
                    g = block.pack([p.grad for p in block.params])
                    k = block.pack([other[i] for i in idx])
                    opt.step()
                    base = block.pack()
                    v = base - old
                    cap = cfg["cap"] * (1 + math.cos(math.pi * steps / (total - 1))) / 2
                    plus, minus, lapse = turns(v, g, k, block.gauge(old), cap)
                    candidates = (base, base + plus, base + minus)
                    scale = (g.norm() * v.norm()).clamp_min(1e-20)
                    error = max(
                        float((g * (c - base)).sum().abs() / scale)
                        for c in candidates[1:]
                    )
                    energy = max(
                        float(((c - old).norm() / v.norm().clamp_min(1e-20) - 1).abs())
                        for c in candidates[1:]
                    )
                audit = arm == "stable"
                ic = offset(order, j, len(Y) // 3, cfg["judge_size"])
                judge = (X[ic], Y[ic])
                future = upcoming(
                    X, Y, batches[j + 1 : j + 1 + cfg["horizon"]], task, aug
                )
                branches = fork(net, opt, block, candidates)
                roll(branches, future[:3])
                early = compare(branches, judge)
                row = dict(
                    epoch=epoch,
                    index=j,
                    error=error,
                    energy=energy,
                    lapse=float(lapse.mean()),
                    early=early,
                )
                choice = select(early)
                if audit:
                    torch.cuda.synchronize()
                    tick = time.perf_counter()
                    segment = 0 if j == 4 else 1024
                    held = tuple(t[segment : segment + 1024] for t in valid)
                    row["held3"] = compare(branches, held)
                    torch.cuda.synchronize()
                    audit_seconds += time.perf_counter() - tick
                    roll(branches, future[3:])
                    late = compare(branches, judge)
                    choice = select(early, late)
                    row["late"] = late
                block.put(candidates[choice])
                row.update(choice=choice, accepted=choice != 0)
                if audit:
                    torch.cuda.synchronize()
                    tick = time.perf_counter()
                    row["held12"] = compare(branches, held)
                    suffix = upcoming(X, Y, batches[j + 1 : j + 25], task, aug)
                    roll(branches, suffix[12:])
                    row["held24"] = compare(branches, held)
                    torch.cuda.synchronize()
                    audit_seconds += time.perf_counter() - tick
                probes.append(row)
                del branches
            else:
                opt.step()
            steps += 1
        scheduler.step()
        vl, va = paper.eval_classifier(net, loader(valid), DEVICE)
        trace.append(
            dict(epoch=epoch, train_loss=running / len(Y), val_loss=vl, val_acc=va)
        )
        net.train()
    torch.cuda.synchronize()
    metrics = dict(
        steps=steps,
        seconds=time.perf_counter() - start - audit_seconds,
        probe_seconds=audit_seconds,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )
    tl, ta = paper.eval_classifier(net, loader(test), DEVICE)
    metrics.update(test_loss=tl, test_acc=ta)
    if probes:
        metrics.update(
            max_error=max(row["error"] for row in probes),
            acceptance=sum(row["accepted"] for row in probes) / len(probes),
        )
    return dict(metrics=metrics, trace=trace, probes=probes)


root_module = Path(__file__).resolve().parents[1] / "symmetry/benchmark.py"


def run(task):
    full = load_data(task, True)
    ids = torch.randperm(len(full[1]), generator=torch.Generator().manual_seed(9103))
    split = len(ids) // 10
    train_data = tuple(t[ids[split:]] for t in full)
    valid = tuple(t[ids[:split]] for t in full)
    del full
    test = load_data(task, False)
    settings = PROTOCOL[task]
    for i in range(10):
        seed = 15000 + i
        j = i % len(ARMS)
        arms = ARMS[j:] + ARMS[:j]
        for arm in arms:
            path = OUT / task / f"{arm}-{seed}.json"
            cfg = dict(
                task=task,
                arm=arm,
                seed=seed,
                epochs=settings["epochs"],
                decay=settings["decay"],
                rate=0.002 if task == "cifar10" else 0.0015,
                cap=0.15,
                indices=[4, 48],
                judge_size=512,
                horizon=12 if arm == "stable" else 3,
                reference_size=128,
                batch=512,
                split=9103,
                code=hashes(
                    Path(__file__).resolve(),
                    ROOT / "src/residual.py",
                    ROOT / "src/continuation.py",
                    ROOT / "src/stability.py",
                    ROOT / "experiments/optimizers/temporal/continuation.py",
                    ROOT / "experiments/optimizers/temporal/benchmark_temporal.py",
                    Path(__file__).resolve().parents[1]
                    / "residual/benchmark_residual.py",
                    ROOT / "src/symmetry.py",
                    root_module,
                    ROOT / "src/orbital.py",
                    HERE / "training.py",
                    HERE / "records.py",
                    HERE.parent / "exp1_magnetic.py",
                    HERE.parent / "exp2_symplectic_flaso.py",
                ),
            )
            if path.exists():
                if json.loads(path.read_text())["hash"] != digest(cfg):
                    raise ValueError("Protocol mismatch")
                continue
            for attempt in range(2):
                try:
                    result = train(cfg, train_data, valid, test)
                    break
                except torch.cuda.OutOfMemoryError:
                    if attempt:
                        raise
                gc.collect()
                torch.cuda.empty_cache()
            save(
                path,
                dict(config=cfg, hash=digest(cfg), environment=environment(), **result),
            )
            print(task, seed, arm, result["metrics"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for task in ("fashion", "cifar10"):
        run(task)
        gc.collect()
        torch.cuda.empty_cache()
