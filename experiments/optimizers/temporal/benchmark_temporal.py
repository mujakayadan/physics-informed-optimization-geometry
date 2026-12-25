"""Serial, seed-resumable gradient agreement benchmark on the study networks."""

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
from benchmark_residual import batches, auxiliary, probe
from src.temporal import temporal_step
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
ARMS = ["AdamW", "fixed", "average", "adaptive", "matched"]
DEVICE = torch.device("cuda")


def train(cfg, train_data, valid, test):
    task, arm, seed = cfg["task"], cfg["arm"], cfg["seed"]
    paper.set_seed(seed)
    net, a, b = model_for(task)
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
    history = (
        torch.zeros_like(block.pack().detach())
        if arm in ("adaptive", "fixed", "matched")
        else None
    )
    schedule = None
    if arm == "matched":
        paired = json.loads((OUT / task / f"adaptive-{seed}.json").read_text())
        schedule = torch.tensor(
            [row["blend"] for row in paired["trace"]], device=DEVICE
        )[:, :, None]
    trace, probes = [], []
    stats = torch.zeros(8, device=DEVICE, dtype=torch.double)
    X, Y = train_data
    total = cfg["epochs"] * math.ceil(len(Y) / 512)
    failed = False
    steps = 0
    audit_seconds = 0.0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        coeffs = []
        running = 0.0
        for j, (ia, ib) in enumerate(batches(train_data, rng)):
            opt.zero_grad(set_to_none=True)
            x = X[ia]
            if task == "cifar10":
                x = paper.gpu_cifar_augment(x, aug)
            if arm != "AdamW":
                xb = paper.gpu_cifar_augment(X[ib], ref) if task == "cifar10" else X[ib]
                other = auxiliary(net, xb, Y[ib], normalizers)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(net(x), Y[ia])
            val = float(loss.detach())
            if not math.isfinite(val) or val > 1e4:
                failed = True
                break
            running += len(x) * val
            loss.backward()
            if arm == "average":
                torch._foreach_lerp_([p.grad for p in params], list(other), 0.2)
            if arm in ("average", "AdamW"):
                opt.step()
            else:
                with torch.no_grad():
                    old = block.pack()
                    g = block.pack([p.grad for p in block.params])
                    k = block.pack([other[i] for i in idx])
                    opt.step()
                    base = block.pack()
                    v = base - old
                    alpha = (
                        cfg["blend"] * (1 + math.cos(math.pi * steps / (total - 1))) / 2
                    )
                    replay = schedule[epoch - 1] if schedule is not None else None
                    if arm == "fixed":
                        replay = torch.full_like(history[:, :1], alpha)
                    delta, r, coeff = temporal_step(
                        v, g, k, block.gauge(old), history, alpha, cfg["ema"], replay
                    )
                    coeffs.append(coeff)
                    chosen = base + delta
                    block.put(chosen)
                    change = chosen - base
                    work = (g * change).sum()
                    gain = -(k * change).sum()
                    scale = g.norm() * v.norm()
                    stats += torch.stack(
                        [
                            v.square().sum(),
                            r.square().sum(),
                            work.abs(),
                            scale,
                            gain,
                            k.norm() * v.norm(),
                            (gain > 0).float(),
                            change.square().sum(),
                        ]
                    )
                if j == 0:
                    torch.cuda.synchronize()
                    tick = time.perf_counter()
                    probes.append(probe(net, block, base, chosen, valid, epoch))
                    torch.cuda.synchronize()
                    audit_seconds += time.perf_counter() - tick
            steps += 1
        if failed:
            break
        scheduler.step()
        vl, va = paper.eval_classifier(net, loader(valid), DEVICE)
        trace.append(
            dict(
                epoch=epoch,
                train_loss=running / len(Y),
                val_loss=vl,
                val_acc=va,
                seconds=time.perf_counter() - start - audit_seconds,
            )
        )
        if coeffs:
            weights = torch.stack(coeffs)
            trace[-1].update(
                blend=weights.mean(0).flatten().tolist(),
                active=float((weights > 0).float().mean()),
                rms=float(weights.square().mean().sqrt()),
            )
        if not math.isfinite(vl):
            failed = True
            break
    torch.cuda.synchronize()
    metrics = dict(
        seconds=time.perf_counter() - start - audit_seconds,
        probe_seconds=audit_seconds,
        steps=steps,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )
    if not failed:
        tl, ta = paper.eval_classifier(net, loader(test), DEVICE)
        failed = not math.isfinite(tl)
        metrics.update(test_loss=tl, test_acc=ta)
        if arm not in ("AdamW", "average"):
            v, r, error, scale, gain, ref_scale, wins, change = stats.tolist()
            metrics.update(
                residual_fraction=r / v,
                primary_error=error / scale,
                reference_gain=gain / ref_scale,
                improved_fraction=wins / steps,
                change_fraction=change / v,
            )
    return dict(metrics=dict(metrics, diverged=failed), trace=trace, probes=probes)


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
        seed = 13000 + i
        j = i % len(ARMS)
        arms = ARMS[j:] + ARMS[:j]
        a, b = arms.index("adaptive"), arms.index("matched")
        if a > b:
            arms[a], arms[b] = arms[b], arms[a]
        for arm in arms:
            path = OUT / task / f"{arm}-{seed}.json"
            cfg = dict(
                task=task,
                arm=arm,
                seed=seed,
                epochs=settings["epochs"],
                decay=settings["decay"],
                rate=0.002 if task == "cifar10" else 0.0015,
                blend=0.15,
                ema=0.9,
                reference_size=128,
                batch=512,
                split=9103,
                code=hashes(
                    Path(__file__).resolve(),
                    ROOT / "src/residual.py",
                    ROOT / "src/temporal.py",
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
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for task in ("fashion", "cifar10"):
        run(task)
        gc.collect()
        torch.cuda.empty_cache()
