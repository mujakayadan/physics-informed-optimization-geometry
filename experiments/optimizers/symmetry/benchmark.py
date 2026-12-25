"""Serial paired study. No hyperparameter selection on test data."""

import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "orbital"))
from records import ROOT, HERE, digest, environment, hashes, save
from training import OPTIONS, PROTOCOL, network, loader, load_data, paper, OrbitalAdamW
from src.symmetry import SymmetryAdamW

OUT = Path(__file__).resolve().parent / "results"
ARMS = ["AdamW", "orbital", "project", "rotate", "symmetry"]


def model_for(task):
    net = network(task)
    if task == "fashion":
        net.classifier[2] = nn.ReLU()
        return net, net.classifier[1], net.classifier[3]
    return net, net.conv1.net[1], net.conv2.net[0]


def train(cfg, train_data, valid, test):
    task, arm, seed = cfg["task"], cfg["arm"], cfg["seed"]
    paper.set_seed(seed)
    net, incoming, outgoing = model_for(task)
    net.cuda()
    batches = loader(train_data, 512, True, seed)
    gen = torch.Generator(device="cuda").manual_seed(1000 + seed)
    total = len(batches) * cfg["epochs"]
    options = dict(lr=cfg["rate"], weight_decay=cfg["decay"])
    if arm == "AdamW":
        opt = torch.optim.AdamW(net.parameters(), **options)
    elif arm == "orbital":
        opt = OrbitalAdamW(net.parameters(), total_steps=total, **OPTIONS, **options)
    else:
        opt = SymmetryAdamW(
            net.parameters(),
            incoming=incoming,
            outgoing=outgoing,
            total_steps=total,
            angle=cfg["angle"],
            remove=arm != "rotate",
            **options,
        )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    trace = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    steps = 0
    failed = False
    for epoch in range(cfg["epochs"]):
        net.train()
        loss_sum = 0.0
        for x, y in batches:
            if task == "cifar10":
                x = paper.gpu_cifar_augment(x, gen)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(net(x), y)
            lv = float(loss.detach())
            if not math.isfinite(lv) or lv > 1e4:
                failed = True
                break
            loss.backward()
            opt.step()
            steps += 1
            loss_sum += len(y) * lv
        if failed:
            break
        schedule.step()
        val, acc = paper.eval_classifier(net, loader(valid), torch.device("cuda"))
        trace.append(
            dict(
                epoch=epoch + 1,
                train_loss=loss_sum / len(train_data[1]),
                val_loss=val,
                val_acc=acc,
                seconds=time.perf_counter() - start,
            )
        )
        if not math.isfinite(val):
            failed = True
            break
    torch.cuda.synchronize()
    metrics = dict(
        seconds=time.perf_counter() - start,
        steps=steps,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )
    if not failed:
        loss, acc = paper.eval_classifier(net, loader(test), torch.device("cuda"))
        failed = not math.isfinite(loss)
        metrics.update(test_loss=loss, test_acc=acc)
    if isinstance(opt, SymmetryAdamW):
        v, s, h, r, d, g, change, slope = opt.stats.tolist()
        metrics.update(
            gauge_fraction=s / v,
            normal_fraction=h / v,
            residual_fraction=r / v,
            rotation_energy=d / v,
            slope_change=change / math.sqrt(g * v),
            base_slope=slope / math.sqrt(g * v),
        )
    return dict(metrics=dict(metrics, diverged=failed), trace=trace)


def run(task):
    full = load_data(task, True)
    ids = torch.randperm(len(full[1]), generator=torch.Generator().manual_seed(9103))
    split = len(ids) // 10
    train_data = tuple(t[ids[split:]] for t in full)
    valid = tuple(t[ids[:split]] for t in full)
    del full
    test = load_data(task, False)
    settings = PROTOCOL[task]
    for i in range(5):
        seed = 8100 + i
        for arm in ARMS[i:] + ARMS[:i]:
            path = OUT / task / f"{arm}-{seed}.json"
            cfg = dict(
                task=task,
                arm=arm,
                seed=seed,
                epochs=settings["epochs"],
                decay=settings["decay"],
                rate=0.002 if task == "cifar10" else 0.0015,
                angle=0.1 if arm in ("rotate", "symmetry") else 0.0,
                orbital=OPTIONS,
                batch=512,
                split=9103,
                code=hashes(
                    Path(__file__).resolve(),
                    ROOT / "src/symmetry.py",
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
