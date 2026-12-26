"""Single-GPU paired training with disjoint tuning, historical and confirmation seeds."""

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision

from records import OUT, ROOT, HERE, digest, environment, hashes, save

sys.path[:0] = [str(ROOT), str(HERE.parent)]
import exp1_magnetic as paper
from exp2_symplectic_flaso import FashionConvNet
from src.orbital import OrbitalAdamW

DEST = OUT / "training"
DEVICE = torch.device("cuda")
ARMS = ["AdamW", "orbital"]
PROTOCOL = {
    "cifar10": dict(epochs=15, lr=0.002, decay=0.01, offset=300),
    "fashion": dict(epochs=6, lr=0.0015, decay=0.0001, offset=500),
    "cifar100": dict(epochs=6, lr=0.002, decay=0.01, offset=700),
}
OPTIONS = dict(
    center="ema",
    ema=0.95,
    strength=0.25,
    schedule="cosine",
    rho=0.99,
    max_gain=2.0,
    placement="post",
    units="normalized",
)
CONTROLS = {
    "matched": dict(mode="matched"),
    "direction": dict(mode="equal_norm"),
    "zero": dict(strength=0.0),
    "displacement": dict(units="displacement"),
    "metric": dict(placement="metric"),
    "pre": dict(placement="pre"),
}


def load_data(task, train):
    root = ROOT / "data"
    if task == "fashion":
        data = torchvision.datasets.FashionMNIST(root, train=train)
        x = data.data.unsqueeze(1).float().div_(255.0).sub_(0.286).div_(0.353)
        y = data.targets.long()
    else:
        if task == "cifar10":
            data = torchvision.datasets.CIFAR10(root, train=train)
            means, scales = [0.4914, 0.4822, 0.4465], [0.247, 0.2435, 0.2616]
        else:
            data = torchvision.datasets.CIFAR100(
                ROOT / "data-local", train=train, download=True
            )
            means, scales = [0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]
        x = torch.from_numpy(data.data).permute(0, 3, 1, 2).float().div_(255.0)
        x.sub_(torch.tensor(means)[None, :, None, None]).div_(
            torch.tensor(scales)[None, :, None, None]
        )
        y = torch.tensor(data.targets, dtype=torch.long)
    return x.cuda(), y.cuda()


def network(task):
    if task == "fashion":
        return FashionConvNet()
    if task == "cifar100":
        model = torchvision.models.resnet18(weights=None, num_classes=100)
        model.conv1 = torch.nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        model.maxpool = torch.nn.Identity()
        return model.to(memory_format=torch.channels_last)
    return paper.ResNet9()


def loader(pair, batch=512, shuffle=False, seed=0):
    return paper.TensorBatchLoader(*pair, batch, shuffle, seed=seed, device=DEVICE)


def train(cfg, train_data, valid_data, test_data):
    task, arm, epochs = cfg["task"], cfg["arm"], cfg["epochs"]
    seed = cfg["offset"] + cfg["seed"]
    paper.set_seed(seed)
    batches = loader(train_data, cfg["batch"], True, seed)
    valid = loader(valid_data) if valid_data else None
    aug = torch.Generator(device=DEVICE).manual_seed(1000 + seed)
    model = network(task).cuda()
    kwargs = dict(lr=cfg["lr"], weight_decay=cfg["decay"])
    if arm == "AdamW":
        opt = torch.optim.AdamW(model.parameters(), **kwargs)
    else:
        opt = OrbitalAdamW(
            model.parameters(),
            total_steps=epochs * len(batches),
            **kwargs,
            **cfg["control"],
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = []
    diverged = False
    count = 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for ep in range(epochs):
        model.train()
        loss_sum = 0.0
        seen = 0
        for x, y in batches:
            if task != "fashion":
                x = paper.gpu_cifar_augment(x, aug)
                if task == "cifar100":
                    x = x.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x), y)
            lv = float(loss.detach())
            if not math.isfinite(lv) or lv > 1e4:
                diverged = True
                break
            loss.backward()
            opt.step()
            count += 1
            loss_sum += lv * len(y)
            seen += len(y)
        if diverged:
            break
        scheduler.step()
        row = dict(epoch=ep + 1, train_loss=loss_sum / seen)
        if valid:
            row["val_loss"], row["val_acc"] = paper.eval_classifier(
                model, valid, DEVICE
            )
        elif cfg["phase"] == "historical" and ep in (
            epochs - 1,
            epochs - 3,
            epochs // 2,
        ):
            row["historical_loss"], row["historical_acc"] = paper.eval_classifier(
                model, loader(test_data), DEVICE
            )
        torch.cuda.synchronize()
        history.append(dict(row, seconds=time.perf_counter() - start))
    elapsed = time.perf_counter() - start
    metrics = dict(
        diverged=diverged,
        grad_evals=count,
        total_sec=elapsed,
        sec_per_epoch=elapsed / max(len(history), 1),
        peak_bytes=torch.cuda.max_memory_allocated(),
        state_bytes=sum(
            t.nbytes
            for state in opt.state.values()
            for t in state.values()
            if torch.is_tensor(t)
        ),
        samples_per_sec=len(history) * len(train_data[1]) / elapsed,
    )
    if not diverged:
        metrics["train_loss"] = history[-1]["train_loss"]
        if valid:
            metrics.update(
                val_loss=history[-1]["val_loss"],
                val_acc=history[-1]["val_acc"],
                best_acc=max(r["val_acc"] for r in history),
            )
            metrics["diverged"] = not math.isfinite(metrics["val_loss"])
        if test_data:
            test_loss, acc = paper.eval_classifier(model, loader(test_data), DEVICE)
            metrics.update(test_loss=test_loss, test_acc=acc)
            metrics["diverged"] |= not math.isfinite(test_loss) or acc < (
                0.015 if task == "cifar100" else 0.15
            )
            if not metrics["diverged"]:
                tr_loss, tr_acc = paper.eval_classifier(
                    model, loader(train_data), DEVICE
                )
                metrics.update(
                    clean_train_acc=tr_acc, clean_train_loss=tr_loss, gap=tr_acc - acc
                )
                if task != "cifar100":
                    probe = valid_data or test_data
                    hess = loader((probe[0][:256], probe[1][:256]), 256)
                    metrics.update(
                        paper.compute_hessian_sharpness(
                            model,
                            F.cross_entropy,
                            hess,
                            DEVICE,
                            num_power_iters=12,
                            num_hutchinson=6,
                            max_batches=1,
                            seed=cfg["seed"],
                        )
                    )
    return dict(metrics=metrics, trace=history)


def run(task, phase, arm, seed, lr, epochs, data, valid=None, test=None):
    path = DEST / task / phase / f"{arm}-{seed}-{lr:g}.json"
    cfg = PROTOCOL[task] | dict(
        task=task,
        phase=phase,
        arm=arm,
        seed=seed,
        lr=lr,
        epochs=epochs,
        split_seed=9103,
        batch=256 if task == "cifar100" else 512,
        control={} if arm == "AdamW" else OPTIONS | CONTROLS.get(arm, {}),
        code=hashes(
            Path(__file__).resolve(),
            ROOT / "src/orbital.py",
            ROOT / "src/optimizers.py",
            HERE.parent / "exp1_magnetic.py",
            HERE.parent / "exp2_symplectic_flaso.py",
        ),
    )
    if path.exists():
        record = json.loads(path.read_text())
        if record["hash"] != digest(cfg):
            raise RuntimeError(f"Run conflict at {path}")
        return record["metrics"]
    for attempt in range(2):
        try:
            result = train(cfg, data, valid, test)
        except torch.cuda.OutOfMemoryError:
            save(OUT / "failures" / f"{task}-{phase}-{path.stem}-{attempt}.json", cfg)
            if attempt:
                raise
        else:
            save(
                path,
                dict(config=cfg, hash=digest(cfg), environment=environment(), **result),
            )
            print(path.relative_to(DEST), result["metrics"], flush=True)
            return result["metrics"]
        gc.collect()
        torch.cuda.empty_cache()


def experiment(task, phase):
    options = PROTOCOL[task]
    base, epochs = options["lr"], options["epochs"]
    full = load_data(task, True)
    if phase == "historical":
        test = load_data(task, False)
        for seed in range(3):
            run(task, phase, "orbital", seed, base, epochs, full, test=test)
        return
    ids = torch.randperm(len(full[1]), generator=torch.Generator().manual_seed(9103))
    holdout = len(ids) // 10
    train_set = tuple(t[ids[holdout:]] for t in full)
    valid_set = tuple(t[ids[:holdout]] for t in full)
    del full
    if phase == "controls":
        for seed in (10, 11):
            for arm in [*ARMS, *CONTROLS]:
                run(task, phase, arm, seed, base, 3, train_set, valid_set)
        return
    selected = {}
    if task == "cifar100":
        selected = dict.fromkeys(ARMS, base)
    else:
        for arm in ARMS:
            scores = {}
            for rate in [base / 2, base]:
                vals = []
                for seed in (10, 11):
                    m = run(
                        task,
                        "tune",
                        arm,
                        seed,
                        rate,
                        min(5, epochs),
                        train_set,
                        valid_set,
                    )
                    vals.append(0 if m["diverged"] else m["val_acc"])
                scores[rate] = sum(vals) / len(vals)
            selected[arm] = max(scores, key=scores.get)
    freeze = DEST / task / "freeze.json"
    if freeze.exists() and json.loads(freeze.read_text()) != selected:
        raise RuntimeError("Selection differs from frozen settings")
    save(freeze, selected)
    test = load_data(task, False)
    for seed in range(20, 25):
        for arm in ARMS[:: 1 if seed % 2 == 0 else -1]:
            run(
                task,
                phase,
                arm,
                seed,
                selected[arm],
                epochs,
                train_set,
                valid_set,
                test,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "jobs",
        nargs="+",
        choices=["cifar10", "fashion", "cifar100", "historical", "controls"],
    )
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for job in parser.parse_args().jobs:
        if job == "historical":
            experiment("cifar10", job)
        elif job == "controls":
            experiment("fashion", job)
        else:
            experiment(job, "evaluation")
        gc.collect()
        torch.cuda.empty_cache()
