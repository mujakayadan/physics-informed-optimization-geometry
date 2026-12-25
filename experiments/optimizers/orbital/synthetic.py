"""Staged synthetic tests. Run as a script, no package installation needed."""

import argparse
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from records import OUT, ROOT, digest, environment, hashes, save
from landscapes import EXTRA, ORIGINAL, objective
from exp1_magnetic import make_synthetic_optimizer

sys.path.insert(0, str(ROOT))
from src.orbital import AngularMomentumSGD, OrbitalAdamW, OrbitalCayley, OrbitalSGD

BASE = {
    "strength": 0.25,
    "center": "ema",
    "schedule": "cosine",
    "ema": 0.95,
    "rho": 0.99,
    "max_gain": 2.0,
}
METHODS = {
    "orbital": {},
    "zero": {"strength": 0.0},
    "track": {"mode": "track"},
    "matched": {"mode": "matched"},
    "direction": {"mode": "equal_norm"},
    "random": {"mode": "random", "strength": 0.05},
    "radial": {"mode": "radial", "strength": 1.0, "schedule": "constant"},
    "tangent": {"mode": "tangential", "strength": 1.0, "schedule": "constant"},
    "fixed": {"strength": 1.0, "target": "fixed", "schedule": "constant"},
    "adaptive": {"target": "adaptive", "rho": 0.8},
    "pre": {"placement": "pre"},
    "metric": {"placement": "metric"},
    "scale": {"mode": "scale", "tangential_gain": 0.9},
    "smooth": {"betas": (0.95, 0.999), "strength": 0.0},
    "clip": {"strength": 0.0},
    "HB-angular": {},
    "HB-matched": {"mode": "matched"},
    "HB-scale": {"radial_gain": 0.96},
    "HB-cayley": {"strength": 0.05},
    "HB-random": {"mode": "random", "strength": 0.05},
    "HB-damped": {"strength": 0.0, "momentum": 0.88},
    "origin": {"center": "origin"},
    "oracle": {"center": "oracle"},
}
REFERENCE = (
    "SGD",
    "SGD+Momentum",
    "AdamW",
    "Magnetic-AdamW-Annealed",
    "VelLorentz-Cayley-GradAligned(0.05)",
    "VelLorentz-Cayley(0.25)",
)
TASK_RATES = {
    **{k: k for k in ORIGINAL},
    "saddle2": "saddle_ravine_10d",
    "translated": "rosenbrock_10d",
    "permuted": "rosenbrock_10d",
    "rotated": "rosenbrock_10d",
    "rescaled": "rosenbrock_10d",
}


def optimizer(arm, params, cfg):
    name, n = cfg["task"], cfg["steps"]
    if cfg["phase"] in ("rates", "sensitivity"):
        arm = arm.rsplit("_", 1)[0]
    rates = TASK_RATES.get(name, "rosenbrock_2d")
    if arm in REFERENCE:
        opt = make_synthetic_optimizer(arm, params[0], rates, n)
    elif arm == "Adam":
        opt = torch.optim.Adam(params, lr=0.05)
    else:
        cls = {"HB-scale": OrbitalSGD, "HB-cayley": OrbitalCayley}.get(
            arm, AngularMomentumSGD if arm.startswith("HB-") else OrbitalAdamW
        )
        options = BASE | METHODS.get(arm, {}) | cfg["options"]
        if options["center"] == "oracle":
            options["oracle_center"] = torch.ones_like(params[0]) + (
                7 if name == "translated" else 0
            )
            if name == "saddle_ravine_10d":
                options["oracle_center"][1::2] = 0.5
        rate = ORIGINAL[rates][-1] if arm.startswith("HB-") else 0.05
        opt = cls(params, lr=rate, weight_decay=0.0, total_steps=n, **options)
    for group in opt.param_groups:
        group["lr"] *= cfg["mult"]
    return opt


def angle(a, b):
    denom = a.norm() * b.norm()
    if denom < 1e-15:
        return None
    return math.degrees(math.acos(float((a @ b / denom).clamp(-1, 1))))


def geometry(r, v, g, prev):
    radius, speed = float(r.norm()), float(v.norm())
    axis = r / max(radius, 1e-30)
    parallel = float(axis @ v)
    tangent = float((v - parallel * axis).norm())
    return dict(
        radius=radius,
        speed=speed,
        radial=abs(parallel),
        tangent=tangent,
        J=radius * tangent,
        kinetic=0.5 * speed**2,
        share=tangent**2 / (speed**2 + 1e-30),
        torque=radius * float((g - (axis @ g) * axis).norm()),
        gradient_angle=angle(v, g),
        turn=angle(v, prev),
        contraction=radius - float((r + v).norm()),
        effective_lr=speed / max(float(g.norm()), 1e-30),
    )


def execute(cfg):
    path = (
        OUT
        / "synthetic"
        / cfg["phase"]
        / cfg["task"]
        / f"{cfg['arm']}-{cfg['seed']}.json"
    )
    if path.exists():
        record = json.loads(path.read_text())
        if record["hash"] != digest(cfg):
            raise RuntimeError(f"conflicting run at {path}")
        return record["metrics"]
    name, n, arm = cfg["task"], cfg["steps"], cfg["arm"]
    start, fn = objective(name, cfg["seed"])
    params = [
        torch.nn.Parameter(x.clone()) for x in start.chunk(2 if cfg["split"] else 1)
    ]
    opt = optimizer(arm, params, cfg)
    target = ORIGINAL[name][2] if name in ORIGINAL else None
    trace, crossing, escape, seconds = [], None, None, None
    prev = torch.zeros_like(start)
    c = start.clone()
    cumulative = 0.0
    grad_evals = 0
    tail = []
    elapsed_diagnostics = 0.0
    diverged = False
    t0 = time.perf_counter()
    for step in range(1, n + 1):
        opt.zero_grad(set_to_none=True)
        x = torch.cat(params) if cfg["split"] else params[0]
        loss = fn(x)
        lv = float(loss.detach())
        if not math.isfinite(lv) or lv > 1e12:
            diverged = True
            break
        if name == "saddle_ravine_10d" and escape is None and lv < 2:
            escape = step
        if target is not None and crossing is None and lv <= target:
            crossing, seconds = step, time.perf_counter() - t0 - elapsed_diagnostics
        if step > n - 100:
            tail.append(lv)
        loss.backward()
        grad_evals += 1
        if arm == "clip":
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        sample = step <= 4 or step == n or step % max(n // 60, 1) == 0
        if cfg["phase"] == "geometry":
            old = x.detach().clone()
        if cfg["options"].get("center") == "best":
            opt.step(loss=loss.detach())
        else:
            opt.step()
        if sample or cfg["phase"] == "geometry":
            t1 = time.perf_counter()
            y = torch.cat([p.detach() for p in params])
            row = dict(step=step, loss=lv)
            if cfg["phase"] == "geometry":
                v = y - old
                g = torch.cat([p.grad for p in params])
                next_c = 0.95 * c + 0.05 * y
                info = geometry(old - c, v, g, prev)
                cumulative += info["tangent"]
                row.update(
                    info,
                    tangent_path=cumulative,
                    center_speed=float((next_c - c).norm()),
                    J_change=info["J"] - trace[-1]["J"] if trace else None,
                    reduction=lv - float(fn(y)),
                    x=old.tolist(),
                    center=c.tolist(),
                    update=v.tolist(),
                    grad=g.tolist(),
                )
                c, prev = next_c, v
            trace.append(row)
            elapsed_diagnostics += time.perf_counter() - t1
    elapsed = time.perf_counter() - t0 - elapsed_diagnostics
    end = torch.cat([p.detach() for p in params])
    final = float(fn(end))
    diverged = diverged or not math.isfinite(final) or final > 1e12
    hit = (
        None
        if target is None
        else not diverged and ((crossing or n) < n or final <= target)
    )
    metrics = dict(
        final_loss=None if diverged else final,
        diverged=diverged,
        reached_target=hit,
        steps_to_target=(crossing or n) if target else None,
        time_to_target=seconds,
        saddle_escape_step=(escape or n) if name == "saddle_ravine_10d" else None,
        wall_ms=elapsed * 1000,
        grad_evals=grad_evals,
    )
    if not diverged:
        metrics.update(tail_median=statistics.median(tail), tail_max=max(tail))
        if target:
            metrics["retained_target"] = float(final <= target)
            metrics["tail_fraction"] = sum(v <= target for v in tail) / len(tail)
    if name == "mexican":
        metrics["radius_error"] = abs(float(end.norm()) - 1)
    save(
        path,
        dict(
            config=cfg,
            hash=digest(cfg),
            environment=environment(),
            metrics=metrics,
            trace=trace,
            end=end.tolist() if len(end) <= 10 else None,
        ),
    )
    return metrics


def grid(phase):
    if phase == "main":
        for task, (_, n, _, _) in ORIGINAL.items():
            for arm in ["AdamW", "Adam", "SGD+Momentum", *METHODS]:
                for seed in range(5):
                    yield task, arm, seed, n, {}, 1.0, False
    elif phase == "diagnostics":
        for name in EXTRA:
            for arm in [
                "SGD+Momentum",
                "AdamW",
                "orbital",
                "origin",
                "HB-angular",
                "matched",
            ]:
                for seed in range(30, 35):
                    yield name, arm, seed, 600, {}, 1.0, False
    elif phase == "geometry":
        for name in ["rosenbrock_2d", "saddle2", "mexican", "anisotropic"]:
            for arm in [*REFERENCE, "orbital", "fixed", "HB-angular"]:
                yield name, arm, 0, 1000, {}, 1.0, False
    elif phase == "confirm":
        for task in ["rosenbrock_10d", "translated", "rotated", "permuted", "rescaled"]:
            for arm in [
                "SGD+Momentum",
                "HB-angular",
                "AdamW",
                "orbital",
                "matched",
                "direction",
                "origin",
            ]:
                for seed in range(20, 25):
                    yield task, arm, seed, 3500, {}, 1.0, False
    elif phase == "sensitivity":
        for task in ("rosenbrock_10d", "saddle_ravine_10d"):
            for arm in ("AdamW", "orbital", "matched", "direction"):
                for i, mult in enumerate((0.99, 1.0, 1.01)):
                    for seed in range(40, 50):
                        yield (
                            task,
                            arm + "_" + str(i),
                            seed,
                            ORIGINAL[task][1],
                            {},
                            mult,
                            False,
                        )
    elif phase == "rates":
        for task, (_, n, _, _) in ORIGINAL.items():
            for arm in ["AdamW", "orbital", "SGD+Momentum", "HB-angular"]:
                for i, mult in enumerate([0.5, 1.0, 1.5, 2.0]):
                    for seed in [10, 11]:
                        yield task, arm + "_" + str(i), seed, n, {}, mult, False
    elif phase == "tuned":
        for task, (_, n, _, _) in ORIGINAL.items():
            for arm in ["AdamW", "orbital", "SGD+Momentum", "HB-angular"]:

                def score(i):
                    trials = [
                        json.loads(
                            (
                                OUT / "synthetic/rates" / task / f"{arm}_{i}-{s}.json"
                            ).read_text()
                        )["metrics"]
                        for s in [10, 11]
                    ]
                    return sum(
                        13 if r["diverged"] else math.log10(max(r["final_loss"], 1e-30))
                        for r in trials
                    )

                best = min(range(4), key=score)
                for seed in range(20, 25):
                    yield task, arm, seed, n, {}, [0.5, 1.0, 1.5, 2.0][best], False
    elif phase == "screen":
        choices = {
            "strength": [0.0, 0.1, 0.5, 1.0],
            "rho": [0.8, 0.95, 1.0],
            "ema": [0.5, 0.9, 0.99],
            "center": [
                "initial",
                "origin",
                "best",
                "quadratic",
                "diagonal",
                "polyak",
                "ema",
            ],
            "schedule": [
                "constant",
                "linear",
                "cosine",
                "exponential",
                "gradient",
                "curvature",
            ],
            "max_gain": [1.0, 1.3, 4.0],
            "radial_gain": [0.9, 1.1],
            "tangential_gain": [0.8, 1.2],
            "grouping": ["group", "tensor"],
        }
        for task in ["rosenbrock_10d", "saddle_ravine_10d"]:
            for key, values in choices.items():
                for value in values:
                    opts = {key: value}
                    if key == "tangential_gain":
                        opts["mode"] = "scale"
                    for seed in (10, 11):
                        yield (
                            task,
                            f"{key}_{value}",
                            seed,
                            750,
                            opts,
                            1.0,
                            key == "grouping",
                        )


def worker(cfg):
    torch.set_num_threads(1)
    return execute(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phases",
        nargs="+",
        choices=[
            "screen",
            "main",
            "rates",
            "tuned",
            "geometry",
            "confirm",
            "diagnostics",
            "sensitivity",
        ],
    )
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    code = hashes(
        Path(__file__).resolve(),
        Path(__file__).resolve().with_name("landscapes.py"),
        ROOT / "src/orbital.py",
        ROOT / "src/optimizers.py",
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for phase in args.phases:
            jobs = [
                dict(
                    phase=phase,
                    task=task,
                    arm=arm,
                    seed=seed,
                    steps=n,
                    options=opts,
                    mult=mult,
                    split=split,
                    code=code,
                )
                for task, arm, seed, n, opts, mult, split in grid(phase)
            ]
            for i, result in enumerate(pool.map(worker, jobs), 1):
                if i % 10 == 0 or i == len(jobs):
                    print(phase, i, len(jobs), flush=True)
