"""Independent heavy-ball mechanism test on 20 fresh starts."""

import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from records import HERE, ROOT, OUT, hashes, digest, environment, save
from synthetic import BASE, ORIGINAL, objective, optimizer
from src.orbital import decompose, schedule_factor

TASK = "rosenbrock_10d"
_, N, TARGET, LR = ORIGINAL[TASK]
ARMS = [
    "SGD+Momentum",
    "HB-rate",
    "HB-angular",
    "HB-matched",
    "HB-speed",
    "VelLorentz-Cayley-GradAligned(0.05)",
]
FOLDER = OUT / "synthetic/ravine" / TASK


class SpeedOnly(torch.optim.Optimizer):
    """A single-block heavy ball control retaining tangent speed instead of area."""

    def __init__(self, p):
        super().__init__([p], dict(lr=LR))
        self.p = p

    @torch.no_grad()
    def step(self):
        p = self.p
        state = self.state[p]
        if not state:
            state.update(
                center=p.clone(), velocity=torch.zeros_like(p), budget=0.0, index=0
            )
        c, v = state["center"], state["velocity"]
        v.mul_(0.9).add_(p.grad, alpha=-LR)
        r = p - c
        _, t = decompose(r, v)
        speed = float(t.norm())
        if r.norm() > 1e-12 and speed > 1e-12 + 8 * torch.finfo(p.dtype).eps * v.norm():
            previous = state["budget"]
            ratio = (
                min(BASE["max_gain"], BASE["rho"] * previous / speed)
                if previous > 0
                else 1.0
            )
            strength = BASE["strength"] * schedule_factor(
                BASE["schedule"], state["index"], N
            )
            gain = 1 + strength * (ratio - 1.0)
            v.add_((gain - 1) * t)
            state["budget"] = speed * gain
        p.add_(v)
        c.lerp_(p, 1 - BASE["ema"])
        state["index"] += 1


def trial(arm, seed, code):
    cfg = dict(
        task=TASK,
        phase="ravine",
        seed=seed,
        arm=arm,
        steps=N,
        code=code,
        options={},
        mult=1.05 if arm == "HB-rate" else 1.0,
    )
    path = FOLDER / f"{arm}-{seed}.json"
    if path.exists():
        record = json.loads(path.read_text())
        if record["hash"] != digest(cfg):
            raise RuntimeError(f"Conflict at {path}")
        return record["metrics"]
    start, fn = objective(TASK, seed)
    p = torch.nn.Parameter(start)
    opt = (
        SpeedOnly(p)
        if arm == "HB-speed"
        else optimizer("SGD+Momentum" if arm == "HB-rate" else arm, [p], cfg)
    )
    trace = []
    hit = None
    elapsed_hit = None
    diverged = False
    count = 0
    start = time.perf_counter()
    for k in range(1, N + 1):
        opt.zero_grad(set_to_none=True)
        loss = fn(p)
        value = float(loss.detach())
        if not math.isfinite(value) or value > 1e12:
            diverged = True
            break
        if hit is None and value <= TARGET:
            hit = k
            elapsed_hit = time.perf_counter() - start
        if k == 1 or k % 50 == 0:
            trace.append(dict(step=k, loss=value))
        loss.backward()
        opt.step()
        count += 1
    elapsed = time.perf_counter() - start
    final = float(fn(p.detach()))
    diverged = diverged or not math.isfinite(final) or final > 1e12
    metrics = dict(
        steps_to_target=hit or N,
        diverged=diverged,
        wall_ms=1000 * elapsed,
        grad_evals=count,
        time_to_target=elapsed_hit,
        final_loss=None if diverged else final,
        reached_target=not diverged and ((hit or N) < N or final <= TARGET),
    )
    save(
        path,
        dict(
            config=cfg,
            hash=digest(cfg),
            environment=environment(),
            trace=trace,
            metrics=metrics,
        ),
    )
    return metrics


def exact_p(values):
    # Integer differences allow exact dynamic programming over sign patterns.
    counts = np.array([1], dtype=np.int64)
    for value in values:
        dx = 2 * abs(value)
        counts = np.pad(counts, (0, dx)) + np.pad(counts, (dx, 0))
    offsets = np.arange(len(counts)) - sum(map(abs, values))
    return float(counts[abs(offsets) >= abs(sum(values))].sum()) / 2 ** len(values)


def run():
    torch.set_num_threads(1)
    code = hashes(
        Path(__file__).resolve(),
        HERE / "synthetic.py",
        HERE / "landscapes.py",
        ROOT / "src/orbital.py",
        ROOT / "src/optimizers.py",
        HERE.parent / "exp1_magnetic.py",
    )
    hits = {a: [] for a in ARMS}
    for seed in range(50, 70):
        i = seed % len(ARMS)
        for arm in ARMS[i:] + ARMS[:i]:
            m = trial(arm, seed, code)
            hits[arm].append(m["steps_to_target"] if not m["diverged"] else N)
        print(seed, flush=True)
    out = {}
    for arm in ARMS[1:]:
        diff = [x - y for x, y in zip(hits[arm], hits[ARMS[0]], strict=True)]
        out[arm] = dict(
            differences=diff,
            mean=statistics.mean(diff),
            faster=sum(x < 0 for x in diff),
            sign_flip_p=exact_p(diff),
        )
    last = 0.0
    for i, entry in enumerate(sorted(out.values(), key=lambda r: r["sign_flip_p"])):
        last = max(last, min(1.0, (len(out) - i) * entry["sign_flip_p"]))
        entry["holm_p"] = last
    save(OUT / "ravine_holm.json", out)


if __name__ == "__main__":
    run()
