"""Mechanistic intervention on a ring of minima with a known symmetry center."""

import json
import math
from pathlib import Path

import torch

from records import OUT, ROOT, digest, environment, hashes, save
import sys

sys.path.insert(0, str(ROOT))
from src.orbital import AngularMomentumSGD

ARMS = {
    "heavy": dict(strength=0.0),
    "fixed": dict(strength=1.0, target="fixed"),
    "annealed": dict(strength=1.0, target="fixed", schedule="cosine"),
    "soft": dict(strength=0.25, target="decay", rho=0.99),
    "gain": dict(strength=1.0, mode="scale", tangential_gain=1 / 0.95),
}
STEPS = 600


def run(arm, seed, speed):
    task = "impulse" if speed else "radial"
    options = dict(
        lr=0.01,
        momentum=0.95,
        center="origin",
        max_gain=2.0,
        total_steps=STEPS,
        **ARMS[arm],
    )
    cfg = dict(
        arm=arm,
        task=task,
        phase="ring",
        seed=seed,
        speed=speed,
        options=options,
        code=hashes(Path(__file__).resolve(), ROOT / "src/orbital.py"),
    )
    path = OUT / "synthetic/ring" / task / f"{arm}-{seed}.json"
    if path.exists():
        if json.loads(path.read_text())["hash"] != digest(cfg):
            raise ValueError(f"Run conflict at {path}")
        return
    gen = torch.Generator().manual_seed(seed + 800)
    r0 = 1.1 + 0.3 * float(torch.rand((), generator=gen))
    p = torch.nn.Parameter(torch.tensor([r0, 0.0], dtype=torch.float64))
    opt = AngularMomentumSGD([p], **options)
    opt.state[p]["velocity"] = p.new_tensor([0.0, speed])
    # Start the budget at the first natural proposal, exactly as in training.
    trace = []
    angle = 0.0
    arc = 0.0
    visits = 0
    failed = False
    for k in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss = (p @ p - 1) ** 2
        loss.backward()
        before = p.detach().clone()
        opt.step()
        after = p.detach()
        cross = float(before[0] * after[1] - before[1] * after[0])
        theta = math.atan2(cross, float(before @ after))
        value = float((after @ after - 1) ** 2)
        if not math.isfinite(value) or value > 1e12:
            failed = True
            break
        angle += theta
        if max(value, float(loss.detach())) <= 1e-4:
            visits += 1
            arc += abs(theta)
        if k % 10 == 0 or k == STEPS - 1:
            trace.append(
                dict(
                    step=k + 1, loss=value, angle=angle, J=abs(cross), low_loss_arc=arc
                )
            )
    save(
        path,
        dict(
            config=cfg,
            hash=digest(cfg),
            environment=environment(),
            initial_radius=r0,
            metrics=dict(
                final_loss=value,
                diverged=failed,
                grad_evals=k + 1,
                absolute_angle=abs(angle),
                low_loss_arc=arc,
                low_loss_steps=visits,
                final_J=abs(cross),
            ),
            trace=trace,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for speed in (0.0, 0.01):
        for seed in range(70, 80):
            for arm in ARMS:
                run(arm, seed, speed)
        print("completed", speed, flush=True)
