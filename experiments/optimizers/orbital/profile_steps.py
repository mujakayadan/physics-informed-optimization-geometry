"""Isolated eager CUDA optimizer timings, excluding gradient computation and I/O."""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path
from time import perf_counter

import torch

from records import OUT, ROOT, digest, environment, hashes, save

sys.path.insert(0, str(ROOT))
from src.orbital import OrbitalAdamW

METHODS = {
    "AdamW": {},
    "zero": {"strength": 0.0},
    "angular": {"strength": 0.25},
    "matched": {"strength": 0.25, "mode": "matched"},
}

PROTOCOL = {
    "coordinates": 2**20,
    "tensor_counts": [1, 8],
    "dtype": "float32",
    "seeds": [50, 51, 52, 53, 54],
    "lr": 0.002,
    "weight_decay": 0.01,
    "warmup": 6,
    "steps": 20,
    "methods": METHODS,
}


def _measure(method: str, count: int, seed: int) -> dict:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    vectors = torch.randn(
        (3, count, PROTOCOL["coordinates"] // count), dtype=torch.float32,
        device="cuda", generator=generator,
    )
    params = [torch.nn.Parameter(x) for x in vectors[0]]
    gradients = [list(x.unbind()) for x in vectors[1:]]
    cls = torch.optim.AdamW if method == "AdamW" else OrbitalAdamW
    optimizer = cls(
        params, lr=PROTOCOL["lr"], weight_decay=PROTOCOL["weight_decay"], **METHODS[method],
    )

    def advance(i: int) -> None:
        for p, g in zip(params, gradients[i % 2], strict=True):
            p.grad = g
        optimizer.step()

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    baseline = torch.cuda.memory_allocated()
    for i in range(PROTOCOL["warmup"]):
        advance(i)
    end.record()
    end.synchronize()
    torch.cuda.reset_peak_memory_stats()
    n = PROTOCOL["steps"]
    t0 = perf_counter()
    start.record()
    for i in range(n):
        advance(i)
    end.record()
    queued = perf_counter()
    end.synchronize()
    finished = perf_counter()
    peak = torch.cuda.max_memory_allocated() - baseline
    state_bytes = sum(
        t.numel() * t.element_size()
        for state in optimizer.state.values() for t in state.values()
        if isinstance(t, torch.Tensor) and t.is_cuda
    )
    return dict(
        method=method, tensor_count=count, seed=seed, diverged=not bool(torch.isfinite(vectors[0]).all()),
        event_ms=start.elapsed_time(end) / n, wall_ms=(finished - t0) * 1000 / n,
        enqueue_ms=(queued - t0) * 1000 / n, state_bytes=state_bytes,
        peak_extra_bytes=peak,
    )


def _stats(values: list[float]) -> dict:
    n = len(values)
    if n != 5:
        raise ValueError("The 95% t critical value assumes five trials")
    mean, sd = statistics.mean(values), statistics.stdev(values)
    half = 2.7764451051977987 * sd / math.sqrt(n)
    return dict(n=n, mean=mean, sd=sd, median=statistics.median(values), ci95=[mean - half, mean + half])


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for count in PROTOCOL["tensor_counts"]:
        group = {(r["method"], r["seed"]): r for r in rows if r["tensor_count"] == count}
        for method in METHODS:
            trials = [group[method, seed] for seed in PROTOCOL["seeds"]]
            failures = sum(r["diverged"] for r in trials)
            entry = dict(method=method, tensor_count=count, diverged=failures, finite=len(trials) - failures)
            for key in ("event_ms", "wall_ms", "enqueue_ms", "state_bytes", "peak_extra_bytes"):
                values = [r[key] for r in trials]
                differences = [r[key] - group["AdamW", r["seed"]][key] for r in trials]
                entry[key] = dict(**_stats(values), paired=differences, vs_adamw=_stats(differences))
            summary.append(entry)
    return summary


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("the optimizer profiling protocol requires CUDA")
    target = OUT / "profile_steps.json"
    config = dict(
        **PROTOCOL, code=hashes(Path(__file__).resolve(), ROOT / "src/orbital.py"),
        gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
    )
    fingerprint = digest(config)
    provenance = environment()
    rows = []
    if target.exists():
        saved = json.loads(target.read_text(encoding="utf8"))
        if saved["hash"] != fingerprint:
            raise RuntimeError(f"conflicting profile at {target}")
        rows = saved["trials"]
        provenance = saved["environment"]
    done = {(r["tensor_count"], r["seed"], r["method"]) for r in rows}
    for count in PROTOCOL["tensor_counts"]:
        for seed in PROTOCOL["seeds"]:
            order = list(METHODS)
            random.Random(seed).shuffle(order)
            for method in order:
                if (count, seed, method) not in done:
                    rows.append(_measure(method, count, seed))
                    save(target, dict(config=config, hash=fingerprint, environment=provenance, trials=rows))
    save(target, dict(config=config, hash=fingerprint, environment=provenance, trials=rows, summary=summarize(rows)))


if __name__ == "__main__":
    main()

