"""Repeat both stress tests in the published arm-major order, keeping the GPU process alive."""

import json
import time
from pathlib import Path

import torch

from records import HERE, ROOT, OUT, digest, environment, hashes, save
from reproduce import SUITES


def replay(tag, filename):
    function, count, options = SUITES[tag]
    cfg = dict(
        suite=tag,
        seeds=list(range(count)),
        options=options,
        function=function.__name__,
        code=hashes(
            Path(__file__).resolve(),
            HERE / "reproduce.py",
            HERE.parent / "exp2_symplectic_flaso.py",
            ROOT / "src/optimizers.py",
        ),
    )
    path = OUT / "replay" / filename
    if path.exists():
        if json.loads(path.read_text())["hash"] != digest(cfg):
            raise RuntimeError("Replay configuration changed")
        return
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    results = function(seeds=cfg["seeds"], **options)
    save(
        path,
        dict(
            config=cfg,
            hash=digest(cfg),
            environment=environment(),
            elapsed=time.perf_counter() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            results=results,
        ),
    )


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("Stress test replay requires CUDA")
    torch.set_num_threads(1)
    replay("2b", "fashion.json")
    replay("2c", "cifar.json")
