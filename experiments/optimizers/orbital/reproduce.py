"""Call the published functions with their exact seeds, one complete seed at a time."""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from records import OUT, ROOT, digest, environment, hashes, save

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import exp0_invariants as checks
import exp1_magnetic as magnetic
import exp2_symplectic_flaso as symplectic
import exp3_foliation_bridge as bridge

DEST = OUT / "reproduction"
SUITES = {
    "3a_areal": (bridge.run_chart_discovery_suite, 5, {"chart": "areal", "n_steps": 800}),
    "3a_gp": (bridge.run_chart_discovery_suite, 5, {"chart": "gullstrand_painleve", "n_steps": 800}),
    "3b_neural": (bridge.run_suite_3b_neural_metric, 5, {"n_steps": 400}),
    "1a": (magnetic.run_suite_1a_langevin, 5, {}),
    "1b": (magnetic.run_suite_1b_potentials, 5, {}),
    "2a": (symplectic.run_suite_2a_quadratic, 5, {}),
    "1c": (magnetic.run_suite_1c_cifar10, 3, {"epochs": 15}),
    "2b": (symplectic.run_suite_2b_fashion, 3, {"epochs": 6}),
    "2c": (symplectic.run_suite_2c_cifar, 3, {"epochs": 6}),
}


def run(name):
    fn, count, options = SUITES[name]
    neural = "epochs" in options
    if neural and not torch.cuda.is_available():
        raise RuntimeError("Reproduction requires CUDA")
    for seed in range(count):
        config = dict(suite=name, seed=seed, options=options, function=fn.__name__,
                      code=hashes(Path(fn.__code__.co_filename), ROOT / "src/optimizers.py"))
        path = DEST / f"{name}-{seed}.json"
        if path.exists():
            if json.loads(path.read_text())["hash"] != digest(config):
                raise RuntimeError(f"Configuration mismatch for {path}")
            continue
        for attempt in range(2):
            if neural:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            try:
                result = fn(seeds=[seed], **options)
            except torch.cuda.OutOfMemoryError:
                save(DEST / f"oom-{name}-{seed}-{attempt}.json", config)
                if attempt:
                    raise
            else:
                save(path, dict(config=config, hash=digest(config), environment=environment(),
                                elapsed=time.perf_counter()-start, results=result,
                                peak_bytes=torch.cuda.max_memory_allocated() if neural else None))
                break
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suites", choices=["0", *SUITES], nargs="+")
    torch.set_num_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    for name in parser.parse_args().suites:
        if name == "0":
            checks.RESULTS_DIR = DEST
            checks.verify_all()
        else:
            run(name)
