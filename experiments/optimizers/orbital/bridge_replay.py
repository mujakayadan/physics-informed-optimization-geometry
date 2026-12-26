"""Run the published metric-recovery entry point with its native threading defaults."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from records import OUT, ROOT, digest, environment, hashes, save
from reproduce import bridge


def run():
    config = dict(
        suite="3",
        seeds=list(range(5)),
        threads=torch.get_num_threads(),
        code=hashes(
            Path(__file__).resolve(),
            Path(bridge.__file__),
            ROOT / "src/optimizers.py",
        ),
    )
    result = OUT / "bridge_default.json"
    if result.exists():
        if json.loads(result.read_text())["hash"] != digest(config):
            raise RuntimeError("Default-thread replay configuration differs")
        return
    with TemporaryDirectory() as folder:
        bridge.RESULTS_DIR = Path(folder)
        bridge.main()
        payload = json.loads((bridge.RESULTS_DIR / "exp3_foliation_bridge.json").read_text())
    save(
        result,
        dict(
            config=config,
            hash=digest(config),
            environment=environment(),
            elapsed=payload.pop("total_wall_sec"),
            results=payload,
        ),
    )


if __name__ == "__main__":
    run()
