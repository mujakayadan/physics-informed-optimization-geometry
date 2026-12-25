"""Independent Fashion replication after the split-batch averaging result."""

import gc
import json
from pathlib import Path

import torch
from benchmark_residual import (
    ROOT,
    OUT,
    digest,
    environment,
    hashes,
    load_data,
    save,
    train,
)


def main():
    full = load_data("fashion", True)
    ids = torch.randperm(len(full[1]), generator=torch.Generator().manual_seed(9103))
    split = len(ids) // 10
    data = tuple(t[ids[split:]] for t in full)
    valid = tuple(t[ids[:split]] for t in full)
    test = load_data("fashion", False)
    del full
    arms = ["AdamW", "guide", "average"]
    for j in range(10):
        i = j % 3
        for arm in arms[i:] + arms[:i]:
            path = OUT / "confirmation" / f"{arm}-{12200 + j}.json"
            template = json.loads((OUT / "fashion" / f"{arm}-12100.json").read_text())
            cfg = template["config"]
            cfg.update(seed=12200 + j, phase="confirmation")
            paths = [
                (ROOT / name.replace(chr(92), "/")).resolve() for name in cfg["code"]
            ]
            if any(not p.is_relative_to(ROOT) or p.suffix != ".py" for p in paths):
                raise ValueError("Unexpected input")
            cfg["code"] = hashes(*paths, Path(__file__).resolve())
            if path.exists():
                if json.loads(path.read_text())["hash"] != digest(cfg):
                    raise RuntimeError("Protocol changed")
                continue
            for attempt in range(2):
                try:
                    result = train(cfg, data, valid, test)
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
            print(cfg["seed"], arm, result["metrics"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    main()
