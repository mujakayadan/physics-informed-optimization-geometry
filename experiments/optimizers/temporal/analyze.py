"""Validate all runs, export individual outcomes and compute within-seed contrasts."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "results"
ARMS = ("AdamW", "average", "fixed", "matched", "adaptive")


PORTABLE = json.loads(
    (OUT.parents[1] / "orbital/results/source_fingerprints.json").read_text()
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_run(path):
    obj = json.loads(path.read_text())
    c = obj["config"]
    if sha(json.dumps(c, sort_keys=True).encode()) != obj["hash"]:
        raise ValueError(path)
    for name, expected in c["code"].items():
        source = (ROOT / name.replace(chr(92), "/")).resolve()
        if not source.is_relative_to(ROOT) or source.suffix != ".py":
            raise ValueError(name)
        lf = source.read_bytes().replace(b"\r\n", b"\n")
        if PORTABLE.get(expected, expected) not in (
            sha(lf),
            sha(lf.replace(b"\n", b"\r\n")),
        ):
            raise ValueError(f"Source mismatch in {name}")
    if (
        path.stem != f"{c['arm']}-{c['seed']}"
        or "RTX 5070" not in obj["environment"]["gpu"]
    ):
        raise ValueError(path)
    if (
        c["split"] != 9103
        or c["ema"] != 0.9
        or c["blend"] != 0.15
        or c["batch"] != 512
        or c["reference_size"] != 128
    ):
        raise ValueError(f"Invalid design {path}")
    m = obj["metrics"]
    if any(value is None or not np.isfinite(value) for value in m.values()):
        raise ValueError(f"Invalid metrics {path}")
    if not m["diverged"]:
        expected_steps = {"fashion": 636, "cifar10": 1320}[c["task"]]
        if m["steps"] != expected_steps or len(obj["trace"]) != c["epochs"]:
            raise ValueError(path)
        if c["arm"] in ARMS[2:] and m["primary_error"] > 1e-5:
            raise ArithmeticError("Excessive slope error")
        if c["arm"] in ARMS[2:]:
            weights = np.asarray([r["blend"] for r in obj["trace"]])
            if not (
                np.isfinite(weights).all()
                and weights.min() >= 0
                and weights.max() <= 0.150001
            ):
                raise ValueError("Invalid blend")
            m.update(
                mean_blend=weights.mean(),
                active=np.mean([r["active"] for r in obj["trace"]]),
            )
            if c["arm"] == "matched":
                adaptive = json.loads(
                    path.with_name(f"adaptive-{c['seed']}.json").read_text()
                )
                target = np.asarray([r["blend"] for r in adaptive["trace"]])
                m.update(budget_shortfall=np.abs(target - weights).sum() / target.sum())
            if len(obj["probes"]) != c["epochs"]:
                raise ValueError("Missing counterfactual")
            delta = [r["base"] - r["guided"] for r in obj["probes"]]
            m.update(probe_gain=np.mean(delta), probe_wins=sum(d > 0 for d in delta))
    return dict(task=c["task"], arm=c["arm"], seed=c["seed"], hash=obj["hash"], **m)


def describe(x):
    n = len(x)
    if n < 2:
        return dict(n=n)
    mean = x.mean()
    half = t.ppf(0.975, n - 1) * x.std() / np.sqrt(n)
    return dict(
        n=n, mean=mean, sd=x.std(), median=x.median(), lo=mean - half, hi=mean + half
    )


def summarize(task):
    data = pd.DataFrame(read_run(p) for p in sorted((OUT / task).glob("*.json")))
    arms = ARMS
    seeds = range(13000, 13010)
    expected = set(itertools.product(arms, seeds))
    if (
        len(data) != len(expected)
        or set(zip(data.arm, data.seed)) != expected
        or not data.task.eq(task).all()
    ):
        raise ValueError(f"Incomplete {task} grid")
    data["task"] = task
    valid = data[~data.diverged].set_index(["arm", "seed"])
    summaries = []
    pairs = []
    for metric in (
        "test_acc",
        "test_loss",
        "seconds",
        "peak_bytes",
        "residual_fraction",
        "reference_gain",
        "primary_error",
        "improved_fraction",
        "change_fraction",
        "probe_gain",
        "probe_wins",
        "mean_blend",
        "active",
        "budget_shortfall",
    ):
        table = valid[metric].unstack("arm").reindex(columns=arms)
        if metric == "test_acc":
            table *= 100
            metric = "accuracy_pp"
        for arm in arms:
            x = table[arm].dropna()
            if len(x):
                summaries.append(
                    dict(
                        task=task,
                        metric=metric,
                        arm=arm,
                        failed=int(data[data.arm == arm].diverged.sum()),
                        **describe(x),
                    )
                )
        for control in arms[:-1]:
            delta = (table.adaptive - table[control]).dropna()
            if metric == "accuracy_pp":
                delta = delta.round(10)
            if len(delta) > 1:
                signs = np.array(list(itertools.product([-1, 1], repeat=len(delta))))
                p = (abs(signs @ delta.to_numpy()) >= abs(delta.sum()) - 1e-12).mean()
                pairs.append(
                    dict(
                        task=task,
                        metric=metric,
                        control=control,
                        higher=int((delta > 0).sum()),
                        tied=int((delta == 0).sum()),
                        lower=int((delta < 0).sum()),
                        sign_p=p,
                        changes=delta.to_json(double_precision=15),
                        **describe(delta),
                    )
                )
    return data, pd.DataFrame(summaries), pd.DataFrame(pairs)


if __name__ == "__main__":
    sets = [summarize(task) for task in ("fashion", "cifar10")]
    for name, frames in zip(("runs", "summary", "paired"), zip(*sets)):
        result = pd.concat(frames, ignore_index=True)
        result.to_csv(OUT / f"{name}.csv", index=False)
        result.to_json(
            OUT / f"{name}.json", orient="records", indent=2, double_precision=15
        )
