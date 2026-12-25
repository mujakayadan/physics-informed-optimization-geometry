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
ARMS = ("AdamW", "average", "shrink", "mirror", "guide")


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
    m = obj["metrics"]
    if not m["diverged"]:
        expected_steps = {"fashion": 636, "cifar10": 1320}[c["task"]]
        if m["steps"] != expected_steps or len(obj["trace"]) != c["epochs"]:
            raise ValueError(path)
        if c["arm"] in ARMS[2:] and m["primary_error"] > 1e-5:
            raise ArithmeticError("Excessive slope error")
        if c["arm"] == "guide":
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
    confirmation = task == "confirmation"
    arms = ("AdamW", "average", "guide") if confirmation else ARMS
    seeds = range(12200, 12210) if confirmation else range(12100, 12105)
    expected = set(itertools.product(arms, seeds))
    if (
        len(data) != len(expected)
        or set(zip(data.arm, data.seed)) != expected
        or not data.task.eq("fashion" if confirmation else task).all()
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
    ):
        table = valid[metric].unstack("arm").reindex(columns=arms)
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
            delta = (table.guide - table[control]).dropna()
            if len(delta) > 1:
                signs = np.array(list(itertools.product([-1, 1], repeat=len(delta))))
                p = (abs(signs @ delta.to_numpy()) >= abs(delta.sum()) - 1e-12).mean()
                pairs.append(
                    dict(
                        task=task,
                        metric=metric,
                        control=control,
                        sign_p=p,
                        changes=delta.to_json(double_precision=15),
                        **describe(delta),
                    )
                )
    return data, pd.DataFrame(summaries), pd.DataFrame(pairs)


if __name__ == "__main__":
    sets = [summarize(task) for task in ("fashion", "cifar10", "confirmation")]
    for name, frames in zip(("runs", "summary", "paired"), zip(*sets)):
        result = pd.concat(frames, ignore_index=True)
        result.to_csv(OUT / f"{name}.csv", index=False)
        result.to_json(
            OUT / f"{name}.json", orient="records", indent=2, double_precision=15
        )
