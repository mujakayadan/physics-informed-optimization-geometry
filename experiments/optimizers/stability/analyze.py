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
ARMS = ("AdamW", "average", "short", "stable")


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
    task, arm, seed = c["task"], c["arm"], c["seed"]
    epochs = 15 if task == "cifar10" else 6
    steps = 88 if task == "cifar10" else 106
    m = obj["metrics"]
    probes = obj["probes"]
    if (
        c["split"],
        c["indices"],
        c["cap"],
        c["horizon"],
        c["judge_size"],
        c["batch"],
        c["reference_size"],
    ) != (9103, [4, 48], 0.15, 12 if arm == "stable" else 3, 512, 512, 128):
        raise ValueError(path)
    if (
        m["steps"] != steps * epochs
        or len(obj["trace"]) != epochs
        or not all(np.isfinite(v) for v in m.values())
    ):
        raise ValueError(path)
    expected = (
        [(e, j) for e in range(1, epochs + 1) for j in (4, 48)]
        if arm in ARMS[2:]
        else []
    )
    if [(r["epoch"], r["index"]) for r in probes] != expected:
        raise ValueError(path)
    audit = []
    for r in probes:
        a = np.array([0.0, *r["early"]])
        b = np.array([0.0, *r.get("late", r["early"])])
        choice = int(np.minimum(a, b).argmax())
        if (
            r["choice"] != choice
            or r["accepted"] != (choice != 0)
            or not np.isfinite([a, b]).all()
        ):
            raise ValueError(path)
        if arm != "stable":
            continue
        held = np.array([[0.0, *r[f"held{lag}"]] for lag in (3, 12, 24)]).T
        if held.shape != (3, 3) or not np.isfinite(held).all():
            raise ValueError(path)
        worst = held[:, :2].min(1)
        err = np.max(np.abs(held[:, :2] - np.stack((a, b), axis=1)))
        if worst.max() - worst[choice] > 2 * err + 1e-12:
            raise ArithmeticError("Regret bound exceeded")
        for policy, options in [
            ("stable", [choice]),
            ("short", [a.argmax()]),
            ("random", [1, 2]),
        ]:
            g = held[options]
            audit.append(
                dict(
                    task=task,
                    seed=seed,
                    epoch=r["epoch"],
                    index=r["index"],
                    policy=policy,
                    coverage=float(options[0] != 0),
                    persistent=(g > 0).all(1).mean(),
                    both=(g[:, :2] > 0).all(1).mean(),
                    at24=(g[:, 2] > 0).mean(),
                    gain3=g[:, 0].mean(),
                    gain12=g[:, 1].mean(),
                    gain24=g[:, 2].mean(),
                    worst=g.min(1).mean(),
                    minimum12=g[:, :2].min(1).mean(),
                    beyond_tol=(g > 1e-6).all(1).mean(),
                )
            )
    if probes:
        m.update(
            max_norm_error=max(r["energy"] for r in probes),
            lapse=np.mean([r["lapse"] for r in probes]),
        )
    return dict(task=task, arm=arm, seed=seed, hash=obj["hash"], **m), audit


def paired(x):
    x = np.asarray(x, dtype=float)
    if len(x) != 10 or not np.isfinite(x).all():
        raise ValueError("Missing seed")
    half = t.ppf(0.975, 9) * x.std(ddof=1) / np.sqrt(10)
    signs = np.array(list(itertools.product([-1, 1], repeat=10)))
    return dict(
        mean=x.mean(),
        lo=x.mean() - half,
        hi=x.mean() + half,
        higher=(x > 0).sum(),
        tied=(x == 0).sum(),
        lower=(x < 0).sum(),
        sign_p=(abs(signs @ x) >= abs(x.sum()) - 1e-12).mean(),
    )


def summarize(task):
    rows, audit = [], []
    for path in sorted((OUT / task).glob("*.json")):
        row, forks = read_run(path)
        rows.append(row)
        audit.extend(forks)
    data = pd.DataFrame(rows)
    if (
        len(data) != 40
        or not data.task.eq(task).all()
        or set(zip(data.arm, data.seed))
        != set(itertools.product(ARMS, range(15000, 15010)))
    ):
        raise ValueError("Incomplete grid")
    pairs = []
    for metric in ("test_acc", "test_loss", "seconds"):
        table = data.pivot(index="seed", columns="arm", values=metric)
        for control in ARMS[:-1]:
            diff = table.stable - table[control]
            if metric == "test_acc":
                diff = (100 * diff).round(10)
            pairs.append(
                dict(
                    task=task,
                    metric="accuracy_pp" if metric == "test_acc" else metric,
                    control=control,
                    **paired(diff),
                )
            )
    probes = pd.DataFrame(audit)
    estimates = []
    grouping = probes.groupby(["policy", "seed"]).mean(numeric_only=True)
    grouping["precision"] = grouping.persistent / grouping.coverage
    for metric in [
        "precision",
        "coverage",
        "persistent",
        "both",
        "at24",
        "gain3",
        "gain12",
        "gain24",
        "worst",
        "minimum12",
        "beyond_tol",
    ]:
        table = grouping[metric].unstack("policy")
        for control in ["random", "short"]:
            diff = table.stable - table[control]
            estimates.append(
                dict(task=task, metric=metric, control=control, **paired(diff))
            )
    return data, pd.DataFrame(pairs), probes, pd.DataFrame(estimates)


if __name__ == "__main__":
    tables = [summarize(task) for task in ("fashion", "cifar10")]
    for name, frames in zip(
        ["runs", "paired", "audits", "persistence"], zip(*tables), strict=True
    ):
        pd.concat(frames, ignore_index=True).to_csv(OUT / f"{name}.csv", index=False)
