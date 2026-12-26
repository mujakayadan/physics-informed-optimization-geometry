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
ARMS = ("AdamW", "average", "immediate", "lookahead")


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
        c["horizon"],
        c["interval"],
        c["judge_size"],
        c["blend"],
        c["batch"],
        c["reference_size"],
    ) != (9103, 3 if arm == "lookahead" else 0, 16, 512, 0.15, 512, 128):
        raise ValueError(path)
    if (
        m["steps"] != steps * epochs
        or len(obj["trace"]) != epochs
        or not all(np.isfinite(v) for v in m.values())
    ):
        raise ValueError(path)
    expected = (
        [(e, j) for e in range(1, epochs + 1) for j in range(4, steps - 12, 16)]
        if arm in ARMS[2:]
        else []
    )
    if [(r["epoch"], r["index"]) for r in probes] != expected:
        raise ValueError(path)
    audit = []
    for r in probes:
        if not all(np.isfinite(x) for x in r.values()) or r["accepted"] != (
            r["predicted"] > 0
        ):
            raise ValueError(path)
        if arm == "lookahead" and r["index"] in (4, 52):
            for lag in [3, 12]:
                benefit = r[f"gain{lag}"]
                hit = benefit > 0
                take = r["accepted"]
                now = r["now"] > 0
                audit.append(
                    dict(
                        task=task,
                        seed=seed,
                        epoch=r["epoch"],
                        index=r["index"],
                        lag=lag,
                        predicted=r["predicted"],
                        now=r["now"],
                        gain=benefit,
                        take=take,
                        correct=int(take == hit),
                        immediate=int(now == hit),
                        always=int(hit),
                        never=int(not hit),
                        selected=benefit if take else 0.0,
                        instant_gain=benefit if now else 0.0,
                        regret=max(0.0, benefit) - (benefit if take else 0.0),
                        error=abs(r["predicted"] - benefit),
                    )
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
        != set(itertools.product(ARMS, range(14000, 14010)))
    ):
        raise ValueError("Incomplete grid")
    pairs = []
    for metric in ("test_acc", "test_loss", "seconds"):
        table = data.pivot(index="seed", columns="arm", values=metric)
        for control in ARMS[:-1]:
            diff = table.lookahead - table[control]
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
    if (probes.regret > probes.error + 1e-12).any():
        raise ArithmeticError("Regret exceeds score error")
    estimates = []
    for lag, group in probes.groupby("lag"):
        by_seed = group.groupby("seed").mean(numeric_only=True)
        for metric in [
            "correct",
            "always",
            "never",
            "immediate",
            "selected",
            "instant_gain",
            "regret",
            "error",
            "gain",
        ]:
            estimates.append(
                dict(task=task, lag=lag, metric=metric, **paired(by_seed[metric]))
            )
        for metric in ["always", "never", "immediate"]:
            estimates.append(
                dict(
                    task=task,
                    lag=lag,
                    metric="vs_" + metric,
                    **paired(by_seed.correct - by_seed[metric]),
                )
            )
        estimates.append(
            dict(
                task=task,
                lag=lag,
                metric="gain_vs_immediate",
                **paired(by_seed.selected - by_seed.instant_gain),
            )
        )
    keys = ["task", "seed", "epoch", "index"]
    early = probes[probes.lag == 3].set_index(keys)
    late = probes[probes.lag == 12].set_index(keys)
    persistence = early[["take", "predicted", "now"]].assign(
        gain3=early.gain,
        gain12=late.gain,
        proxy_error=early.error,
        endpoint_drift=(late.gain - early.gain).abs(),
        sign_flip=(early.gain > 0) != (late.gain > 0),
        retained=(early.gain > 0) & (late.gain > 0),
    )
    if not (
        late.error <= persistence.proxy_error + persistence.endpoint_drift + 1e-12
    ).all():
        raise ArithmeticError("Invalid error decomposition")
    return (
        data,
        pd.DataFrame(pairs),
        probes,
        pd.DataFrame(estimates),
        persistence.reset_index(),
    )


if __name__ == "__main__":
    tables = [summarize(task) for task in ("fashion", "cifar10")]
    for name, frames in zip(
        ["runs", "paired", "forks", "prediction", "persistence"],
        zip(*tables),
        strict=True,
    ):
        pd.concat(frames, ignore_index=True).to_csv(OUT / f"{name}.csv", index=False)
