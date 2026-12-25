"""Generate tidy per-seed, aggregate and paired data. Divergences retain explicit flags."""

import itertools
import json
import math
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import t

from audit import leaves
from records import OUT, save


def records():
    for file in sorted((OUT / "reproduction").glob("[123]*-*.json")):
        d = json.loads(file.read_text())
        tag = d["config"]["suite"]
        for key, rows in leaves(d["results"]):
            if tag == "1b":
                task, arm = key
            else:
                arm, *suffix = key
                task = "/".join([tag, *suffix])
            for row in rows:
                yield dict(
                    phase="reproduction", task=task, arm=arm, hash=d["hash"], **row
                )
    native = OUT / "bridge_default.json"
    if native.exists():
        record = json.loads(native.read_text())
        for (suite, arm), rows in leaves(record["results"]):
            for row in rows:
                yield dict(
                    phase="replay",
                    task=suite.removeprefix("suite_"),
                    arm=arm,
                    hash=record["hash"],
                    **row,
                )
    for replay in sorted((OUT / "replay").glob("*.json")):
        record = json.loads(replay.read_text())
        for (arm, rate), rows in leaves(record["results"]):
            for row in rows:
                yield dict(
                    phase="replay",
                    task=record["config"]["suite"] + "/" + rate,
                    arm=arm,
                    hash=record["hash"],
                    **row,
                )
    for folder in ("synthetic", "training", "language"):
        for file in sorted((OUT / folder).rglob("*.json")):
            d = json.loads(file.read_text())
            if "metrics" not in d:
                continue
            c = d["config"]
            arm = c["arm"]
            if c["phase"] == "tune":
                arm += f"_{c['lr']:g}"
            if c["phase"] == "evaluation" and not d["metrics"]["diverged"]:
                other = "AdamW" if arm == "orbital" else "orbital"
                sibling = (
                    list(file.parent.glob(f"{other}-{c['seed']}-*.json"))
                    if folder == "training"
                    else [file.with_name(f"{other}-{c['seed']}.json")]
                )
                if len(sibling) == 1 and sibling[0].exists():
                    other_run = json.loads(sibling[0].read_text())
                    if not other_run["metrics"]["diverged"]:
                        budget = min(
                            d["trace"][-1]["seconds"], other_run["trace"][-1]["seconds"]
                        )
                        inside = [r for r in d["trace"] if r["seconds"] <= budget]
                        if inside:
                            d["metrics"].update(
                                equal_seconds=budget,
                                equal_epochs=len(inside),
                                equal_val_acc=inside[-1]["val_acc"],
                            )
            yield dict(
                phase=c["phase"],
                task=c["task"],
                arm=arm,
                seed=c["seed"],
                hash=d["hash"],
                rate=c.get("lr", c.get("mult")),
                **d["metrics"],
            )


@lru_cache(maxsize=32)
def cutoff(n):
    return float(t.ppf(0.975, n - 1))


def summary(values):
    n = len(values)
    if not n:
        return dict(n_finite=0)
    mean = float(np.mean(values))
    result = dict(n_finite=n, mean=mean, median=float(np.median(values)))
    if n > 1:
        sd = float(np.std(values, ddof=1))
        half = cutoff(n) * sd / math.sqrt(n)
        result.update(sd=sd, low=mean - half, high=mean + half)
    return result


def paired(delta):
    values = delta.to_numpy(dtype=float)
    info = summary(values)
    if 1 < len(values) <= 10:
        signs = np.array(list(itertools.product([-1, 1], repeat=len(values))))
        p = np.mean(
            abs(signs @ values) >= abs(values.sum()) - 1e-14 * abs(values).sum()
        )
        info["sign_flip_p"] = float(p)
    return info | dict(
        differences=json.dumps({int(i): float(x) for i, x in delta.items()})
    )


def summarize():
    data = pd.DataFrame(records()).sort_values(["phase", "task", "arm", "seed"])
    data["diverged"] = data.diverged.eq(True)
    data["log10_loss"] = np.log10(
        data.final_loss.where(data.final_loss >= 0).clip(lower=1e-30)
    )
    caps = {"rosenbrock_2d": 3000, "rosenbrock_10d": 3500, "saddle_ravine_10d": 2000}
    failures = data.diverged & data.steps_to_target.notna()
    caps_by_run = data.task.map(caps).fillna(0).astype(int)
    caps_by_run[data.phase == "geometry"] = 1000
    caps_by_run[data.phase == "screen"] = 750
    data.loc[failures, "steps_to_target"] = caps_by_run[failures]
    data["success"] = data.reached_target.where(
        data.reached_target.notna(), ~data.diverged
    ).astype(bool)
    keys = ["phase", "task", "arm"]
    metrics = sorted(
        set(data)
        - set(keys + ["seed", "hash", "success", "diverged", "reached_target", "rate"])
    )
    if data.duplicated([*keys, "seed"]).any():
        raise RuntimeError("duplicate observation")
    totals, contrasts = [], []
    for (phase, task), group in data.groupby(keys[:2]):
        arms = {name: rows.set_index("seed") for name, rows in group.groupby("arm")}
        for arm, rows in arms.items():
            desc = dict(
                phase=phase,
                task=task,
                arm=arm,
                n=len(rows),
                failed=int(rows.diverged.sum()),
                succeeded=int(rows.success.sum()),
            )
            reference = (
                "SGD+Momentum" if arm.startswith(("HB-", "VelLorentz")) else "AdamW"
            )
            if phase in ("rates", "sensitivity"):
                reference += arm[arm.rfind("_") :]
            if phase == "ring":
                reference = "heavy"
            if task.startswith("3") and "AdamW" not in arms:
                reference = "Adam" if "Adam" in arms else "SGD"
            if task == "1a":
                reference = "gamma_0.0"
            if phase == "screen":
                reference = "strength_0.0"
            if phase == "tune":
                reference = "AdamW_" + arm.rsplit("_", 1)[-1]
            base = arms.get(reference)
            if phase == "historical":
                base = (
                    data[
                        (data.phase == "reproduction")
                        & (data.task == "1c")
                        & (data.arm == "AdamW")
                    ]
                    .set_index("seed")
                    .assign(
                        test_acc=lambda df: df.val_acc, test_loss=lambda df: df.val_loss
                    )
                )
            for metric in metrics:
                if rows[metric].isna().all():
                    continue
                eligible = metric in (
                    "steps_to_target",
                    "wall_ms",
                    "total_sec",
                    "grad_evals",
                    "sec_per_epoch",
                    "wall_sec",
                )
                values = rows[metric] if eligible else rows[metric][~rows.diverged]
                totals.append(
                    dict(
                        **desc,
                        metric=metric,
                        **summary(values.dropna().to_numpy(float)),
                    )
                )
                if (
                    base is None
                    or arm == reference
                    or metric not in base
                    or (phase == "historical" and metric in ("val_loss", "val_acc"))
                    or base[metric].isna().all()
                ):
                    continue
                control = base[metric] if eligible else base[metric][~base.diverged]
                diff = (values - control).dropna()
                contrasts.append(
                    dict(**desc, reference=reference, metric=metric, **paired(diff))
                )
    for name, frame in [
        ("seeds", data),
        ("summary", pd.DataFrame(totals)),
        ("paired", pd.DataFrame(contrasts)),
    ]:
        frame.to_csv(OUT / f"{name}.csv", index=False)
        save(OUT / f"{name}.json", frame.to_dict(orient="records"))
    print(data.groupby("phase").size().to_string())


if __name__ == "__main__":
    summarize()
