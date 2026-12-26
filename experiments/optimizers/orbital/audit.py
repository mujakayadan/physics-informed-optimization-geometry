"""Pair each fresh record with the archived run on the exact same seed."""

import csv
import json
import math
from pathlib import Path

from records import OUT, clean

ARCHIVE = Path(__file__).resolve().parents[1] / "results"


def leaves(obj, keys=()):
    if "per_seed" in obj:
        yield keys, obj["per_seed"]
    else:
        for k, v in obj.items():
            yield from leaves(v, keys + (k,))


def audit():
    rows = []
    native = OUT / "bridge_default.json"
    extra = json.loads(native.read_text())["results"] if native.exists() else {}
    for file in ("exp1_magnetic", "exp2_symplectic_flaso", "exp3_foliation_bridge"):
        for name, archived in json.loads(
            (ARCHIVE / f"{file}.json").read_text()
        ).items():
            if not name.startswith("suite_"):
                continue
            tag = (
                name.removeprefix("suite_")
                if name.startswith("suite_3")
                else name.split("_")[1]
            )
            originals = {
                (key, r["seed"]): clean(r)
                for key, values in leaves(archived)
                for r in values
            }
            checked = 0
            runs = [
                (tag, json.loads(path.read_text())["results"])
                for path in sorted((OUT / "reproduction").glob(f"{tag}-*.json"))
            ]
            if name in extra:
                runs.append((tag + "_default", extra[name]))
            for label, fresh in runs:
                for key, values in leaves(fresh):
                    for r in values:
                        old = originals[key, r["seed"]]
                        checked += int(label == tag)
                        for field, v in r.items():
                            if field == "seed":
                                continue
                            before = old[field]
                            delta = None if v is None or before is None else v - before
                            equal = before == v or (
                                delta is not None
                                and math.isclose(
                                    before, v, abs_tol=1e-14, rel_tol=1e-10
                                )
                            )
                            rows.append(
                                dict(
                                    suite=label,
                                    cell="/".join(key),
                                    seed=r["seed"],
                                    metric=field,
                                    archive=before,
                                    fresh=v,
                                    delta=delta,
                                    match=equal,
                                )
                            )
            mismatch = sum(
                not r["match"]
                for r in rows
                if r["suite"] == tag
                and r["metric"]
                not in ("wall_ms", "wall_sec", "sec_per_epoch", "total_sec")
            )
            print(
                tag,
                checked,
                "of",
                len(originals),
                "non-time fields differing:",
                mismatch,
            )
    if rows:
        with (OUT / "reproduction.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def compare_stress_orders():
    """Match the archival run and the two local orders on arm, rate and seed."""
    source = ARCHIVE / "exp2_symplectic_flaso.json"
    archive = json.loads(source.read_text())
    rows = []
    for path in sorted((OUT / "replay").glob("*.json")):
        data = json.loads(path.read_text())
        tag = data["config"]["suite"]
        published = archive[f"suite_{tag}_{path.stem}"]
        separate = {}
        for seed in data["config"]["seeds"]:
            result = OUT / "reproduction" / f"{tag}-{seed}.json"
            separate[seed] = json.loads(result.read_text())["results"]
        for (arm, rate), records in leaves(data["results"]):
            original = {r["seed"]: r for r in published[arm][rate]["per_seed"]}
            for replay in records:
                seed = replay["seed"]
                (first,) = separate[seed][arm][rate]["per_seed"]
                if first["seed"] != seed:
                    raise ValueError(f"Unexpected seed in {tag}/{arm}/{rate}")
                row = dict(suite=tag, arm=arm, rate=rate, seed=seed)
                for label, run in (
                    ("archive", original[seed]),
                    ("seed_first", first),
                    ("arm_first", replay),
                ):
                    for metric in ("diverged", "val_acc", "val_loss"):
                        row[f"{label}_{metric}"] = clean(run[metric])
                rows.append(row)
    if rows:
        with (OUT / "stress_orders.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    audit()
    compare_stress_orders()
