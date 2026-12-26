"""Fail closed on missing seed records, mixed source versions and control mismatches."""

import argparse
import hashlib
from functools import cache
import json

from records import OUT, ROOT, digest, save

EXPECTED = {
    "screen": 128,
    "ravine": 120,
    "ring": 100,
    "geometry": 36,
    "main": 390,
    "rates": 96,
    "tuned": 60,
    "confirm": 175,
    "diagnostics": 600,
    "sensitivity": 240,
}


def load(path):
    data = json.loads(path.read_text(encoding="utf8"))
    cfg = data["config"]
    if digest(cfg) != data["hash"]:
        raise ValueError(f"Bad config fingerprint: {path}")
    check_sources(cfg["code"], path)
    return data


def check_sources(code, path):
    for name, expected in code.items():
        source = (ROOT / name.replace(chr(92), "/")).resolve()
        if not source.is_relative_to(ROOT) or source.suffix != ".py":
            raise ValueError("Invalid source reference")
        raw, canonical = digest_source(source)
        if raw != expected and portable.get(expected) != canonical:
            raise ValueError(f"Source file differs: {source} in {path}")


@cache
def digest_source(source):
    payload = source.read_bytes()
    raw = hashlib.sha256(payload).hexdigest()
    lf = hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest()
    fingerprints[raw] = lf
    return raw, lf


# Git can convert checkout line endings. Preserve both hashes for the recorded source bytes.
manifest = OUT / "source_fingerprints.json"
portable = json.loads(manifest.read_text()) if manifest.exists() else {}
fingerprints = {}


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def verify_synthetic():
    for phase, n in EXPECTED.items():
        paths = sorted((OUT / "synthetic" / phase).glob("*/*.json"))
        require(len(paths) == n, f"{phase} expected {n}, found {len(paths)}")
        seen = set()
        for path in paths:
            record = load(path)
            cfg = record["config"]
            key = cfg["task"], cfg["arm"], cfg["seed"]
            require(key not in seen and cfg["phase"] == phase, path)
            seen.add(key)
            m = record["metrics"]
            if not m["diverged"]:
                require(
                    m["grad_evals"]
                    == (
                        cfg["options"]["total_steps"]
                        if phase == "ring"
                        else cfg["steps"]
                    )
                    and m["final_loss"] is not None,
                    path,
                )
            if phase == "main" and cfg["arm"] in ("zero", "track", "Adam", "AdamW"):
                ref = load(OUT / "reproduction" / f"1b-{cfg['seed']}.json")
                base = ref["results"][cfg["task"]]["AdamW"]["per_seed"][0]
                for field in (
                    "diverged",
                    "steps_to_target",
                    "reached_target",
                    "final_loss",
                ):
                    require(
                        m[field] == base[field], (path, field, m[field], base[field])
                    )
        print(phase, len(seen), "checked")


def verify_dynamics():
    dynamics = json.loads((OUT / "dynamics.json").read_text())
    check_sources(dynamics["code"], OUT / "dynamics.json")
    for dtype, tol in (("torch.float32", 1e-4), ("torch.float64", 1e-12)):
        require(max(dynamics["errors"][dtype].values()) < tol, dtype)
    results = json.loads((OUT / "reproduction/exp0_invariants.json").read_text())
    require(results["skew_adjacent"]["cayley_norm_abs_err"] < 1e-12, "suite 0")
    contrasts = json.loads((OUT / "ravine_holm.json").read_text())
    require(len(contrasts) == 5, "ravine contrasts")
    for contrast in contrasts.values():
        require(len(contrast["differences"]) == 20, "ravine starts")
    print("dynamics, suite 0 and heavy-ball contrasts checked")


def verify_neural():
    bridge = load(OUT / "bridge_default.json")
    require(
        set(bridge["results"]) == {"suite_3a_areal", "suite_3a_gp", "suite_3b_neural"},
        "bridge",
    )
    for chart in bridge["results"].values():
        require(len(chart) == 7, "bridge arms")
        for cell in chart.values():
            require(
                [r["seed"] for r in cell["per_seed"]] == list(range(5)), "bridge seeds"
            )
    for name, tag, count in (("fashion", "2b", 120), ("cifar", "2c", 90)):
        replay = load(OUT / "replay" / f"{name}.json")
        cells = [
            cell for group in replay["results"].values() for cell in group.values()
        ]
        require(replay["config"]["suite"] == tag and len(cells) * 3 == count, name)
        for cell in cells:
            require([r["seed"] for r in cell["per_seed"]] == [0, 1, 2], tag)
        print(tag, count, "replay records checked")
    for suite, n in {
        "3a_areal": 5,
        "3a_gp": 5,
        "3b_neural": 5,
        "1a": 5,
        "1b": 5,
        "1c": 3,
        "2a": 5,
        "2b": 3,
        "2c": 3,
    }.items():
        for seed in range(n):
            load(OUT / "reproduction" / f"{suite}-{seed}.json")
    for task in ("cifar10", "fashion", "cifar100", "language", "classification"):
        vision = task not in ("language", "classification")
        folder = OUT / ("training" if vision else "language")
        entries = [load(p) for p in folder.rglob("*.json") if p.name != "freeze.json"]
        runs = [r for r in entries if r["config"]["task"] == task]
        final = [r for r in runs if r["config"]["phase"] == "evaluation"]
        pairs = {(r["config"]["seed"], r["config"]["arm"]) for r in final}
        require(
            len(final) == 10
            and pairs == {(i, a) for i in range(20, 25) for a in ("orbital", "AdamW")},
            task,
        )
        for r in final:
            if not r["metrics"]["diverged"]:
                require(
                    r["metrics"]["test_loss"] is not None
                    and r["metrics"]["test_acc"] is not None,
                    task,
                )
            if vision:
                freeze = json.loads((folder / task / "freeze.json").read_text())
                require(r["config"]["lr"] == freeze[r["config"]["arm"]], task)
        tune = [r for r in runs if r["config"]["phase"] == "tune"]
        require(len(tune) == (8 if task in ("fashion", "cifar10") else 0), task)
        for r in tune:
            require(
                r["config"]["seed"] in (10, 11) and "test_acc" not in r["metrics"], task
            )
        require(len(runs) == dict(cifar10=21, fashion=34).get(task, 10), task)
        print(task, len(runs), "checked")
    require(len(load(OUT / "profile_steps.json")["trials"]) == 40, "profiling")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    verify_synthetic()
    if not args.synthetic_only:
        verify_dynamics()
        verify_neural()
        if not manifest.exists():
            save(manifest, fingerprints)
