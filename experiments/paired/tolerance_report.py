"""Verify the fixed-station follow-up from complete independent block traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..report import BASE, pack, save_report, unpack
from .report import _fraction, check_truth
from .tolerance import CAL, ECHO, FROZEN, METHODS, NULLS, TEST, gates, read, signature


def paired(a, b):
    # Paired empirical bootstrap of the three possible per-block differences.
    x = np.subtract(np.asarray(a, int), np.asarray(b, int))
    freq = np.bincount(x + 1, minlength=3) / len(x)
    draw = np.random.default_rng(44820).multinomial(len(x), freq, size=10000)
    interval = np.quantile((draw[:, 2] - draw[:, 0]) / len(x), [0.025, 0.975])
    return dict(
        difference=float(x.mean()),
        paired_95=interval.tolist(),
        gains=int((x == 1).sum()),
        losses=int((x == -1).sum()),
    )


def summarize(cal, test):
    rules = gates(cal)
    if rules != json.loads(FROZEN.read_bytes()):
        raise ValueError("frozen thresholds changed")
    if [r["seed"] for r in test] != list(TEST) or set(TEST) & set(CAL):
        raise ValueError("invalid evaluation blocks")
    for r in test:
        check_truth(r)
    unique = set()
    for rows, labels in ((cal, NULLS), (test, ["blank", *ECHO])):
        for r in rows:
            if r["first"] in unique or r["first"] == r["empty"]:
                raise ValueError("unexpected reuse of a primary view")
            unique.add(r["first"])
            for h in labels:
                d = r[h]
                if (
                    not d["composite"] <= d["fixed"] <= d["persistence"]
                    or not np.isfinite([*d["xy"], *(d[m] for m in METHODS)]).all()
                    or d["view"] in {r["first"], r["empty"]}
                ):
                    raise ValueError("invalid hypothesis or observation")
    reference = np.asarray([r["truth"] for r in test])
    error = np.linalg.norm(np.asarray([r["object"]["xy"] for r in test]) - reference, axis=1)
    n = len(test)
    methods = {}
    flags = {}
    for m in METHODS:
        cut = rules["rules"][m]["threshold"]
        bits = {k: np.array([r[k][m] > cut for r in test]) for k in ["blank", *ECHO]}
        union = np.logical_or.reduce([bits[k] for k in NULLS])
        obj = bits["object"]
        hits = obj & (error <= 0.15)
        flags[m] = (hits, union)
        nulls = {h: _fraction(int(b.sum()), n) for h, b in bits.items() if h != "object"}
        nulls["any_calibrated"] = _fraction(int(union.sum()), n)
        nulls["world"] = _fraction(int(obj.sum()), n)
        methods[m] = dict(
            threshold=cut,
            coverage=_fraction(int(hits.sum()), n),
            emission=_fraction(int(obj.sum()), n),
            p90_error_m=float(np.quantile(error[obj], 0.90)) if obj.any() else None,
            false=nulls,
        )
    comparisons = {}
    for k in ("persistence", "fixed"):
        comparisons[k] = dict(
            coverage=paired(flags["composite"][0], flags[k][0]),
            false=paired(flags["composite"][1], flags[k][1]),
        )
    return dict(
        scope="paired follow-up in simulation",
        units=n,
        methods=methods,
        composite_minus=comparisons,
        calibration=rules,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=Path)
    p.add_argument("--out", type=Path, default=BASE)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    name = "tolerance.jsonl.gz"
    if args.trials:
        tag = signature()
        rows = [
            read(args.trials / k / f"{i}.json", i, tag)
            for k, seeds in (("calibrate", CAL), ("test", TEST))
            for i in seeds
        ]
    else:
        rows = unpack(BASE / name)
    result = summarize(rows[: len(CAL)], rows[len(CAL) :])
    if args.trials:
        path = args.out / name
        if path.exists():
            if rows != unpack(path):
                raise ValueError("choose a fresh output folder")
        else:
            with path.open("xb") as f:
                f.write(pack(rows))
    save_report(args.out / "tolerance.json", result)
    for k, m in result["methods"].items():
        print(
            k, "localized", m["coverage"]["count"], "false", m["false"]["any_calibrated"]["count"]
        )


if __name__ == "__main__":
    main()
