"""Return holds, paired prefixes and process setup, checked on released traces.

First stops remain the primary endpoint. This supplementary tally was added
after the main analysis to distinguish recovery from retention.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiments.report import BASE, save_report, unpack


def tally(input_pairs):
    totals = {}
    for rows, truth in input_pairs:
        for event in ("stationary", "restop"):
            hits = []
            for frame, reference in zip(rows, truth, strict=True):
                if reference[4] != event:
                    continue
                hits.append(
                    bool(frame[1] == "tracking" and math.dist(frame[3:5], reference[2:4]) <= 0.15)
                )
            if not hits:
                continue
            part = totals.setdefault(
                event, dict(holds=0, slots=0, hits=0, unbroken=0, missed_entirely=0)
            )
            part["holds"] += 1
            part["slots"] += len(hits)
            part["hits"] += sum(hits)
            part["unbroken"] += int(all(hits))
            part["missed_entirely"] += int(not any(hits))
    totals["both"] = {k: sum(r[k] for r in totals.values()) for k in totals["stationary"]}
    return totals


def summarize(main, seq):
    pairs = {}
    for r in main:
        t = r["trial"]
        key = (t["session"], t["drift"], r["method"])
        pairs.setdefault(key, {})[t["case"]] = r
    if len(pairs) != 520:
        raise ValueError("missing comparison")
    for g in pairs.values():
        a, b = (g[k] for k in ("empty", "stop"))
        if [x[:-2] for x in a["frames"][:12]] != [x[:-2] for x in b["frames"][:12]]:
            raise ValueError("pre-entry decision mismatch")
    primary = {}
    for m in sorted({r["method"] for r in main}):
        primary[m] = tally(
            (r["frames"], r["truth"])
            for r in main
            if r["method"] == m and r["trial"]["case"] == "stop"
        )
    sequential = {}
    for method in ("consensus", "predictive"):
        inputs = []
        for r in seq:
            if r["case"] != "stop":
                continue
            rows = [[j, *x[:5]] for j, x in enumerate(r["data"][method])]
            truth = [[j, y[1], y[2], y[3], y[0]] for j, y in enumerate(r["truth"])]
            inputs.append((rows, truth))
        sequential[method] = tally(inputs)
    return dict(
        scope="secondary analysis of first and return holds on the same simulations",
        matching_pre_entry_slots_per_method=480,
        primary=primary,
        sequential_short=sequential,
    )


def verify_initialization(main, meta):
    names = [
        f"test-{r['trial']['session']}-{r['trial']['drift']}-{r['trial']['case']}"
        for r in main
        if r["method"] == "upstream"
    ]
    if len(names) != 80 or len(set(names)) != 80:
        raise ValueError("unexpected upstream take count")
    seen = []
    for run in meta["events"]:
        previous = seen
        seen = [s.split()[0] for s in run["excerpts"] if s.endswith(" verified")]
        observed = [
            float(s.split()[-2])
            for s in run["excerpts"]
            if s.startswith("Shared upstream initialization ")
        ]
        if (
            observed != [run["initialization_s"]]
            or seen != names[: len(seen)]
            or run["verified_before_init"] != len(previous)
            or not run["excerpts"][len(previous)].startswith("Shared upstream initialization ")
        ):
            raise ValueError("unexpected initialization order")
    if seen != names:
        raise ValueError("incomplete final run")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    rows = unpack(BASE / "online.jsonl.gz")
    verify_initialization(rows, json.loads((BASE / "initialization.json").read_bytes()))
    summary = summarize(rows, unpack(BASE / "predictive.jsonl.gz"))
    save_report(a.out / "secondary.json", summary)
    print(summary["primary"]["consensus"], flush=True)


if __name__ == "__main__":
    main()
