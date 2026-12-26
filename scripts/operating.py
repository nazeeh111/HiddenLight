"""Recount all outputs and model a single-worker queue on optical traces.

Each take starts ready. The reported service times exclude acquisition, display
and commissioning and are reused without alteration. The queue is hypothetical.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from experiments.bench import FIELDS
from experiments.fast.report import queue_sensitivity
from experiments.report import BASE, save_report, unpack
from experiments.transport_report import localized
from scripts.compare import same


def inspect_cases(cases, expected):
    present, empty = Counter(), Counter()
    timely = hits = 0
    for case in cases:
        for index, (d, y) in enumerate(zip(case["frames"], case["truth"], strict=True), 48):
            if y[0] != d[0] or d[0] != index or d[8] < 0:
                raise ValueError("clock or service-time mismatch")
            (present if y[1] else empty)[d[1]] += 1
            hits += int(localized(d, y))
            timely += int(localized(d, y) and d[8] <= 40)
    same(
        [sum(present.values()), sum(empty.values()), hits, timely, empty["tracking"]],
        [expected[k] for k in ("present", "empty", "localizations", "timely", "false")],
    )
    queue = queue_sensitivity(cases)
    if queue["fifo_timely"] > timely:
        raise ValueError("backlog cannot accelerate an update")
    return dict(
        positive_states=dict(present),
        negative_states=dict(empty),
        positive_no_position=sum(present.values()) - present["tracking"],
        positive_far=present["tracking"] - hits,
        spatial_hits=hits,
        timely_hits=timely,
        **queue,
    )


def calculate():
    result = {}
    for name in ("transport", "families", "generalization", "refresh"):
        rows = unpack(BASE / (name + ".jsonl.gz"))
        table = json.loads((BASE / (name + ".json")).read_bytes())["profiles"]
        if any(r["fields"] != FIELDS or r["hz"] != 25 for r in rows):
            raise ValueError("expected the fixed-rate optical simulation")
        groups = ("original", "displaced") if name == "generalization" else ("all",)
        for group in groups:
            key = name if group == "all" else name + "-" + group
            result[key] = {}
            for method, primary in table[group].items():
                cases = []
                for r in rows:
                    arm = r if group == "all" else r["views"][group]
                    cases.append(dict(frames=arm["data"][method]["frames"], truth=r["truth"]))
                result[key][method] = inspect_cases(cases, primary)
    return dict(
        source="simulation",
        frame_ms=40,
        model="single worker, empty queue at scene start",
        studies=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    values = calculate()
    dest = p.parse_args().out
    if dest:
        dest.parent.mkdir(parents=True, exist_ok=True)
        save_report(dest, values)
    else:
        same(values, json.loads((BASE / "operating.json").read_bytes()))
    for field, group in values["studies"].items():
        for method, m in group.items():
            print(
                field,
                method,
                m["timely_hits"],
                m["fifo_timely"],
                round(m["fifo_p95_ms"], 1),
                m["positive_states"],
            )
