"""Predeclared replication after observing false positions in long holds.

The horizon and score parameters follow a working null model. No strength or
threshold search. The test path requires the complete frozen pilot fingerprint.
Use both trackers on every take. Swap computation order across blocks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hiddenlight import predictive
from hiddenlight.analysis import content_id
from hiddenlight.consensus import RULE, Tracker
from hiddenlight.recording import digest

from . import endurance
from .bench import ROOT, frozen, read_result, write_result
from .consensus import code_id
from .report import save_report

PILOT = (71, 72)
TEST = tuple(range(81, 105))
CASES = ("empty", "hold-65", "hold-100", "stop")
METHODS = ("consensus", "predictive")
INDEX = (
    "state",
    "reason",
    "x",
    "z",
    "radius",
    "probe_x",
    "probe_z",
    "probe_support",
    "accumulated",
    "wall_ms",
    "cpu_ms",
)
FREEZE = ROOT / "results/predictive-pilot.json"


def protocol():
    if code_id() != json.loads(RULE.read_bytes())["code"]:
        raise ValueError("the proposal rule changed")
    return digest(
        [
            frozen()["protocol"],
            code_id(),
            RULE.read_text(),
            Path(__file__).read_text(),
            Path(endurance.__file__).read_text(),
            Path(predictive.__file__).read_text(),
        ]
    )


def measure(rec, method):
    cls = Tracker if method == "consensus" else predictive.PredictiveTracker
    tracker = cls(rec.settings, rec.geometry)
    data = []
    for f in rec.frames[:48]:
        tracker.update(f)
    tracker.finish_calibration()
    for frame in rec.frames[48:]:
        start, cpu = time.perf_counter_ns(), time.process_time_ns()
        r = tracker.update(frame)
        w, c = (time.perf_counter_ns() - start) / 1e6, (time.process_time_ns() - cpu) / 1e6
        data.append(
            [
                r.state,
                r.reason,
                r.x_m,
                r.z_m,
                r.radius_m,
                getattr(r, "probe_x_m", None),
                getattr(r, "probe_z_m", None),
                getattr(r, "probe_support", None),
                getattr(r, "accumulated", None),
                round(w, 6),
                round(c, 6),
            ]
        )
    return data


def run(room, case, tag):
    rec, truth = endurance.sequence(room, case)
    order = METHODS if (room + CASES.index(case)) % 2 else METHODS[::-1]
    outcomes = {m: measure(rec, m) for m in order}
    # No supervision enters measure().
    return dict(
        room=room,
        case=case,
        source=rec.source,
        inputs=content_id(rec),
        settings=rec.profile,
        protocol=tag,
        fields=INDEX,
        order=order,
        data=outcomes,
        hz=rec.settings.hz,
        wall=24,
        empty=24,
        truth=[[r.event, r.present, r.x, r.z] for r in truth[48:]],
    )


def pilot_receipt(rows):
    import math

    if [(r["room"], r["case"]) for r in rows] != [(i, k) for i in PILOT for k in CASES]:
        raise ValueError("incomplete pilot")
    counts = {}
    for m in METHODS:
        fp = good = pos = neg = 0
        for row in rows:
            for a, y in zip(row["data"][m], row["truth"], strict=True):
                pos += int(y[1])
                neg += int(not y[1])
                if a[0] == "tracking":
                    fp += int(not y[1])
                    good += int(y[1] and math.dist(a[2:4], y[2:4]) <= 0.15)
        counts[m] = dict(localized=good, present=pos, false=fp, empty=neg)
    return dict(
        protocol=protocol(),
        stage="frozen",
        counts=counts,
        boundary=predictive.BOUNDARY,
        parameters="Analytic design. No fitted thresholds.",
        inputs=[r["inputs"] for r in rows],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "test"))
    p.add_argument("--out", type=Path, default=Path("work/predictive"))
    args = p.parse_args()
    folder = args.out / args.stage
    folder.mkdir(exist_ok=True, parents=True)
    pilot = args.stage == "pilot"
    tag = protocol()
    if not pilot and json.loads(FREEZE.read_bytes())["protocol"] != tag:
        raise ValueError("missing or stale pre-test rule")
    cache = []
    for room in PILOT if pilot else TEST:
        for case in CASES:
            f = folder / f"{room}-{case}.json.gz"
            if not f.exists():
                write_result(f, run(room, case, tag))
            row = read_result(f)
            if row["protocol"] != tag or row["room"] != room or row["case"] != case:
                raise ValueError("trial or procedure mismatch")
            if pilot:
                cache.append(row)
            print(room, case, flush=True)
    if pilot:
        save_report(args.out / "pilot.json", pilot_receipt(cache))


if __name__ == "__main__":
    main()
