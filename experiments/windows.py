"""Fresh synthetic exposures for changes to the timing window.

Every start setting gets a new coupled draw with identical geometry, object,
trajectory and room parameters. Never edit a saved histogram or reuse a scene
capture to stand in for a change in sensor settings.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from hiddenlight import Settings, Tracker, content_id, simulate
from hiddenlight.consensus import RULE
from hiddenlight.recording import digest

from .bench import frozen, read_result, write_result
from .consensus import code_id
from .report import save_report

STARTS = (8, 12, 16, 30)
ROOMS = tuple(range(121, 129))
SCENES = ("stop", "empty")


def tag():
    return digest([frozen()["protocol"], code_id(), RULE.read_text(), Path(__file__).read_text()])


def simulate_window(room, case, start):
    # Common random numbers couple the acquisitions. Timing changes are drawn
    # in the forward model and can change both the mean and the sampled noise.
    settings = replace(
        Settings(),
        sensor="simulated",
        firmware="poisson-v1",
        unit="simulated_counts",
        clip=4095,
        start=start,
    )
    return simulate(case, 126000 + room, room=room, obj=room, drift="step", settings=settings)


def evaluate(rec, truth):
    tr = Tracker(rec.settings, rec.geometry)
    for f in rec.frames[:48]:
        tr.update(f)
    failure = None
    try:
        tr.finish_calibration()
    except ValueError as e:
        failure = str(e)
    # Score invalid references as abstention on the entire scheduled take.
    positives = sum(t.present is True for t in truth)
    nneg = sum(t.present is False for t in truth)
    hits = false = still = 0
    error = []
    if failure is None:
        for f, t in zip(rec.frames[48:], truth[48:], strict=True):
            y = tr.update(f)
            if y.state != "tracking":
                continue
            if t.present:
                err = float(np.hypot(y.x_m - t.x, y.z_m - t.z))
                hits += int(err <= 0.15)
                still += int(err <= 0.15 and t.event == "stationary")
                error.append(err)
            else:
                false += 1
    return dict(
        inputs=content_id(rec),
        profile=rec.profile,
        failed_fit=failure,
        references=48,
        empty_references=24,
        positive=positives,
        negative=nneg,
        hits=hits,
        false=false,
        stationary=sum(t.event == "stationary" for t in truth),
        retained=still,
        p90_error_m=float(np.quantile(error, 0.90)) if error else None,
    )


def block(room):
    data = []
    for case in SCENES:
        same_labels = None
        for start in STARTS:
            rec, labels = simulate_window(room, case, start)
            if same_labels is not None and same_labels != labels:
                raise ValueError("trajectory changed")
            same_labels = labels
            data.append(dict(case=case, start=start, **evaluate(rec, labels)))
    return dict(protocol=tag(), room=room, takes=data)


def summarize(blocks):
    code = tag()
    if [b["room"] for b in blocks] != list(ROOMS):
        raise ValueError("incomplete acquisition sweep")
    for b in blocks:
        rows = b["takes"]
        if b["protocol"] != code or [(r["case"], r["start"]) for r in rows] != [
            (c, s) for c in SCENES for s in STARTS
        ]:
            raise ValueError("unscheduled take")
        if len({r["profile"] for r in rows}) != len(STARTS) or len(
            {r["inputs"] for r in rows}
        ) != len(rows):
            raise ValueError("duplicated inputs")

    def counts(start):
        group = [v for b in blocks for v in b["takes"] if v["start"] == start]
        total = {
            k: sum(v[k] for v in group)
            for k in (
                "hits",
                "false",
                "positive",
                "negative",
                "stationary",
                "retained",
                "references",
                "empty_references",
            )
        }
        return dict(**total, failed_calibrations=sum(v["failed_fit"] is not None for v in group))

    return dict(
        source="simulation with common random numbers",
        blocks=blocks,
        summary={str(s): counts(s) for s in STARTS},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("work/windows"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    for room in ROOMS:
        path = args.out / f"{room}.gz"
        if not path.exists():
            write_result(path, block(room))
        rows.append(read_result(path))
        print(room, flush=True)
    report = summarize(rows)
    save_report(args.out / "windows.json", report)
    print(report["summary"])


if __name__ == "__main__":
    main()
