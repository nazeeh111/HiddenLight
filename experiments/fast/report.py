"""Reconcile the timed implementation with the original frozen one-view traces."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..bench import evaluate, read_result
from ..design import trials
from ..report import BASE, pack, save_report, unpack
from .run import READOUTS, STATES, protocol

TOLERANCE_M = 1e-4


def references(folder=None):
    if folder:
        return {
            (t.key, m): read_result(folder / f"{t.key}-{m}.json.gz")
            for t in trials("test")
            for m in READOUTS
        }
    from ..design import Trial

    return {
        (Trial(**r["trial"]).key, r["method"]): r
        for r in unpack(BASE / "online.jsonl.gz")
        if r["method"] in READOUTS
    }


def queue_sensitivity(cases):
    """Replay measured service intervals on a 25 Hz FIFO, resetting per take.

    All frames are still processed in sequence. The clock model is exploratory.
    """
    delays = []
    timely = still_timely = held_timely = 0
    for take in cases:
        delay = 0.0
        for obs, truth in zip(take["frames"], take["truth"], strict=True):
            delay = max(delay - 40, 0) + obs[8]
            delays.append(delay)
            if truth[1] and obs[1] == "tracking" and math.dist(obs[3:5], truth[2:4]) <= 0.15:
                timely += int(delay <= 40)
                if truth[4] == "stationary":
                    still_timely += int(delay <= 40)
                    held_timely += int(obs[8] <= 40)
    return dict(
        no_backlog_timely_stationary=held_timely,
        fifo_p95_ms=float(np.quantile(delays, 0.95)),
        fifo_timely=timely,
        fifo_timely_stationary=still_timely,
        fifo_late_slots=sum(v > 40 for v in delays),
    )


def compare(rows, ref):
    tag = protocol()
    for j, (t, v) in enumerate(zip(trials("test"), rows, strict=True)):
        order = READOUTS if (j // 2 + j % 2) % 2 == 0 else READOUTS[::-1]
        if (
            v["protocol"] != tag
            or v["trial"] != asdict(t)
            or v["order"] != list(order)
            or (v["compiler"], v["platform"]) != (rows[0]["compiler"], rows[0]["platform"])
        ):
            raise ValueError("mixed timing trials")
    result = {}
    for m in READOUTS:
        differences = emissions = flipped = late = 0
        error = radius = 0.0
        cases = []
        setup = []
        duration = []
        good = 0
        for t, v in zip(trials("test"), rows, strict=True):
            baseline = ref[t.key, m]
            b = v["data"][m]
            setup.append(b["setup_s"])
            if (
                baseline["trial"] != v["trial"]
                or baseline["inputs"] != v["inputs"]
                or baseline["method"] != m
                or len(b["frames"]) != 242
            ):
                raise ValueError("input streams do not match")
            frames = []
            for a, u, truth in zip(b["frames"], baseline["frames"], baseline["truth"], strict=True):
                i, state, x, z, r, q, s, w, c = a
                if (
                    i != u[0]
                    or i != truth[0]
                    or state not in STATES
                    or min(w, c) < 0
                    or not all(math.isfinite(v) for v in a[2:] if v is not None)
                    or any((v is not None) != (state == "tracking") for v in (x, z, r))
                ):
                    raise ValueError("invalid native output")
                late += int(w > 40)
                differences += int(state != u[1])
                if state == "tracking" and u[1] == "tracking":
                    error = max(error, math.dist((x, z), u[3:5]))
                    radius = max(radius, abs(r - u[5]))
                    if truth[1]:
                        flipped += int(
                            (math.dist(truth[2:4], u[3:5]) <= 0.15)
                            != (math.dist(truth[2:4], (x, z)) <= 0.15)
                        )
                elif (state == "tracking") != (u[1] == "tracking"):
                    emissions += 1
                frames.append([i, state, "native", x, z, r, q, s, w, c])
            cases.append(dict(frames=frames, truth=baseline["truth"]))
            times = [f[-2] for f in frames]
            good += int(np.quantile(times, 0.95) <= 40)
            duration.extend(times)
        metrics = evaluate(cases)
        result[m] = dict(
            **metrics,
            queue_model=queue_sensitivity(cases),
            state_differences=differences,
            emission_differences=emissions,
            shifted_tolerance_class=flipped,
            max_coordinate_difference_m=error,
            max_radius_difference_m=radius,
            within_tolerance=(
                not differences and not flipped and max(error, radius) <= TOLERANCE_M
            ),
            takes_meeting_p95=good,
            late_slots=late,
            setup_s_median=float(np.median(setup)),
            p50_ms=float(np.median(duration)),
            p99_ms=float(np.quantile(duration, 0.99)),
        )
    return dict(
        methods=result,
        compiler=rows[0]["compiler"],
        platform=rows[0]["platform"],
        procedure=tag,
        scope="implementation check on the same simulation inputs",
        takes=len(rows),
        tolerance_m=TOLERANCE_M,
        reference_s=len(rows) * 1.92,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=Path)
    p.add_argument("--references", type=Path)
    p.add_argument("--out", type=Path, default=BASE)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    name = "fast.jsonl.gz"
    if args.trials:
        rows = [read_result(args.trials / (t.key + ".gz")) for t in trials("test")]
    else:
        rows = unpack(BASE / name)
    summary = compare(rows, references(args.references))
    if args.trials:
        path = args.out / name
        if path.exists():
            if unpack(path) != rows:
                raise ValueError("use a fresh output folder")
        else:
            with path.open("xb") as f:
                f.write(pack(rows))
    save_report(args.out / "fast.json", summary)
    for k, r in summary["methods"].items():
        print(
            k,
            "equivalent",
            r["within_tolerance"],
            "p95",
            r["p95_ms"],
            "on time",
            r["timely_coverage"],
        )


if __name__ == "__main__":
    main()
