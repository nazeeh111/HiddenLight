"""Audit the sequential confirmation scores, clocks and denominator masks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from hiddenlight.predictive import BET, BOUNDARY, HEADROOM, MAX_JUMP_M, MAX_STEP, SCALE

from .bench import read_result
from .predictive import CASES, FREEZE, INDEX, METHODS, TEST, protocol
from .report import BASE, pack, save_report, unpack


def check(rows):
    tag = protocol()
    if json.loads(FREEZE.read_bytes())["protocol"] != tag:
        raise ValueError("unexpected pilot protocol")
    if [(r["room"], r["case"]) for r in rows] != [(i, k) for i in TEST for k in CASES]:
        raise ValueError("missing or duplicate simulation")
    if len({r["inputs"] for r in rows}) != len(rows):
        raise ValueError("duplicate exposures")
    for r in rows:
        if r["protocol"] != tag or r["fields"] != list(INDEX) or r["source"] != "simulation":
            raise ValueError("unexpected protocol or fields")
        n = 242 if r["case"] == "stop" else 1546
        if len(r["truth"]) != n or (r["hz"], r["wall"], r["empty"]) != (25, 24, 24):
            raise ValueError("missing scene or reference slots")
        before = 0.0
        for j, (a, b, y) in enumerate(
            zip(r["data"]["consensus"], r["data"]["predictive"], r["truth"], strict=True)
        ):
            present = (
                r["case"] != "empty" and j >= 12 and not (r["case"] == "stop" and 164 <= j < 193)
            )
            if y[1] is not present:
                raise ValueError("inconsistent truth")
            for v in (a, b):
                if v[0] == "tracking":
                    if not all(math.isfinite(x) for x in v[2:5]):
                        raise ValueError("missing coordinates")
                elif any(x is not None for x in v[2:5]):
                    raise ValueError("abstention with a position")
                if min(v[-2:]) < 0:
                    raise ValueError("negative duration")
            # A reset can discard evidence. It can never increase it.
            evidence = b[8]
            if b[7] is None:
                if evidence or any(x is not None for x in b[5:7]):
                    raise ValueError("evidence advanced without a probe")
            else:
                delta = min(MAX_STEP, BET * b[7] / SCALE - 0.5 * BET**2)
                expected = max(0.0, min(BOUNDARY + HEADROOM, before + delta))
                if evidence and not math.isclose(evidence, expected, abs_tol=1e-10):
                    raise ValueError("bad log increment")
            if b[0] == "tracking":
                if a[0] != "tracking" or a[2:5] != b[2:5] or evidence < BOUNDARY:
                    raise ValueError("invented or premature tracking claim")
                if math.dist(b[2:4], b[5:7]) > MAX_JUMP_M:
                    raise ValueError("confirmation and observation do not match")
            before = evidence


def metrics(rows, method):
    npos = nneg = hits = fp = timely = still = kept = empty_takes = empty_fired = empty_slots = (
        empty_fp
    ) = 0
    latency = []
    cpu = []
    errors = []
    first = []
    after = []
    for r in rows:
        local = []
        stream = r["data"][method]
        if r["case"] == "empty":
            empty_takes += 1
            fired = [v[0] == "tracking" for v in stream]
            empty_slots += len(fired)
            empty_fired += int(any(fired))
            empty_fp += sum(fired)
        for frame, truth in zip(stream, r["truth"], strict=True):
            yes = frame[0] == "tracking"
            pos = truth[1]
            wall = frame[-2]
            latency.append(wall)
            cpu.append(frame[-1])
            npos += int(pos)
            nneg += int(not pos)
            fp += int(yes and not pos)
            if yes and pos:
                errors.append(math.dist(frame[2:4], truth[2:4]))
            hit = bool(yes and pos and errors[-1] <= 0.15)
            local.append(hit)
            hits += int(hit)
            timely += int(hit and wall <= 40)
            if truth[0] == "stationary":
                still += 1
                kept += int(hit)
        if r["case"] != "empty":
            first.append(next(((i - 12) / 25 for i in range(12, 46) if local[i]), None))
        if r["case"] == "stop":
            after.append(next(((i - 193) / 25 for i in range(193, 242) if local[i]), None))

    def med(values):
        seen = [v for v in values if v is not None]
        return dict(
            n=len(values),
            censored=len(values) - len(seen),
            median_s=float(np.median(seen)) if seen else None,
        )

    err = float(np.quantile(errors, 0.9)) if errors else None
    deadline = float(np.quantile(latency, 0.95))
    return dict(
        presence=npos,
        empty=nneg,
        hits=hits,
        timely_hits=timely,
        false=fp,
        coverage=hits / npos if npos else None,
        false_rate=fp / nneg if nneg else None,
        timely_coverage=timely / npos if npos else None,
        stationary=still,
        retained=kept,
        retention=kept / still if still else None,
        empty_takes=empty_takes,
        empty_takes_with_emission=empty_fired,
        pure_empty_slots=empty_slots,
        pure_empty_emissions=empty_fp,
        p90_error_m=err,
        wall_p95_ms=deadline,
        cpu_p95_ms=float(np.quantile(cpu, 0.95)),
        qualifies=bool(
            nneg and err is not None and err <= 0.15 and fp / nneg <= 0.01 and deadline <= 40
        ),
        entry=med(first),
        reentry=med(after),
    )


def summarize(rows):
    check(rows)
    results = {}
    for m in METHODS:
        results[m] = dict(
            pooled=metrics(rows, m),
            by_case={k: metrics([r for r in rows if r["case"] == k], m) for k in CASES},
        )
    # Paired differences. Resample full room/object blocks including their negatives.
    numerator = []
    for room in TEST:
        block = [r for r in rows if r["room"] == room]
        a, b = [metrics(block, m) for m in METHODS]
        numerator.append(
            [
                (b["hits"] - a["hits"]) / a["presence"],
                (b["false"] - a["false"]) / a["empty"],
                b["empty_takes_with_emission"] - a["empty_takes_with_emission"],
            ]
        )
    draws = np.random.default_rng(8231).integers(0, len(TEST), size=(5000, len(TEST)))
    d = np.array(numerator)
    return dict(
        source="simulation",
        units=len(TEST),
        methods=results,
        predictive_minus_consensus=dict(
            fields=["coverage", "false_fraction", "empty_take_fraction"],
            point=d.mean(axis=0).tolist(),
            paired_95=np.quantile(d[draws].mean(axis=1), [0.025, 0.975], axis=0).tolist(),
        ),
        reference_s=48 * len(rows) / 25,
        empty_reference_frames=24 * len(rows),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=Path)
    p.add_argument("--out", type=Path, default=BASE)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    name = "predictive.jsonl.gz"
    if args.trials:
        rows = [
            read_result(args.trials / "test" / f"{room}-{case}.json.gz")
            for room in TEST
            for case in CASES
        ]
    else:
        rows = unpack(BASE / name)
    result = summarize(rows)
    if args.trials:
        path = args.out / name
        if path.exists():
            if rows != unpack(path):
                raise ValueError("existing study differs")
        else:
            with path.open("xb") as f:
                f.write(pack(rows))
    save_report(args.out / "predictive.json", result)
    for method, entry in result["methods"].items():
        m = entry["pooled"]
        print(
            method,
            "hits",
            m["hits"],
            "false",
            m["false"],
            "empty takes",
            m["empty_takes_with_emission"],
        )


if __name__ == "__main__":
    main()
