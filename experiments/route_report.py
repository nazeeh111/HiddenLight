"""Verify the paired trajectory rotation and show sensitivity to position priors."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .bench import evaluate, read_result
from .report import BASE, pack, save_report, unpack
from .routes import CASES, CENTER, DWELL, METHODS, ROOMS, route, signature


def validate(rows):
    tag = signature()
    expected = [asdict(route(i, k)) for i in ROOMS for k in CASES]
    if [r["trial"] for r in rows] != expected or len({r["inputs"] for r in rows}) != len(rows):
        raise ValueError("missing or duplicate trajectory")
    for r in rows:
        if r["protocol"] != tag or set(r["data"]) != set(METHODS) or len(r["truth"]) != 242:
            raise ValueError("wrong method or study")
        t = r["trial"]
        if t["case"] != "empty":
            d = r["geometry_check"]
            if d["direct_clear"] or d["no_relay"]:
                raise ValueError("invalid occlusion or loss of all nominal return paths")
        start = t["entry"] + t["travel"]
        for j, y in enumerate(r["truth"]):
            yes = t["case"] != "empty" and t["entry"] <= j < start + DWELL + t["travel"]
            still = yes and start <= j < start + DWELL
            if y[0] != j + 48 or y[1] != yes or (y[4] == "stationary") != still:
                raise ValueError("incorrect timing or class mask")
            if yes and not (0.42 <= y[2] <= 1.02 and 0.48 <= y[3] <= 1.08):
                raise ValueError("outside search range")
            if still and (math.dist(y[2:4], CENTER) <= 0.15) != (t["case"] == "anchor"):
                raise ValueError("control did not separate the nominal stop")
        for values in r["data"].values():
            for a, b in zip(values, r["truth"], strict=True):
                if (
                    a[0] != b[0]
                    or min(a[-2:]) < 0
                    or any((x is not None) != (a[1] == "tracking") for x in a[3:6])
                    or not all(math.isfinite(v) for v in a[3:] if v is not None)
                ):
                    raise ValueError("malformed output")
    for j in range(0, len(rows), 3):
        a, b, n = rows[j : j + 3]
        if len({r["reference"] for r in (a, b, n)}) != 1:
            raise ValueError("references differ")
        for x, y in zip(a["truth"], b["truth"], strict=True):
            if x[1] != y[1] or x[4] != y[4]:
                raise ValueError("paired schedule differs")
            if not x[1]:
                continue
            delta = math.radians(b["trial"]["angle_deg"])
            c, s = math.cos(delta), math.sin(delta)
            rotated = [c * x[2] - s * x[3], s * x[2] + c * x[3]]
            if (
                math.dist(rotated, y[2:4]) > 1e-10
                or abs(math.hypot(*x[2:4]) - math.hypot(*y[2:4])) > 1e-10
                or math.dist(x[2:4], y[2:4]) < 0.19
            ):
                raise ValueError("trajectory or range mismatch")


def one_path(rows, m):
    stream = [dict(frames=r["data"][m], truth=r["truth"]) for r in rows]
    out = evaluate(stream)
    held = []
    for x in stream:
        h = [v for v, t in zip(x["frames"], x["truth"], strict=True) if t[4] == "stationary"]
        if h:
            held.extend(h)
    out["still_emitted"] = sum(v[1] == "tracking" for v in held)
    out["within_center_15cm"] = sum(
        v[1] == "tracking" and math.dist(CENTER, v[3:5]) <= 0.15 for v in held
    )
    out["pure_empty_takes_with_emission"] = sum(
        any(v[1] == "tracking" for v in x["frames"])
        for x in stream
        if not any(t[1] for t in x["truth"])
    )
    return out


def summarize(rows):
    validate(rows)
    rng = np.random.default_rng(9137)
    draws = rng.integers(0, len(ROOMS), size=(10000, len(ROOMS)))
    profiles = {}
    for m in METHODS:
        data = {
            case: one_path([r for r in rows if r["trial"]["case"] == case], m) for case in CASES
        }
        data["pooled"] = one_path(rows, m)
        changes = []
        for i in range(0, len(rows), 3):

            def hit(r, method=m):
                return sum(
                    1
                    for v, y in zip(r["data"][method], r["truth"], strict=True)
                    if y[4] == "stationary"
                    and v[1] == "tracking"
                    and math.dist(v[3:5], y[2:4]) <= 0.15
                )

            changes.append((hit(rows[i + 1]) - hit(rows[i])) / DWELL)
        data["rotation_minus_anchor"] = dict(
            estimate=float(np.mean(changes)),
            paired_95=np.quantile(np.array(changes)[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        )
        for sector, positive in (("increasing_bearing", True), ("decreasing_bearing", False)):
            data[sector] = one_path(
                [
                    r
                    for r in rows
                    if r["trial"]["case"] == "rotated" and (r["trial"]["angle_deg"] > 0) == positive
                ],
                m,
            )
        profiles[m] = data
    return dict(
        scope="held-out simulation, rigid rotations in the X,Z plane",
        units=len(ROOMS),
        takes=len(rows),
        reference_seconds=1.92 * len(rows),
        empty_reference_frames=24 * len(rows),
        methods=profiles,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=Path)
    p.add_argument("--out", type=Path, default=BASE)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    name = "routes.jsonl.gz"
    if args.trials:
        rows = [read_result(args.trials / (route(i, k).key + ".gz")) for i in ROOMS for k in CASES]
    else:
        rows = unpack(BASE / name)
    summary = summarize(rows)
    if args.trials:
        path = args.out / name
        if path.exists():
            if unpack(path) != rows:
                raise ValueError("use a new output folder")
        else:
            with path.open("xb") as f:
                f.write(pack(rows))
    save_report(args.out / "routes.json", summary)
    for m, d in summary["methods"].items():
        print(m, d["anchor"]["retained"], d["rotated"]["retained"], d["pooled"]["false"])


if __name__ == "__main__":
    main()
