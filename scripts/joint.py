"""Do retention and clear negatives coincide? See docs/joint.md for the fixed rule."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

from experiments import pulse_scene, pulse_study, report, transport
from experiments.bench import frozen
from experiments.design import DRIFTS, trials
from experiments.fast import run

CRITERIA = ("held", "clear_control", "joint", "unbroken", "timely", "queued")


def score(frames, truth):
    """One scene. Process all arrivals, including those before the hold."""
    delay = 0.0
    n = hits = timely = queued = before = after = 0
    seen = False
    for seq, (f, y) in enumerate(zip(frames, truth, strict=True), start=48):
        reported = f[1] == "tracking"
        if (
            seq != f[0]
            or seq != y[0]
            or type(y[1]) is not bool
            or any((v is not None) != reported for v in f[3:5])
            or not math.isfinite(f[8])
            or f[8] < 0
        ):
            raise ValueError("inconsistent decision or service time")
        delay = max(0, delay - 40) + f[8]
        if not y[1]:
            if y[4] == "stationary":
                raise ValueError("target missing from the hold")
            before += int(reported and not seen)
            after += int(reported and seen)
        else:
            seen = True
            if y[4] == "stationary":
                n += 1
                if reported and math.dist(f[3:5], y[2:4]) <= 0.15:
                    hits += 1
                    timely += int(f[8] <= 40)
                    queued += int(delay <= 40)
    return dict(occupied=seen, n=n, hits=hits, timely=timely, queued=queued, pre=before, post=after)


def pair(target, control, length):
    if control["occupied"] or target["n"] != length or length not in (76, 104):
        raise ValueError("mismatched hold or empty control")
    held = 10 * target["hits"] >= 9 * length
    clear = held and control["pre"] == 0
    joint = clear and target["pre"] + target["post"] == 0
    return dict(
        hold=target,
        control_false=control["pre"],
        held=held,
        clear_control=clear,
        joint=joint,
        unbroken=joint and target["hits"] == length,
        timely=joint and 10 * target["timely"] >= 9 * length,
        queued=joint and 10 * target["queued"] >= 9 * length,
    )


def count(entries):
    return dict(n=len(entries), **{k: sum(d[k] for d in entries) for k in CRITERIA})


def short(rows, compiled):
    schedule = list(trials("test"))
    reference = {}
    records = {}

    def add(method, t, obs, labels):
        key = (t.session, t.drift, t.case)
        takes = records.setdefault(method, {})
        if key in takes or len(obs) != 242:
            raise ValueError("duplicate or incomplete pair")
        takes[key] = score(obs, labels)

    cut = frozen()["thresholds"]["upstream"]
    for t, section in zip(
        schedule,
        (rows[i : i + len(report.ALL)] for i in range(0, len(rows), len(report.ALL))),
        strict=True,
    ):
        reference[t.key] = section[0]
        for m, r in zip(report.ALL, section, strict=True):
            if (
                r["trial"] != asdict(t)
                or r["method"] != m
                or r["inputs"] != section[0]["inputs"]
                or r["truth"] != section[0]["truth"]
            ):
                raise ValueError("unmatched short input")
            add(m, t, r["frames"], r["truth"])
            if m == "upstream":
                add("upstream-reject", t, report._emission_reject(r, cut)["frames"], r["truth"])
    for t, r in zip(schedule, compiled, strict=True):
        ref = reference[t.key]
        if (
            r["trial"] != asdict(t)
            or r["inputs"] != ref["inputs"]
            or set(r["data"]) != set(run.READOUTS)
        ):
            raise ValueError("unmatched native input")
        for m, v in r["data"].items():
            add("native-" + m, t, [[x[0], x[1], None, *x[2:]] for x in v["frames"]], ref["truth"])
    out = {}
    for method, table in records.items():
        entries = [
            dict(session=s, drift=d, **pair(target, table[s, d, "empty"], 104))
            for (s, d, k), target in table.items()
            if k == "stop"
        ]
        out[method] = dict(
            all=count(entries),
            by_drift={d: count([u for u in entries if u["drift"] == d]) for d in DRIFTS},
            pairs=entries,
        )
    return out


def panels(rows, blocks):
    """Share each detector's actual empty take and require four successes per block."""
    index = {(r["block"], r["channel"], r["case"]): r for r in rows}
    keys = [(i, c, k) for i in blocks for c in transport.CHANNELS for k in transport.PANELS]
    if len(rows) != len(keys) or set(index) != set(keys):
        raise ValueError("unmatched panel schedule")
    out = {}
    for m in pulse_study.ARMS:
        pairs = []
        units = []
        for i in blocks:
            event = pulse_scene.event(i)
            cell = dict(block=i, condition=event["condition"], strength=transport.room(i).total)
            comparisons = []
            for c in transport.CHANNELS:
                takes = {}
                for k in transport.PANELS:
                    r = index[i, c, k]
                    data = r["data"][m]
                    if (
                        r["event"] != event
                        or len(data["frames"]) != 152
                        or data["calibration"] != index[i, c, "empty"]["data"][m]["calibration"]
                    ):
                        raise ValueError("different source or references")
                    takes[k] = score(data["frames"], r["truth"])
                for k in ("retrace", "diffuse"):
                    comparisons.append(
                        dict(**cell, channel=c, case=k, **pair(takes[k], takes["empty"], 76))
                    )
            pairs.extend(comparisons)
            units.append(dict(**cell, **{k: all(r[k] for r in comparisons) for k in CRITERIA}))
        out[m] = dict(
            all=count(pairs),
            blocks=count(units),
            by_condition={
                k: count([r for r in pairs if r["condition"] == k]) for k in pulse_scene.CONDITIONS
            },
            by_cell={
                f"{k}-{v}": count([r for r in units if r["condition"] == k and r["strength"] == v])
                for k in pulse_scene.CONDITIONS
                for v in [600, 1200]
            },
            pairs=pairs,
        )
    return out


def summarize(rows, compiled, optical):
    return dict(
        scope="Secondary paired simulation analysis. The occupied take must also stay clear on all negatives.",
        short=short(rows, compiled),
        pulse=panels(optical, pulse_study.TEST),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("work/recomputed"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = report.unpack(report.BASE / "online.jsonl.gz")
    report.validate(rows)
    data = summarize(
        rows, report.unpack(report.BASE / "fast.jsonl.gz"), pulse_study.audit(report.BASE, False)
    )
    report.save_report(a.out / "joint.json", data)
    for key in ("short", "pulse"):
        for name, value in data[key].items():
            print(name, value["all"], value.get("blocks", ""))
