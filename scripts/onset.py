"""Event-relative checks on the frozen unknown-onset trials. No new estimates.

The inherited before/after fields in pulse.json split at the older study's
fixed scene slot 76. Those fields must not be interpreted as change-relative.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments import pulse, pulse_scene, pulse_study, transport
from experiments.report import BASE, save_report
from experiments.transport_report import localized
from scripts.compare import same


def identified(event, selection):
    """Use only the selection in force at the stated decision slot."""
    i, first, _ = selection
    return (
        event["pulse"]
        and first > 48 + event["onset"]
        and i >= 0
        and i // 17 == event["column"]
        and abs(39 + i % 17 - event["centre"]) <= 1.5
    )


def tally(rows, method):
    counts = Counter(
        {
            f"{prefix}_{field}": 0
            for prefix in ("before", "after", "window")
            for field in ("hits", "slots")
        }
    )
    waiting = []
    elapsed = []
    credited = Counter(
        {
            k: 0
            for k in (
                "source",
                "final",
                "occupied_source",
                "occupied_final",
                "final_first_after_exit",
                "before_exit",
                "during_window",
                "by_window_end",
            )
        }
    )
    moved = 0
    for r in rows:
        e = r["event"]
        if e != pulse_scene.event(r["block"]):
            raise ValueError("unrecognized event")
        data = r["data"][method]
        latency = 0.0
        onset = e["onset"]
        primary = e["condition"] in pulse_study.TEST_WINDOW
        for t, (y, out) in enumerate(zip(r["truth"], data["frames"], strict=True)):
            if y[0] != out[0] or y[0] != t + 48:
                raise ValueError("misaligned decision slots")
            wait = max(0.0, latency - 40)
            latency = wait + out[8]
            waiting.append(wait)
            elapsed.append(latency)
            if y[4] != "stationary":
                continue
            hit = int(localized(out, y))
            period = "before" if t < onset else "after"
            counts[period + "_slots"] += 1
            counts[period + "_hits"] += hit
            moved += int((t < onset) != (t < transport.CHANGE))
            if primary and 0 <= t - onset < 36:
                counts["window_slots"] += 1
                counts["window_hits"] += hit
        if not e["pulse"] or method in pulse.OPTIONS[:2]:
            continue
        selections = data["selections"]
        last = selections[-1]
        correct = identified(e, last)
        credited["source"] += 1
        credited["final"] += int(correct)
        if r["case"] != "empty":
            credited["occupied_source"] += 1
            credited["occupied_final"] += int(correct)
            credited["final_first_after_exit"] += int(correct and last[1] - 48 >= transport.EXIT)
            credited["before_exit"] += int(identified(e, selections[transport.EXIT - 1]))
            if primary:
                credited["during_window"] += 1
                credited["by_window_end"] += int(identified(e, selections[onset + 35]))
    return dict(
        **counts,
        reclassified=moved,
        selection=dict(credited) if method not in pulse.OPTIONS[:2] else None,
        wait_p95_ms=float(np.quantile(waiting, 0.95)),
        latency_p95_ms=float(np.quantile(elapsed, 0.95)),
    )


def aligned(rows, method):
    """The same occupied and empty trials contribute at each relative offset."""
    keys = ("hits", "timely", "queued", "identified", "false", "present", "empty")
    bins = [dict.fromkeys(keys, 0) for _ in range(44)]
    for r in rows:
        onset = r["event"]["onset"]
        if r["event"]["condition"] not in pulse_study.TEST_WINDOW or not 60 <= onset <= 91:
            raise ValueError("a complete window inside the hold is required")
        data = r["data"][method]
        delay = 0.0
        for t, (out, truth, s) in enumerate(
            zip(data["frames"], r["truth"], data["selections"], strict=True)
        ):
            delay = max(0, delay - 40) + out[8]
            if not onset - 8 <= t <= onset + 35:
                continue
            d = bins[t - onset + 8]
            if r["case"] == "empty":
                if truth[1]:
                    raise ValueError("invalid empty control")
                d["empty"] += 1
                d["false"] += int(out[1] == "tracking")
            else:
                if truth[4] != "stationary" or not truth[1]:
                    raise ValueError("window outside hold")
                hit = localized(out, truth)
                d["present"] += 1
                d["hits"] += int(hit)
                d["timely"] += int(hit and out[8] <= 40)
                d["queued"] += int(hit and delay <= 40)
                d["identified"] += int(t >= onset and identified(r["event"], s))
    n = len(rows) // 3
    if not n or any(d["present"] != 2 * n or d["empty"] != n for d in bins):
        raise ValueError("missing pair in aligned window")
    data = {k: [v[k] for v in bins] for k in keys[:5]}
    if method in pulse.OPTIONS[:2]:
        data["identified"] = None
    else:
        data["identified"][:8] = [None] * 8
    return dict(start=-8, present=2 * n, empty=n, **data)


def summarize(rows, report):
    out = {}
    groups = {k: [r for r in rows if r["event"]["condition"] == k] for k in pulse_scene.CONDITIONS}
    groups["during_stop"] = [r for r in rows if r["event"]["condition"] in pulse_study.TEST_WINDOW]
    for m in pulse.OPTIONS:
        v = report["profiles"][m]
        a = tally(rows, m)
        same(a["latency_p95_ms"], v["queue"]["fifo_p95_ms"])
        if a["selection"] is not None:
            same(a["selection"]["final"], v["change"]["detector"]["correct"])
        for key, total in [("hits", "retained"), ("slots", "stationary")]:
            same(a["before_" + key] + a["after_" + key], v[total])
            same(a["window_" + key], v["change"][key])
        series = aligned(groups["during_stop"], m)
        same(sum(series["hits"][8:]), a["window_hits"])
        same(sum(series["timely"][8:]), v["change"]["timely"])
        if a["selection"] is not None:
            same(series["identified"][-1], a["selection"]["by_window_end"])
        out[m] = dict(all=a, aligned=series, **{k: tally(g, m) for k, g in groups.items()})
    return dict(
        source="secondary simulation analysis",
        stage=report["stage"],
        protocol=report["protocol"],
        time_origin="zero-based scene slot, after 48 reference frames",
        split="before t < event onset, after t >= event onset. Lamp-only uses lamp onset. All early holds follow onset.",
        window="36 frames from source onset during the stop. No lamp-only or early sources.",
        selection="Check current direction at the final frame, slot 127 before exit, or last window slot. Require first activation strictly after source onset.",
        frozen_fields="pulse.json and pulse-pilot.json before/after are fixed-slot diagnostics split at 76.",
        profiles=out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    dest = p.parse_args().out
    result = {}
    for phase, is_pilot in [("pilot", True), ("test", False)]:
        d = json.loads((BASE / ("pulse-pilot.json" if is_pilot else "pulse.json")).read_bytes())
        result[phase] = summarize(pulse_study.audit(BASE, is_pilot), d)
    if dest:
        dest.parent.mkdir(exist_ok=True, parents=True)
        save_report(dest, result)
    else:
        same(result, json.loads((BASE / "onset.json").read_bytes()))
    for name, d in result["test"]["profiles"].items():
        print(name, d["all"], d["during_stop"])
