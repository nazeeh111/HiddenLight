"""Check paired optical transport traces and aggregate at the block level."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import transport as sim
from . import transport_study as study
from .bench import evaluate, read_result
from .report import BASE, benchmark_hash, pack, save_report, unpack


def collect(folder, blocks):
    rows = []
    tag = study.fingerprint()
    for i in blocks:
        for channel in sim.CHANNELS:
            for case in sim.PANELS:
                row = read_result(folder / (study.key(i, channel, case) + ".gz"))
                rows.append(study.check(row, i, channel, case, tag))
    return rows


def localized(out, label):
    return bool(label[1] and out[1] == "tracking" and math.dist(out[3:5], label[2:4]) <= 0.15)


def metrics(rows, method):
    """No removal of unknown, interrupted, untracked or inaccurate slots."""
    args = [dict(truth=row["truth"], frames=row["data"][method]["frames"]) for row in rows]
    result = evaluate(args)
    phases = Counter()
    losses = Counter()
    entry = []
    for row, item in zip(rows, args, strict=True):
        emitted = 0
        first = None
        hold_misses = 0
        for t, (label, out) in enumerate(zip(item["truth"], item["frames"], strict=True)):
            hit = localized(out, label)
            if hit and first is None:
                first = (t - sim.ENTRY) / 25
            if label[4] == "stationary":
                if not hit:
                    losses[out[1] if out[1] != "tracking" else "mislocalized"] += 1
                    hold_misses += 1
                phase = "before" if t < sim.CHANGE else "after"
                phases[phase + "_hits"] += int(hit)
                phases[phase + "_total"] += 1
            elif not label[1] and out[1] == "tracking":
                emitted += 1
                category = (
                    "control"
                    if row["case"] == "empty"
                    else "post_exit"
                    if t >= sim.EXIT
                    else "early"
                )
                phases[category + "_false"] += 1
        if row["case"] == "empty":
            phases["empty_takes"] += 1
            phases["false_empty_takes"] += int(emitted > 0)
        else:
            phases["target_takes"] += 1
            phases["unbroken"] += int(hold_misses == 0)
            if first is not None:
                entry.append(first)
    keys = (
        "before_hits",
        "before_total",
        "after_hits",
        "after_total",
        "control_false",
        "post_exit_false",
        "early_false",
        "empty_takes",
        "false_empty_takes",
        "target_takes",
        "unbroken",
    )
    if result["false"] != sum(
        phases[k] for k in ("early_false", "post_exit_false", "control_false")
    ):
        raise ValueError("false reports do not add up")
    return dict(
        **result,
        **{k: phases[k] for k in keys},
        missed_stops=dict(losses),
        never_localized=phases["target_takes"] - len(entry),
        median_first_hit_s=float(np.median(entry)) if entry else None,
        rejected=sum(row["data"][method]["issue"] is not None for row in rows),
        setup_s=sum(row["data"][method]["setup_s"] for row in rows),
    )


def validate(rows):
    freeze = json.loads(study.FREEZE.read_bytes())
    tag = study.fingerprint()
    if (
        freeze["protocol"] != tag
        or freeze["pilot"] != list(study.PILOT)
        or freeze["test"] != list(study.TEST)
    ):
        raise ValueError("unexpected pilot or evaluation")
    if set(study.PILOT) & set(study.TEST):
        raise ValueError("pilot overlap")
    known = set()
    index = 0
    for block in study.TEST:
        profiles = set()
        for channel in sim.CHANNELS:
            references = set()
            for case in sim.PANELS:
                r = study.check(rows[index], block, channel, case, tag)
                if r["inputs"] in known:
                    raise ValueError("reused recording")
                known.add(r["inputs"])
                profiles.add(r["profile"])
                references.add((r["references"], r["profile"]))
                index += 1
            if len(references) != 1:
                raise ValueError("unmatched calibration observations")
        if len(profiles) != len(sim.CHANNELS):
            raise ValueError("incorrect channel profile")
    if index != len(rows):
        raise ValueError("unexpected results")


def compare(rows):
    # Each contrast is first averaged within a complete room/object/visit
    # block. Resample the whole block, preserving all comparisons.
    items = {}
    for r in rows:
        if r["case"] == "empty":
            continue
        for m, v in r["data"].items():
            hits = [int(localized(f, y)) for f, y in zip(v["frames"], r["truth"], strict=True)]
            items[(r["block"], r["channel"], r["case"], m)] = np.mean(hits[sim.HOLD : sim.EXIT])
    rng = np.random.default_rng(83413)
    n = len(study.TEST)
    draws = rng.integers(0, n, size=(10000, n))

    def contrast(a, b):
        delta = []
        for block in study.TEST:

            def mean_match(key, block=block):
                values = [
                    x
                    for (i, *attrs), x in items.items()
                    if i == block
                    and all(k is None or z == k for k, z in zip(key, attrs, strict=True))
                ]
                return float(np.mean(values))

            delta.append(mean_match(a) - mean_match(b))
        means = np.array(delta)[draws].mean(axis=1)
        return dict(
            difference=float(np.mean(delta)),
            room_bootstrap_95=np.quantile(means, [0.025, 0.975]).tolist(),
            blocks_better=sum(d > 0 for d in delta),
            blocks_worse=sum(d < 0 for d in delta),
        )

    out = {}
    for m in study.METHODS:
        out[m + "/diffuse-retrace"] = contrast((None, "diffuse", m), (None, "retrace", m))
        out[m + "/first-linear"] = contrast(("first", None, m), ("linear", None, m))
    for panel in sim.PANELS[1:]:
        out[panel + "/mixed-diagonal"] = contrast((None, panel, "mixed"), (None, panel, "diagonal"))
        out[panel + "/mixed-consensus"] = contrast(
            (None, panel, "mixed"), (None, panel, "consensus")
        )
    return out


def summarize(rows):
    validate(rows)
    grouped = {"all": rows}
    for channel in sim.CHANNELS:
        same = [r for r in rows if r["channel"] == channel]
        grouped[channel] = same
        for case in sim.PANELS:
            grouped[channel + "/" + case] = [r for r in same if r["case"] == case]
    for challenge in ("broad", "local"):
        grouped[challenge] = [r for r in rows if sim.room(r["block"]).challenge == challenge]
    for level in (600, 1200):
        selected = [r for r in rows if sim.room(r["block"]).total == level]
        grouped[str(level)] = selected
        for case in sim.PANELS[1:]:
            grouped[f"{level}/{case}"] = [r for r in selected if r["case"] == case]
    result = {key: {m: metrics(g, m) for m in study.METHODS} for key, g in grouped.items()}
    return dict(
        scope="independent synthetic forward model, finite panels and idealized readouts",
        protocol=study.fingerprint(),
        takes=len(rows),
        blocks=len(study.TEST),
        contrasts=compare(rows),
        profiles=result,
        empty_reference_frames=len(rows) * sim.REF,
        reference_s=len(rows) * 2 * sim.REF / 25,
        wall_samples_per_zone=4,
        panel_samples=9,
        arrival_cycles=sim.CYCLES,
    )


def regenerate(rows):
    """Regenerate all six exposures of one block, including both readouts."""
    for (channel, case, rec, _), row in zip(
        sim.synthesize(study.TEST.start), rows[:6], strict=True
    ):
        if (channel, case) != (row["channel"], row["case"]) or benchmark_hash(rec) != row["inputs"]:
            raise ValueError("failed to regenerate a finite-panel exposure")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=Path)
    p.add_argument("--out", type=Path, default=BASE)
    args = p.parse_args()
    trace = "transport.jsonl.gz"
    rows = collect(args.trials / "test", study.TEST) if args.trials else unpack(BASE / trace)
    report = summarize(rows)
    if args.trials:
        args.out.mkdir(exist_ok=True, parents=True)
        path = args.out / trace
        if path.exists():
            if unpack(path) != rows:
                raise ValueError("choose a fresh output folder")
        else:
            with path.open("xb") as stream:
                stream.write(pack(rows))
    save_report(args.out / "transport.json", report)
    print("method, stationary hits, false reports, timely hits")
    for method, metrics_row in report["profiles"]["all"].items():
        print(method, metrics_row["retained"], metrics_row["false"], metrics_row["timely"])
