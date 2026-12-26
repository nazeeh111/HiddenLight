"""Verify long-hold, failure and nonidentifiability controls from released spans."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from hiddenlight.recording import digest

from . import endurance as trial
from .bench import frozen, read_result
from .consensus import code_id
from .report import BASE, pack, save_report, unpack


def trace(cell):
    rows = []
    for state, reason, hit, n in cell["spans"]:
        if not isinstance(n, int) or n < 1 or type(hit) is not bool:
            raise ValueError("bad run length or outcome")
        if hit and state != "tracking":
            raise ValueError("hit without a position")
        rows.extend([(state, reason, hit)] * n)
    if len(rows) != cell["slots"] or sum(r[2] for r in rows) != cell["correct"]:
        raise ValueError("inconsistent spans")
    return rows


def longest(flags, bit):
    return max((len(list(g)) for b, g in groupby(flags) if b == bit), default=0)


def check(rows):
    tag = digest([frozen()["protocol"], code_id(), Path(trial.__file__).read_text()])
    expected = [(r, k) for r in trial.ROOMS for k in trial.CASES]
    if [(row["room"], row["case"]) for row in rows] != expected:
        raise ValueError("incomplete stress set")
    indexed = {(r["room"], r["case"]): r for r in rows}
    for row in rows:
        case = row["case"]
        if row["protocol"] != tag or set(row["methods"]) != set(trial.METHODS):
            raise ValueError("invalid stress protocol")
        n = trial.SLOTS if case == "empty" or case.startswith("hold") else 242
        for cell in row["methods"].values():
            spans = trace(cell)
            if len(spans) != n:
                raise ValueError("incomplete exposure")
            positives = set(range(12, n))
            if case in ("impostor", "empty"):
                positives = set()
            elif case == "replace":
                positives = set(range(12, 100))
            elif case == "faults":
                positives -= set(range(164, 193))
            false = sum(s == "tracking" for i, (s, _, _) in enumerate(spans) if i not in positives)
            if (
                cell["positive"] != len(positives)
                or cell["empty"] != n - len(positives)
                or cell["false"] != false
                or any(hit for i, (_, _, hit) in enumerate(spans) if i not in positives)
            ):
                raise ValueError("truth mask and run lengths disagree")
            if case.startswith("hold"):
                hits = [r[2] for r in spans[46:]]
                if (
                    cell["stationary"] != 1500
                    or cell["retained"] != sum(hits)
                    or cell["continuous_s"] != longest(hits, True) / 25
                    or cell["max_break_s"] != longest(hits, False) / 25
                    or cell["loss_s"] != (hits.index(False) / 25 if False in hits else None)
                    or cell["windows"] != [sum(hits[j : j + 250]) for j in range(0, 1500, 250)]
                ):
                    raise ValueError("stationary trace mismatch")
    for room in trial.ROOMS:
        for pos, neg in [("ambiguous", "impostor"), ("carry", "replace")]:
            a, b = indexed[room, pos], indexed[room, neg]
            if a["inputs"] != b["inputs"]:
                raise ValueError("observational twins received different inputs")
            for m in trial.METHODS:
                left = [v[:2] for v in trace(a["methods"][m])]
                right = [v[:2] for v in trace(b["methods"][m])]
                if left != right:
                    raise ValueError("decisions depend on the hidden label")


def recovery(group, start, end):
    # Start the clock at the first usable opportunity. Time out before a new event.
    dt = [next((i / 25 for i, v in enumerate(s[start:end]) if v[2]), None) for s in group]
    observed = [d for d in dt if d is not None]
    return dict(
        times_s=dt,
        resolved=len(observed),
        censored=len(dt) - len(observed),
        conditional_median_s=float(np.median(observed)) if observed else None,
        limit_s=(end - start) / 25,
    )


def profile(rows, method):
    by_case = {k: [r["methods"][method] for r in rows if r["case"] == k] for k in trial.CASES}
    negative = by_case["empty"]
    n = len(negative)
    empty = dict(
        slots=sum(c["slots"] for c in negative),
        emitted=sum(c["false"] for c in negative),
        takes_with_emission=sum(c["false"] > 0 for c in negative),
        worst_continuous_s=max(
            longest([s == "tracking" for s, _, _ in trace(c)], True) for c in negative
        )
        / 25,
        states=dict(Counter(s for c in negative for s, _, _ in trace(c))),
    )
    holds = {}
    for k in ("hold-35", "hold-65", "hold-100"):
        group = by_case[k]
        loss = [c["loss_s"] for c in group]
        # Right censor unbroken holds at 60 s, retaining genuine misses at onset.
        first = [60 if v is None else v for v in loss]
        holds[k] = dict(
            slots=n * 1500,
            retained=sum(c["retained"] for c in group),
            fraction=sum(c["retained"] for c in group) / (n * 1500),
            by_room=[c["retained"] for c in group],
            seconds_to_first_miss=loss,
            mean_unbroken_prefix_s=float(np.mean(first)),
            perfect_holds=loss.count(None),
            worst_break_s=max(c["max_break_s"] for c in group),
            median_longest_run_s=float(np.median([c["continuous_s"] for c in group])),
            ten_second_hits=np.sum([c["windows"] for c in group], axis=0).tolist(),
            ten_second_denominator=n * 250,
            states=dict(Counter(s for c in group for s, _, _ in trace(c)[46:])),
        )
    group = [trace(c) for c in by_case["faults"]]
    faults = dict(
        recovery={
            k: recovery(group, a, b)
            for k, a, b in [
                ("entry", 12, 46),
                ("first_gap", 64, 89),
                ("clip", 95, 112),
                ("second_gap", 114, 132),
                ("return", 193, 242),
            ]
        },
        emits_in_gaps=sum(s[j][0] == "tracking" for s in group for j in [60, 61, 62, 63, 112, 113]),
        emits_in_clip=sum(s[j][0] == "tracking" for s in group for j in range(89, 95)),
        emits_on_moved_mount=sum(s[j][0] == "tracking" for s in group for j in range(132, 177)),
        post_remount_empty_emits=sum(s[j][0] == "tracking" for s in group for j in range(177, 193)),
        recalibration_slots=48 * n,
    )
    twins = {}
    for k, pos, neg, start in [
        ("static", "ambiguous", "impostor", 12),
        ("replacement", "carry", "replace", 100),
    ]:
        hits = sum(r[2] for c in by_case[pos] for r in trace(c)[start:])
        emit = sum(r[0] == "tracking" for c in by_case[neg] for r in trace(c)[start:])
        twins[k] = dict(slots=(242 - start) * n, localized=hits, emitted=emit, false_if_empty=emit)
    return dict(empty=empty, holds=holds, faults=faults, twins=twins)


def summarize(rows):
    check(rows)
    return dict(
        source="simulation",
        rooms=trial.ROOMS,
        hz=25,
        methods={m: profile(rows, m) for m in trial.METHODS},
        calibration_slots=(len(rows) + len(trial.ROOMS)) * 48,
        empty_reference_slots=(len(rows) + len(trial.ROOMS)) * 24,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=Path, help="endurance directory after all rooms are complete")
    p.add_argument("--out", type=Path, default=BASE)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.trials:
        rows = read_result(args.trials / "endurance.json.gz")
        check(rows)
        path = args.out / "endurance.jsonl.gz"
        if path.exists():
            if rows != unpack(path):
                raise ValueError("refuse to overwrite existing spans")
        else:
            with path.open("xb") as f:
                f.write(pack(rows))
    else:
        rows = unpack(BASE / "endurance.jsonl.gz")
    out = summarize(rows)
    save_report(args.out / "endurance.json", out)
    for m, data in out["methods"].items():
        print(
            m,
            "hits",
            [v["retained"] for v in data["holds"].values()],
            "false",
            data["empty"]["emitted"],
        )


if __name__ == "__main__":
    main()
