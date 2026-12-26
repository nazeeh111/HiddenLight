"""Aggregate the exact matched traces. Recheck published arithmetic without PyTorch."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from hiddenlight.consensus import CHECKED, RULE
from hiddenlight.recording import canonical
from hiddenlight.tracker import METHODS

from .bench import ROOT, checked, evaluate, filename, frozen, read_result
from .consensus import code_id
from .design import DRIFTS, LIMITS, trials

ALL = (*METHODS, *CHECKED, "upstream", "cnn")
BASE = ROOT / "results"


def benchmark_hash(rec):
    h = hashlib.sha256(canonical(rec.header()))
    for f in rec.frames:
        h.update(canonical([f.seq, f.t_ns, f.phase, f.issue]))
        for a in (f.hist, f.distance_mm, f.ambient):
            if a is not None:
                h.update(a.astype("<i4", copy=False).tobytes())
    return h.hexdigest()


def pack(items):
    return gzip.compress(b"".join(canonical(x) + b"\n" for x in items), compresslevel=6, mtime=0)


def unpack(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def collect(folder):
    gates = frozen()
    extra = json.loads(RULE.read_text())
    if extra["code"] != code_id():
        raise ValueError("confirmation policy changed")
    net = json.loads((BASE / "temporal.json").read_text())
    if net["weights_sha256"] != hashlib.sha256((BASE / "temporal.npz").read_bytes()).hexdigest():
        raise ValueError("weights differ from frozen network")
    rows = []
    for t in trials("test"):
        for method in ALL:
            if method in CHECKED or method == "cnn":
                r = read_result(folder / f"{t.key}-{method}.json.gz")
                if method == "cnn":
                    if r["weights"] != net["weights_sha256"] or r["threshold"] != net["threshold"]:
                        raise ValueError("wrong network")
                elif (
                    r["code"] != extra["code"]
                    or r["threshold"] != 0.5
                    or r["support"] != extra["support"][method]
                ):
                    raise ValueError("wrong confirmation rule")
            else:
                q = None if method == "upstream" else gates["thresholds"][method]
                r = checked(filename(folder, t, method, q), t, method, q, gates["protocol"])
            rows.append(r)
    return rows


def policy_check(r, method, policies):
    gates, extra, net = policies
    if method in CHECKED:
        if (
            r["code"] != extra["code"]
            or r["threshold"] != extra["proposal_threshold"]
            or r["support"] != extra["support"][method]
            or len(r["minima"]) != 242
        ):
            raise ValueError("mismatched column checks")
        for row, support in zip(r["frames"], r["minima"], strict=True):
            if support is None:
                if row[1] == "tracking" or row[2] == "column":
                    raise ValueError("missing confirmation score")
            elif not np.isfinite(support) or (support >= r["support"]) != (row[1] == "tracking"):
                raise ValueError("position and confirmation threshold disagree")
    elif method == "cnn":
        if (
            r["weights"] != net["weights_sha256"]
            or r["threshold"] != net["threshold"]
            or any((row[1] == "tracking") != (row[6] >= net["threshold"]) for row in r["frames"])
        ):
            raise ValueError("neural readout differs from frozen rule")
    elif r["threshold"] != (None if method == "upstream" else gates["thresholds"][method]):
        raise ValueError("unexpected test-time threshold")


def validate(rows):
    from dataclasses import asdict

    gates = frozen()
    extra = json.loads(RULE.read_bytes())
    net = json.loads((BASE / "temporal.json").read_bytes())
    if (
        extra["code"] != code_id()
        or extra["protocol"] != gates["protocol"]
        or net["protocol"] != gates["protocol"]
        or net["weights_sha256"] != hashlib.sha256((BASE / "temporal.npz").read_bytes()).hexdigest()
        or net["architecture_sha256"]
        != hashlib.sha256(Path(__file__).with_name("conv.py").read_bytes()).hexdigest()
    ):
        raise ValueError("frozen procedure or weights changed")
    if len(rows) != len(ALL) * len(list(trials("test"))):
        raise ValueError("need a complete matched evaluation")
    keys = set()
    for trial, block in zip(
        trials("test"), (rows[i : i + len(ALL)] for i in range(0, len(rows), len(ALL))), strict=True
    ):
        if len({r["inputs"] for r in block}) != 1 or block[0]["inputs"] in keys:
            raise ValueError("mismatched or duplicated streams")
        keys.add(block[0]["inputs"])
        for r, m in zip(block, ALL, strict=True):
            if (
                r["method"] != m
                or r["trial"] != asdict(trial)
                or r["protocol"] != gates["protocol"]
                or len(r["frames"]) != 242
                or r["truth"] != block[0]["truth"]
                or r["ref_s"] != 1.92
                or r["empty_refs"] != 24
            ):
                raise ValueError(f"unmatched trial {trial.key}, {m}")
            policy_check(r, m, (gates, extra, net))
            for i, (x, y) in enumerate(zip(r["frames"], r["truth"], strict=True), start=48):
                if i != x[0] or i != y[0] or x[8] < 0 or x[9] < 0 or type(y[1]) is not bool:
                    raise ValueError("invalid sequence or timing")
                if x[1] != "tracking" and any(v is not None for v in x[3:6]):
                    raise ValueError("position supplied during abstention")
                if not all(np.isfinite(v) for v in x[3:] if v is not None):
                    raise ValueError("nonfinite decision or latency")
                if (x[1] == "tracking") != (
                    x[3] is not None and x[4] is not None and x[5] is not None
                ):
                    raise ValueError("invalid location fields")


def _emission_reject(run, cut):
    rows = [v.copy() for v in run["frames"]]
    for row in rows:
        if row[1] == "tracking" and row[6] < cut:
            row[1:6] = ["insufficient", "spread", None, None, None]
    return {**run, "frames": rows}


def _quant(x, q=0.5):
    return float(np.quantile(x, q)) if x else None


def _gap(bits):
    return max((len(list(g)) for status, g in itertools.groupby(bits) if not status), default=0)


def _starts(bits):
    return sum(curr and (not i or not bits[i - 1]) for i, curr in enumerate(bits))


def _cuts(counts):
    # Exact enumeration of the empirical four-room cluster bootstrap.
    a = np.array(counts, float)
    indices = np.array(list(itertools.product(range(len(a)), repeat=len(a))))
    s = a[indices].sum(axis=1)
    if np.any(s[:, 1] == 0):
        return None
    return np.quantile(s[:, 0] / s[:, 1], [0.025, 0.975]).tolist()


def _mean(x):
    return float(np.mean(x)) if x else None


def detailed(runs):
    metrics = evaluate(runs)
    tally = Counter()
    states = {"present": Counter(), "empty": Counter()}
    durations = {"entry": [], "return": [], "exit": []}
    gaps = []
    false_runs = []
    radius = []
    exposure_slots = 0
    rooms = {i: Counter() for i in sorted({r["trial"]["room"] for r in runs})}
    for r in runs:
        labels = r["truth"]
        rows = r["frames"]
        exposure_slots += len(rows) + round(r["ref_s"] * r["hz"])
        room = rooms[r["trial"]["room"]]
        correct = []
        false = []
        timely = []
        for row, label in zip(rows, labels, strict=True):
            _, state, reason, x, z, _, _, _, wall, cpu = row
            _, positive, tx, tz, event = label
            states["present" if positive else "empty"][state] += 1
            if positive and state == "tracking":
                radius.append(row[5])
            localized = state == "tracking" and positive and np.hypot(x - tx, z - tz) <= 0.15
            correct.append(bool(localized))
            false.append(state == "tracking" and not positive)
            timely.append(bool(localized and wall <= 40))
            tally["on_cpu"] += int(localized and cpu <= 40)
            tally["post_exit_false"] += int(false[-1] and event == "exit")
            tally["early_false"] += int(
                false[-1] and r["trial"]["case"] == "stop" and event == "empty"
            )
            tally["late_slots"] += int(wall > 40)
            tally["late_tracks"] += int(wall > 40 and state == "tracking")
            tally["still_on_time"] += int(timely[-1] and event == "stationary")
            tally["rejected_columns"] += int(reason == "column")
            room["timely"] += int(timely[-1])
            room["correct"] += int(localized)
            room["false"] += int(false[-1])
            room["empty"] += int(not positive)
            room["present"] += int(positive)
            room["still_hits"] += int(event == "stationary" and localized)
            room["still"] += int(event == "stationary")
        tally["false_episodes"] += _starts(false)
        false_runs.extend(len(list(g)) / r["hz"] for flag, g in itertools.groupby(false) if flag)
        if r["trial"]["case"] == "empty":
            tally["empty_takes"] += 1
            tally["empty_takes_with_emission"] += int(any(false))
            tally["false_empty_control_slots"] += sum(false)
        else:
            steady = correct[46:150]
            tally["stops"] += 1
            acquired = any(correct[41:46])
            tally["arrived"] += acquired
            if acquired:
                tally["kept_when_acquired"] += sum(steady)
                tally["unbroken"] += int(all(steady))
                tally["end_supported"] += steady[-1]
            gaps.append(_gap(steady) / 25)
            for event, a, b in (("entry", 12, 46), ("return", 193, 242), ("exit", 164, 193)):
                if event == "exit":
                    status = [r[1] == "absent" for r in rows]
                else:
                    status = correct
                if any(status[a:b]):
                    durations[event].append(status[a:b].index(True) / 25)
    n = metrics["present"]
    intervals = {}
    for name, num, den in (
        ("coverage", "correct", "present"),
        ("timely", "timely", "present"),
        ("false", "false", "empty"),
        ("retention", "still_hits", "still"),
    ):
        intervals[name] = _cuts([[c[num], c[den]] for c in rooms.values()])
    return dict(
        **metrics,
        conditional_retention=tally["kept_when_acquired"] / (104 * tally["arrived"])
        if tally["arrived"]
        else None,
        counts=dict(tally),
        states={k: dict(v) for k, v in states.items()},
        max_break_s=max(gaps, default=None),
        longest_false_s=max(false_runs, default=0),
        median_false_duration_s=_quant(false_runs),
        median_radius_m=_quant(radius),
        acquisition_slots=exposure_slots,
        timely_per_thousand_acquired=1000 * metrics["timely"] / exposure_slots,
        stationary_timely_coverage=tally["still_on_time"] / metrics["stationary"]
        if metrics["stationary"]
        else None,
        median_max_break_s=_quant(gaps),
        response={
            k: dict(
                resolved=len(v),
                censored=tally["stops"] - len(v),
                median_s=_quant(v),
                p90_s=_quant(v, 0.9),
            )
            for k, v in durations.items()
        },
        scene_slots=sum(len(r["frames"]) for r in runs),
        cpu_deadline_coverage=tally["on_cpu"] / n if n else None,
        median_loop_overhead_s=_quant([r["setup_and_loop_s"] for r in runs]),
        reference_seconds=sum(r["ref_s"] for r in runs),
        empty_reference_frames=sum(r["empty_refs"] for r in runs),
        by_room={str(i): dict(c) for i, c in rooms.items()},
        room_bootstrap_95=intervals,
    )


def summarize(rows):
    validate(rows)
    groups = {method: [r for r in rows if r["method"] == method] for method in ALL}
    cut = frozen()["thresholds"]["upstream"]
    groups["upstream-reject"] = [_emission_reject(r, cut) for r in groups["upstream"]]
    raw = {method: detailed(items) for method, items in groups.items()}
    drifts = {}
    for drift in DRIFTS:
        drifts[drift] = {
            m: evaluate([r for r in items if r["trial"]["drift"] == drift])
            for m, items in groups.items()
        }
    result = dict(provenance="simulation only", limits=LIMITS, profiles=raw, backgrounds=drifts)
    # Each improvement is paired by room, with the corresponding empty penalty visible.
    primary = raw["consensus"]["by_room"]
    effects = {}
    for m, v in raw.items():
        paired = []
        for k, p in primary.items():
            other = v["by_room"][k]
            paired.append([p["correct"] - other["correct"], p["present"]])
        effects[m] = dict(
            difference=raw["consensus"]["coverage"] - v["coverage"],
            interval=_cuts(paired),
            false_change=raw["consensus"]["false_fraction"] - v["false_fraction"],
        )
    result["paired_coverage_difference"] = effects
    # Pre-specified two-by-two design. Contrast counts within each room at
    # the shared motion threshold and input cost. All effects are proportions.
    crossed = {}
    for contrast, factors in {
        "zone_minus_global_projected": {"guarded": 1, "nominal": -1},
        "zone_minus_global_fixed": {"fixed": 1, "nominal-fixed": -1},
        "projection_minus_fixed_zone": {"guarded": 1, "fixed": -1},
        "projection_minus_fixed_global": {"nominal": 1, "nominal-fixed": -1},
        "interaction": {"guarded": 1, "nominal": -1, "fixed": -1, "nominal-fixed": 1},
    }.items():
        stats = {}
        for q, num, den in (
            ("coverage", "correct", "present"),
            ("retention", "still_hits", "still"),
            ("false", "false", "empty"),
        ):
            counts = []
            for i, b in primary.items():
                numerator = sum(a * raw[k]["by_room"][i][num] for k, a in factors.items())
                counts.append([numerator, b[den]])
            stats[q] = dict(
                difference=sum(c[0] for c in counts) / sum(c[1] for c in counts),
                room_bootstrap_95=_cuts(counts),
            )
        crossed[contrast] = stats
    result["crossed_ablation"] = crossed
    return result


def save_report(path, report):
    data = json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if path.exists() and path.read_text() != data:
        raise ValueError(f"{path} already contains a different report")
    if not path.exists():
        with path.open("x") as f:
            f.write(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--trials", type=Path, help="folder of complete trials, otherwise use published traces"
    )
    p.add_argument("--out", type=Path, default=BASE)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.trials:
        rows = collect(args.trials)
        validate(rows)
        target = args.out / "online.jsonl.gz"
        if target.exists():
            if unpack(target) != rows:
                raise ValueError("choose a new output folder")
        else:
            with target.open("xb") as f:
                f.write(pack(rows))
    else:
        rows = unpack(BASE / "online.jsonl.gz")
    result = summarize(rows)
    save_report(args.out / "online.json", result)
    for method, item in result["profiles"].items():
        print(
            method, item["localizations"], item["timely"], item["false"], item["meets_all_limits"]
        )


if __name__ == "__main__":
    main()
