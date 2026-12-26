"""Publish and recheck the actual pilot trials, including rejected thresholds.

The heavier --refit step reconstructs temporary trial files from the published
traces. It runs the original selection and regenerates the pilot input streams.
It never optimizes on a held-out frame or replaces the frozen policy files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from dataclasses import asdict
from pathlib import Path

from experiments import bench, consensus, endurance, predictive
from experiments.design import THRESHOLDS, trials
from experiments.report import BASE, benchmark_hash, pack, unpack
from hiddenlight import content_id
from hiddenlight import predictive as gate

PRIMARY = "pilot.jsonl.gz"
SEQUENTIAL = "predictive-pilot.jsonl.gz"


def design():
    for trial in trials("pilot"):
        for method in (*bench.PILOT, "upstream"):
            for cut in [None] if method == "upstream" else THRESHOLDS:
                yield trial, method, cut


def check_primary(rows):
    reference = bench.frozen()
    matched = {}
    for r, (trial, method, cut) in zip(rows, design(), strict=True):
        if (
            r["protocol"] != reference["protocol"]
            or r["threshold"] != cut
            or r["trial"] != asdict(trial)
            or r["method"] != method
            or len(r["frames"]) != 242
            or r["inputs"] != reference["pilot_inputs"][trial.key]
            or matched.setdefault(trial.key, r["truth"]) != r["truth"]
        ):
            raise ValueError("unpaired primary pilot or gate")
    if len(matched) != 20:
        raise ValueError("missing pilot recordings")


def check_sequential(rows):
    reference = json.loads(predictive.FREEZE.read_bytes())
    if predictive.pilot_receipt(rows) != reference:
        raise ValueError("sequential pilot inputs, counts or boundary have changed")
    if any(
        r["protocol"] != reference["protocol"]
        or r["fields"] != list(predictive.INDEX)
        or r["source"] != "simulation"
        or r["room"] in predictive.TEST
        for r in rows
    ):
        raise ValueError("invalid pilot procedure")


def check_decisions(rows):
    """Post-hoc integrity check. The next recorded probe reveals the preceding mode.

    This uses the next *log entry* to check computation, never to make or
    overwrite an inference. The final frame has no following probe, and its
    reset cause cannot be fully recovered from this record.
    """
    checked = confirmed = last = 0
    for row in rows:
        a, b = [row["data"][k] for k in predictive.METHODS]
        before = 0.0
        for i, (base, cur) in enumerate(zip(a, b, strict=True)):
            if i + 1 < len(b):
                after = b[i + 1]
                if (
                    cur[7] is None
                    or after[5] is None
                    or math.dist(cur[5:7], after[5:7]) > gate.MAX_JUMP_M
                ):
                    expected = 0.0
                else:
                    delta = min(gate.MAX_STEP, gate.BET * cur[7] / gate.SCALE - 0.5 * gate.BET**2)
                    expected = max(0.0, min(gate.BOUNDARY + gate.HEADROOM, before + delta))
                if not math.isclose(cur[8], expected, abs_tol=1e-9, rel_tol=1e-10):
                    raise ValueError("unexpected sequential reset")
                checked += 1
            else:
                last += 1
            before = cur[8]
            supported = (
                base[0] == "tracking"
                and before >= gate.BOUNDARY
                and cur[5] is not None
                and math.dist(base[2:4], cur[5:7]) <= gate.MAX_JUMP_M
            )
            if supported != (cur[0] == "tracking") or (supported and cur[2:5] != base[2:5]):
                raise ValueError("sequential emission does not match the gate")
            confirmed += int(supported)
    return dict(checked_transitions=checked, confirmed=confirmed, unobserved_terminal_modes=last)


def refit(main, seq):
    from scripts.compare import same

    # Some managed hosts allow removal of the trial files but keep an
    # empty temporary directory. No validation failure is suppressed.
    with tempfile.TemporaryDirectory(prefix="pilot-", ignore_cleanup_errors=True) as folder:
        dest = Path(folder)
        regenerated = {}
        for r, (trial, method, cut) in zip(main, design(), strict=True):
            if trial.key not in regenerated:
                regenerated[trial.key] = benchmark_hash(trial.inputs()[0])
            if regenerated[trial.key] != r["inputs"]:
                raise ValueError("pilot measurements differ on regeneration")
            bench.write_result(bench.filename(dest, trial, method, cut), r)
        same(json.loads(json.dumps(bench.select(dest))), bench.frozen())
        same(consensus.pilot(dest), json.loads(consensus.RULE.read_bytes()))
    for row in seq:
        rec, _ = endurance.sequence(row["room"], row["case"])
        if content_id(rec) != row["inputs"]:
            raise ValueError("sequential pilot measurement changed")
    print("All 28 pilot recordings and selected thresholds reproduced.")


def publish(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if not path.exists():
        data = pack(rows)
        with path.open("xb") as dest:
            dest.write(data)
    if rows != unpack(path):
        raise ValueError("choose a different output folder")
    print(name, len(rows), hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


def check(main, seq):
    check_primary(main)
    check_sequential(seq)
    return check_decisions(seq)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish", type=Path, help="read local trial folders under this directory")
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    if args.publish:
        main = [
            bench.read_result(bench.filename(args.publish / "trials", t, m, c))
            for t, m, c in design()
        ]
        seq = [
            bench.read_result(args.publish / "predictive" / "pilot" / f"{i}-{k}.json.gz")
            for i in predictive.PILOT
            for k in predictive.CASES
        ]
        check(main, seq)
        publish(args.out, PRIMARY, main)
        publish(args.out, SEQUENTIAL, seq)
    else:
        main, seq = (unpack(BASE / k) for k in (PRIMARY, SEQUENTIAL))
    print("Pilot", check(main, seq), flush=True)
    print("Test", check_decisions(unpack(BASE / "predictive.jsonl.gz")), flush=True)
    if args.refit:
        refit(main, seq)
