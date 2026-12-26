"""Pilot and evaluate a matched readout on each of three fixed proposal methods."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from hiddenlight.consensus import CHECKED, RULE, Tracker
from hiddenlight.recording import digest

from .bench import checked, evaluate, filename, frozen, protocol_id, read_result, write_result
from .design import trials

CANDIDATES = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)


def code_id():
    return digest([protocol_id(), Path(__file__).read_text(), RULE.with_suffix(".py").read_text()])


def confirmed(report, support):
    rows = []
    for r, s in zip(report["frames"], report["minima"], strict=True):
        row = r.copy()
        if s is not None and s < support:
            row[1:6] = ["insufficient", "column", None, None, None]
        rows.append(row)
    return {**report, "frames": rows, "support": support}


def pilot(directory):
    """Reconstruct the selected proposal from the pilot trace, then verify membership."""
    from hiddenlight.calibration import calibrate
    from hiddenlight.consensus import leave_out
    from hiddenlight.model import Bank

    protocol = protocol_id()
    data = {method: [] for method in CHECKED}
    for trial in trials("pilot"):
        rec, _ = trial.inputs()
        cal = calibrate(rec.frames[:24], rec.frames[24:48], rec.settings, rec.geometry)
        bank = Bank(rec.geometry, rec.settings, cal, True)
        for method, base in CHECKED.items():
            trace = checked(filename(directory, trial, base, 0.5), trial, base, 0.5, protocol)
            minima = []
            for row in trace["frames"]:
                if row[1] == "tracking":
                    minima.append(float(min(leave_out(rec.frames[row[0]].hist, bank, row[3:5]))))
                else:
                    minima.append(None)
            trace["minima"] = minima
            data[method].append(trace)
    scores = {}
    chosen = {}
    for method, items in data.items():
        table = {}
        for c in CANDIDATES:
            r = evaluate([confirmed(x, c) for x in items])
            table[str(c)] = {
                k: r[k]
                for k in (
                    "coverage",
                    "false_fraction",
                    "retention",
                    "p90_error_m",
                    "meets_spatial_limits",
                    "tracks",
                    "false",
                    "empty",
                    "present",
                )
            }

        def priority(g, table=table, strict=method == "consensus"):
            v = table[g]
            if v["meets_spatial_limits"] and (not strict or v["false"] == 0):
                return 1, v["coverage"], -v["false_fraction"], float(g)
            return 0, -v["false_fraction"], v["coverage"], float(g)

        chosen[method] = float(max(table, key=priority))
        scores[method] = table
    return dict(
        stage="frozen",
        protocol=protocol,
        code=code_id(),
        proposal_threshold=0.5,
        rule="Prefer zero pilot false positions for the instrument. Enforce the 1% budget for matched baselines.",
        pilot_scores=scores,
        support=chosen,
    )


def run_tests(directory):
    from dataclasses import asdict

    from .bench import canonical

    cfg = json.loads(RULE.read_text())
    protocol = frozen()["protocol"]
    if cfg["code"] != code_id() or cfg["protocol"] != protocol:
        raise ValueError("rerun confirmation pilot after changing the method")
    directory.mkdir(exist_ok=True, parents=True)
    for t in trials("test"):
        rec, labels = t.inputs()
        k = hashlib.sha256(canonical(rec.header()))
        for f in rec.frames:
            k.update(canonical([f.seq, f.t_ns, f.phase, f.issue]))
            for a in (f.hist, f.distance_mm, f.ambient):
                k.update(a.astype("<i4", copy=False).tobytes())
        for method in CHECKED:
            path = directory / f"{t.key}-{method}.json.gz"
            if not path.exists():
                model = Tracker(rec.settings, rec.geometry, method=method)
                rows, minima = [], []
                t0 = time.perf_counter()
                for f in rec.frames:
                    if f.phase != "track":
                        model.update(f)
                        continue
                    if model.bank is None:
                        model.finish_calibration()
                    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
                    o = model.update(f)
                    dt, spent = (
                        (time.perf_counter_ns() - wall) / 1e6,
                        (time.process_time_ns() - cpu) / 1e6,
                    )
                    rows.append(
                        [
                            o.seq,
                            o.state,
                            o.reason,
                            *[
                                None if x is None else round(x, 7)
                                for x in [o.x_m, o.z_m, o.radius_m, o.weight, o.score]
                            ],
                            dt,
                            spent,
                        ]
                    )
                    minima.append(model.minimum)
                elapsed = time.perf_counter() - t0
                report = dict(
                    trial=asdict(t),
                    inputs=k.hexdigest(),
                    frames=rows,
                    minima=minima,
                    ref_s=48 / rec.settings.hz,
                    empty_refs=24,
                    hz=rec.settings.hz,
                    method=method,
                    threshold=0.5,
                    support=model.support,
                    code=cfg["code"],
                    elapsed_s=elapsed,
                    setup_and_loop_s=elapsed - sum(r[-2] for r in rows) / 1000,
                    protocol=protocol,
                    truth=[
                        [
                            label.seq,
                            label.present,
                            round(label.x, 7) if label.present else None,
                            round(label.z, 7) if label.present else None,
                            label.event,
                        ]
                        for label in labels[48:]
                    ],
                )
                write_result(path, report)
            item = read_result(path)
            if (
                item["trial"] != asdict(t)
                or item["code"] != cfg["code"]
                or item["inputs"] != k.hexdigest()
                or item["support"] != cfg["support"][method]
                or len(item["frames"]) != 242
            ):
                raise ValueError("inconsistent confirmation result")
        print(t.key, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "test"))
    p.add_argument("--out", type=Path, default=Path("work/trials"))
    args = p.parse_args()
    if args.stage == "pilot":
        print(json.dumps(pilot(args.out), sort_keys=True, indent=2, allow_nan=False))
    else:
        run_tests(args.out)
