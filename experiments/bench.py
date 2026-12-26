"""Simulated paired trials. Benchmark artifacts contain no hardware or private files."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from hiddenlight.recording import canonical, digest
from hiddenlight.tracker import METHODS, Tracker

from .design import LIMITS, THRESHOLDS, UPSTREAM_GATES, design, trials
from .upstream import Upstream

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "src/hiddenlight/thresholds.json"
PILOT = ("guarded", "grid", "particle", "ema", "gated-ema")
FIELDS = "seq state reason x z radius weight score wall_ms cpu_ms".split()


def protocol_id():
    """Pin the exact experiment code and design before evaluation."""
    files = ["experiments/design.py", "experiments/upstream.py", "experiments/bench.py"]
    files += [
        "src/hiddenlight/" + s + ".py"
        for s in ("model", "calibration", "tracker", "recording", "simulate")
    ]
    return digest([design(), [(ROOT / f).read_text() for f in files]])


def local_run(rec, method, threshold):
    tracker = Tracker(rec.settings, rec.geometry, method=method, threshold=threshold)
    for f in rec.frames:
        if f.phase != "track":
            tracker.update(f)
            continue
        if tracker.bank is None:
            tracker.finish_calibration()
        wall, cpu = time.perf_counter_ns(), time.process_time_ns()
        obs = tracker.update(f)
        yield obs, (time.perf_counter_ns() - wall) / 1e6, (time.process_time_ns() - cpu) / 1e6


def _round(x):
    return None if x is None else round(x, 7)


def run_one(method, threshold, trial, rec, truth, pf, protocol):
    start = time.perf_counter_ns()
    it = pf.run(rec) if method == "upstream" else local_run(rec, method, threshold)
    rows = []
    for obs, wall, cpu in it:
        rows.append(
            [
                obs.seq,
                obs.state,
                obs.reason,
                _round(obs.x_m),
                _round(obs.z_m),
                _round(obs.radius_m),
                _round(obs.weight),
                _round(obs.score),
                round(wall, 6),
                round(cpu, 6),
            ]
        )
    elapsed = (time.perf_counter_ns() - start) * 1e-9
    if [x[0] for x in rows] != [f.seq for f in rec.frames if f.phase == "track"]:
        raise RuntimeError("a frame was silently omitted")
    refs = [f for f in rec.frames if f.phase != "track"]
    # Stable hash of actual input counts, independent of gzip and JSON formatting.
    key = hashlib.sha256(canonical(rec.header()))
    for f in rec.frames:
        key.update(canonical([f.seq, f.t_ns, f.phase, f.issue]))
        for a in (f.hist, f.distance_mm, f.ambient):
            if a is not None:
                key.update(a.astype("<i4", copy=False).tobytes())
    return dict(
        trial=asdict(trial),
        method=method,
        threshold=threshold,
        protocol=protocol,
        inputs=key.hexdigest(),
        frames=rows,
        ref_s=len(refs) / rec.settings.hz,
        empty_refs=sum(f.phase == "empty" for f in refs),
        hz=rec.settings.hz,
        elapsed_s=round(elapsed, 6),
        setup_and_loop_s=round(elapsed - sum(r[-2] for r in rows) / 1000, 6),
        truth=[
            [t.seq, t.present, _round(t.x), _round(t.z), t.event]
            for t in truth
            if t.present is not None
        ],
    )


def write_result(path, result):
    data = canonical(result)
    with path.open("xb") as f:
        f.write(
            gzip.compress(
                hashlib.sha256(data).hexdigest().encode() + data, compresslevel=3, mtime=0
            )
        )


def read_result(path):
    payload = gzip.decompress(path.read_bytes())
    if hashlib.sha256(payload[64:]).hexdigest().encode() != payload[:64]:
        raise ValueError(f"Damaged trial {path}")
    return json.loads(payload[64:])


def filename(directory, trial, method, gate):
    return directory / f"{trial.key}-{method}-{gate}.json.gz"


def checked(path, trial, method, gate, protocol):
    r = read_result(path)
    if (
        r["trial"] != asdict(trial)
        or r["method"] != method
        or r["threshold"] != gate
        or r["protocol"] != protocol
        or len(r["frames"]) != LIMITS["slots"]
    ):
        raise ValueError(f"Stale or incomplete result {path}. Start a new results directory")
    if [row[0] for row in r["frames"]] != [row[0] for row in r["truth"]]:
        raise ValueError("truth synchronization mismatch")
    return r


def frozen():
    f = json.loads(FREEZE.read_text())
    if f["stage"] != "frozen" or f["protocol"] != protocol_id():
        raise ValueError("pilot freeze missing or stale")
    return f


def run(split, directory, *, upstream=None, only=None):
    protocol = protocol_id()
    gates = frozen()["thresholds"] if split == "test" else {}
    directory.mkdir(exist_ok=True, parents=True)
    methods = ["upstream"] if upstream else list(PILOT if split == "pilot" else METHODS)
    if only:
        if not set(only) <= set(methods):
            raise ValueError("method is not in this stage")
        methods = only
    pf = None
    for trial in trials(split):
        rec = truth = None
        for method in methods:
            levels = (None,) if upstream else THRESHOLDS if split == "pilot" else (gates[method],)
            for gate in levels:
                path = filename(directory, trial, method, gate)
                if not path.exists():
                    if rec is None:
                        rec, truth = trial.inputs()
                    if upstream and pf is None:
                        start = time.perf_counter()
                        pf = Upstream(upstream)
                        print(
                            f"Shared upstream initialization {time.perf_counter() - start:.3f} s",
                            flush=True,
                        )
                    r = run_one(method, gate, trial, rec, truth, pf, protocol)
                    write_result(path, r)
                checked(path, trial, method, gate, protocol)
        print(f"{trial.key} verified", flush=True)


def evaluate(results, rejection=None):
    """Score every scene slot. No truth enters inference or thresholding."""
    tracks, present, empty, empty_fp, hits, timely, stationary, kept = [0] * 8
    errors, wall, cpu, covered = [], [], [], []
    for r in results:
        for row, label in zip(r["frames"], r["truth"], strict=True):
            i, state, _, x, z, radius, q, _, w, c = row
            j, positive, tx, tz, event = label
            assert i == j
            track = state == "tracking" and (rejection is None or q >= rejection)
            wall.append(w)
            cpu.append(c)
            tracks += track
            if positive:
                present += 1
                stationary += event == "stationary"
                if track:
                    error = float(np.hypot(x - tx, z - tz))
                    errors.append(error)
                    covered.append(error <= radius)
                    ok = error <= LIMITS["error_m"]
                    hits += ok
                    timely += ok and w <= LIMITS["deadline_ms"]
                    kept += ok and event == "stationary"
            else:
                empty += 1
                empty_fp += track
    q90 = float(np.quantile(errors, 0.9)) if errors else None
    p95 = float(np.quantile(wall, 0.95))
    feasible = bool(
        empty
        and errors
        and empty_fp / empty <= LIMITS["false_fraction"]
        and q90 <= LIMITS["p90_error_m"]
    )
    return dict(
        present=present,
        empty=empty,
        false=empty_fp,
        tracks=tracks,
        false_fraction=empty_fp / empty if empty else None,
        p90_error_m=q90,
        median_error_m=float(np.median(errors)) if errors else None,
        localizations=hits,
        coverage=hits / present if present else None,
        timely=timely,
        timely_coverage=timely / present if present else None,
        stationary=stationary,
        retained=kept,
        retention=kept / stationary if stationary else None,
        p95_ms=p95,
        cpu_p95_ms=float(np.quantile(cpu, 0.95)),
        within_radius=float(np.mean(covered)) if covered else None,
        meets_spatial_limits=feasible,
        meets_all_limits=feasible and p95 <= LIMITS["deadline_ms"],
    )


def select(directory):
    protocol = protocol_id()
    gates, rows, hashes = {}, {}, {}
    for method in (*PILOT, "upstream"):
        rows[method] = {}
        for gate in UPSTREAM_GATES if method == "upstream" else THRESHOLDS:
            results = []
            for trial in trials("pilot"):
                level = None if method == "upstream" else gate
                path = filename(directory, trial, method, level)
                item = checked(path, trial, method, level, protocol)
                if hashes.setdefault(trial.key, item["inputs"]) != item["inputs"]:
                    raise ValueError("pilot methods saw different inputs")
                results.append(item)
            m = evaluate(results, gate if method == "upstream" else None)
            # Statistical selection is deterministic. Wall deadlines are evaluated
            # separately so a busy host cannot tune the algorithm.
            rows[method][str(gate)] = {
                k: v
                for k, v in m.items()
                if k
                not in ("p95_ms", "cpu_p95_ms", "timely", "timely_coverage", "meets_all_limits")
            }

        def priority(key, method=method):
            m = rows[method][key]
            if m["meets_spatial_limits"]:
                return (1, m["coverage"], -m["false_fraction"], float(key))
            return (0, -m["false_fraction"], m["coverage"], float(key))

        gates[method] = float(max(rows[method], key=priority))
    for method in set(METHODS) - set(PILOT):
        gates[method] = gates["guarded"]
    eligible = [
        m for m in PILOT if m != "guarded" and rows[m][str(gates[m])]["meets_spatial_limits"]
    ]
    best = max(eligible, key=lambda m: rows[m][str(gates[m])]["coverage"], default=None)
    return dict(
        stage="frozen",
        protocol=protocol,
        thresholds=gates,
        strongest_eligible_comparator=best,
        pilot_scores=rows,
        pilot_inputs=hashes,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "select", "test"))
    p.add_argument("--out", type=Path, default=Path("work/trials"))
    p.add_argument("--upstream", type=Path, help="benchmark only the pinned upstream checkout")
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    if args.stage == "select":
        print(json.dumps(select(args.out), indent=2, sort_keys=True, allow_nan=False))
    else:
        run(args.stage, args.out, upstream=args.upstream, only=args.only)


if __name__ == "__main__":
    main()
