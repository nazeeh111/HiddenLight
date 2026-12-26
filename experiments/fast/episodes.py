"""A fixed set of long simulation episodes with whole-take false-report risk.

The two causal decisions share one forward pass. A bulk C++ interface is used
only for Monte Carlo throughput. No service or latency result comes from it.
"""

from __future__ import annotations

import argparse
import ctypes as c
import json
import math
import os
import subprocess
import sys
import tempfile
from itertools import groupby
from pathlib import Path

import numpy as np

from hiddenlight import content_id
from hiddenlight import predictive as rule
from hiddenlight.recording import Geometry, digest
from hiddenlight.simulate import _path

from .. import endurance, predictive
from ..bench import read_result, write_result
from ..report import BASE, benchmark_hash, pack, save_report, unpack
from . import run as native

HERE = Path(__file__).resolve().parent
CONTROL = range(301, 601)
CROSS = (81, 92, 104)
RECEIPT = BASE / "episodes-check.json"
METHODS = ("consensus", "predictive")
PARAMS = [rule.SCALE, rule.BET, rule.BOUNDARY, rule.MAX_STEP, rule.HEADROOM, rule.MAX_JUMP_M]


def schedule():
    for i in CONTROL:
        yield i, "empty"
        if i < CONTROL.start + 30:
            yield i, "hold-65"
            yield i, "hold-100"


def fingerprint():
    parent = predictive.protocol()
    if parent != json.loads(predictive.FREEZE.read_bytes())["protocol"]:
        raise ValueError("sequential policy changed")
    return digest(
        [
            parent,
            native.protocol(),
            Path(__file__).read_text(),
            (HERE / "confirm.cpp").read_text(),
            PARAMS,
            list(schedule()),
        ]
    )


def build(directory):
    if sys.platform not in ("darwin", "linux"):
        raise ValueError("requires a C++17 compiler on Linux or macOS")
    directory.mkdir(exist_ok=True, parents=True)
    tmp = Path(tempfile.mkdtemp(dir=directory)).resolve()
    dest = tmp / "episode.so"
    compiler = "clang++" if sys.platform == "darwin" else "c++"
    shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    env = dict(os.environ)
    env.setdefault("CLANG_MODULE_CACHE_PATH", str(tmp / "module-cache"))
    subprocess.run(
        [compiler, *native.FLAGS, shared, str(HERE / "confirm.cpp"), "-o", str(dest)],
        env=env,
        check=True,
    )
    lib = native.setup(dest)
    p = c.c_void_p
    lib.trial.argtypes = [p, p, p, c.c_int, p, p]
    lib.trial.restype = c.c_int
    return lib, subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]


def compute(lib, rec):
    n = len(rec.frames) - 48
    if not 1 <= n <= 10000:
        raise ValueError("unsupported exposure count")
    scene = rec.frames[48:]
    if any(
        f.issue
        or f.phase != "track"
        or f.t_ns != f.seq * rec.settings.dt_ns
        or f.seq != i
        or f.hist is None
        or f.distance_mm is None
        for i, f in enumerate(scene, 48)
    ):
        raise ValueError("expected consecutive, intact simulated measurements")
    hist = np.ascontiguousarray([f.hist for f in scene], dtype=np.int32)
    mm = np.ascontiguousarray([f.distance_mm for f in scene], dtype=np.int32)
    if hist.shape != (n, 16, 48) or mm.shape != (n, 16):
        raise ValueError("wrong measurement dimensions")
    kernel = native.Kernel(lib, rec, "consensus")
    config = np.asarray(PARAMS, np.float64)
    output = np.empty((n, 10), np.float64)
    try:
        rc = lib.trial(
            kernel.state,
            hist.ctypes.data,
            mm.ctypes.data,
            n,
            config.ctypes.data,
            output.ctypes.data,
        )
    finally:
        kernel.close()
    if rc != n or not np.isfinite(output).all():
        raise ValueError("unsupported sample. Retain the episode and investigate in Python.")
    return output


def crosscheck(lib, compiler):
    """Keep the reference subset fixed, including all strengths and empty takes."""
    tag = fingerprint()
    selected = {
        (r["room"], r["case"]): r
        for r in unpack(BASE / "predictive.jsonl.gz")
        if r["room"] in CROSS
    }
    report = []
    for i in CROSS:
        for k in predictive.CASES:
            row = selected[i, k]
            rec, truth = endurance.sequence(i, k)
            if row["inputs"] != content_id(rec):
                raise ValueError("different reference inputs")
            output = compute(lib, rec)
            differences = np.zeros(5)
            states = hits = 0
            for r, a, b, y in zip(
                output, row["data"]["consensus"], row["data"]["predictive"], truth[48:], strict=True
            ):
                for j, ref in enumerate([a, b]):
                    states += int(native.STATES[int(r[j])] != ref[0])
                    if r[j] == 1 and ref[0] == "tracking":
                        differences[0] = max(differences[0], math.dist(r[2:4], ref[2:4]))
                        differences[1] = max(differences[1], abs(r[4] - ref[4]))
                        if y.present:
                            hits += int(
                                (math.dist(r[2:4], (y.x, y.z)) <= 0.15)
                                != (math.dist(ref[2:4], (y.x, y.z)) <= 0.15)
                            )
                differences[2] = max(differences[2], abs(b[8] - r[5]))
                if r[7] >= 0 and b[7] is not None:
                    differences[3] = max(differences[3], abs(b[7] - r[6]))
                    differences[4] = max(
                        differences[4], math.dist(rec.geometry.grid()[int(r[7])], b[5:7])
                    )
                elif (r[7] >= 0) != (b[7] is not None):
                    raise ValueError("probe availability mismatch")
            report.append(
                dict(
                    block=i,
                    case=k,
                    reference=content_id(rec),
                    slots=len(output),
                    states=states,
                    hit_changes=hits,
                    maxima=differences.tolist(),
                )
            )
            print(i, k, "state changes", states, "hit changes", hits, flush=True)
    return dict(
        protocol=tag,
        compiler=compiler,
        selection=list(CROSS),
        scope="native implementation check on prior simulated blocks",
        maximum_fields=[
            "position_m",
            "radius_m",
            "accumulated",
            "probe_support",
            "probe_position_m",
        ],
        rows=report,
    )


def verify_cross(receipt):
    rows = receipt["rows"]
    if (
        receipt["protocol"] != fingerprint()
        or [(r["block"], r["case"]) for r in rows]
        != [(i, k) for i in CROSS for k in predictive.CASES]
        or any(
            r["states"]
            or r["hit_changes"]
            or max(r["maxima"]) > 1e-4
            or r["slots"] != (242 if r["case"] == "stop" else 1546)
            for r in rows
        )
    ):
        raise ValueError("equivalence not established for the frozen implementation")


def episode(lib, i, k, tag, compiler):
    rec, truth = endurance.sequence(i, k)
    out = compute(lib, rec)
    # Store a lossless state trace with a separate compressed list of emitted locations.
    runlengths = [
        [int(key[0]), int(key[1]), len(list(group))]
        for key, group in groupby(out[:, :2], lambda pair: tuple(pair))
    ]
    emissions = [[j, *map(float, r[2:5])] for j, r in enumerate(out) if r[0] == 1]
    hold = truth[94]
    target = [hold.x, hold.z] if hold.present else None
    if any((t.present, t.x, t.z) != (hold.present, hold.x, hold.z) for t in truth[94:]):
        raise ValueError("the hold was not stationary")
    return dict(
        protocol=tag,
        compiler=compiler,
        block=i,
        case=k,
        inputs=benchmark_hash(rec),
        profile=rec.profile,
        reference=benchmark_hash(rec.prefix(48)),
        references=[24, 24],
        hz=25,
        spans=runlengths,
        emissions=emissions,
        # A witness for each ordinary emission, including every withheld one.
        evidence=[[float(r[5]), int(r[7])] for r in out if r[0] == 1],
        target=target,
        entry=[[y.x, y.z] for y in truth[60:94]] if target else [],
        max_accumulated=float(out[:, 5].max()),
    )


def check_program(row):
    if row["case"] == "empty":
        if row["target"] is not None or row["entry"]:
            raise ValueError("a programmed empty take cannot contain a target label")
        return
    if row["case"] not in ("hold-65", "hold-100"):
        raise ValueError("unexpected strength")
    # The registered path generator draws this session offset first, before noise.
    offset = np.random.default_rng(44000 + row["block"]).uniform(-0.035, 0.035)
    expected = np.stack([_path(t, "carry", offset)[0] for t in range(12, 47)])
    seen = np.asarray([*row["entry"], row["target"]], float)
    if seen.shape != expected.shape or not np.allclose(seen, expected, rtol=0, atol=1e-12):
        raise ValueError("label differs from the programmed entry or stop")


def decode(row):
    check_program(row)
    spans = row["spans"]
    if not spans or any(
        a not in range(4)
        or b not in range(4)
        or (b == 1 and a != 1)
        or type(n) is not int
        or n <= 0
        for a, b, n in spans
    ):
        raise ValueError("unexpected decision trace")
    states = np.repeat(np.asarray(spans)[:, :2], np.asarray(spans)[:, 2], axis=0)
    if len(states) != 1546 or np.flatnonzero(states[:, 0] == 1).tolist() != [
        r[0] for r in row["emissions"]
    ]:
        raise ValueError("missing slot or coordinate")
    is_empty = row["case"] == "empty"
    if (row["target"] is None) != is_empty or len(row["entry"]) != (0 if is_empty else 34):
        raise ValueError("wrong reference")
    yes = np.zeros(1546, dtype=bool)
    if not is_empty:
        yes[12:] = True
    hit = np.zeros(1546, dtype=bool)
    maximum = row["max_accumulated"]
    if not 0 <= maximum <= rule.BOUNDARY + rule.HEADROOM:
        raise ValueError("invalid maximum confirmation evidence")
    if np.any(states[:, 1] == 1) and maximum < rule.BOUNDARY:
        raise ValueError("strict emission below the evidence boundary")
    # Only the wall distance changes across rooms. All takes use this fixed grid.
    grid = Geometry().grid()
    for (t, x, z, r), (score, probe) in zip(row["emissions"], row["evidence"], strict=True):
        if (
            type(probe) is not int
            or not -1 <= probe < len(grid)
            or not 0 <= score <= maximum
            or (probe == -1 and score != 0)
        ):
            raise ValueError("invalid confirmation evidence")
        eligible = (
            score >= rule.BOUNDARY
            and probe >= 0
            and math.hypot(grid[probe, 0] - x, grid[probe, 1] - z) <= rule.MAX_JUMP_M
        )
        if eligible != (states[t, 1] == 1):
            raise ValueError("strict decision differs from its score or prior location")
        if not all(math.isfinite(v) for v in (x, z, r)) or r <= 0:
            raise ValueError("invalid emission")
        if yes[t]:
            target = row["target"] if t >= 46 else row["entry"][t - 12]
            hit[t] = math.hypot(x - target[0], z - target[1]) <= 0.15
    return states == 1, yes, hit


def one_side(events, n, alpha):
    """Invert the Bernoulli Chernoff lower tail, allowing unequal risks.

    For independent indicators with mean risk p, Jensen's inequality bounds
    the mgf of the sum by the Binomial(n,p) mgf. The bound is monotone in
    the observed count. With zero failures it reduces to 1-alpha**(1/n).
    """
    if not (0 <= events <= n and n > 0 and 0 < alpha < 1):
        raise ValueError("check event counts and alpha")
    if events == n:
        return 1.0
    if events == 0:
        return -math.expm1(math.log(alpha) / n)
    q = events / n
    lo, hi = q, 1.0
    for _ in range(52):
        p = (lo + hi) / 2
        if p == 1.0:
            break
        kl = q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))
        if n * kl < -math.log(alpha):
            lo = p
        else:
            hi = p
    return hi


def summarize(rows, receipt):
    verify_cross(receipt)
    tag = fingerprint()
    if [(r["block"], r["case"]) for r in rows] != list(schedule()) or len(
        {r["inputs"] for r in rows}
    ) != len(rows):
        raise ValueError("incomplete, reordered or duplicated study")
    results = {}
    for j, method in enumerate(METHODS):
        empty, takes = {}, {}
        for r in rows:
            i, k = r["block"], r["case"]
            if (
                r["protocol"] != tag
                or r["compiler"] != receipt["compiler"]
                or r["hz"] != 25
                or r["references"] != [24, 24]
            ):
                raise ValueError("configuration changed")
            state, _, ok = decode(r)
            emit = state[:, j]
            good = emit & ok
            if k == "empty":
                empty[i] = (int(emit.sum()), r["reference"])
            else:
                if empty[i][1] != r["reference"]:
                    raise ValueError("unmatched calibration")
                takes[i, k] = dict(
                    case=k,
                    hits=int(good.sum()),
                    retained=int(good[46:].sum()),
                    early=int(emit[:12].sum()),
                    unbroken=bool(good[46:].all()),
                    longest_loss=max(
                        (len(list(g)) for v, g in groupby(good[46:]) if not v), default=0
                    ),
                )
        events = [sum(n > 0 for i, (n, _) in empty.items() if i % 4 == phase) for phase in range(4)]
        upper = one_side(sum(events), len(empty), 0.05)
        strata = {}
        for k in ("hold-65", "hold-100"):
            part = {i: v for (i, case), v in takes.items() if case == k}
            if set(part) != set(range(301, 331)):
                raise ValueError("incomplete paired holds")
            strata[k] = dict(
                episodes=len(part),
                positive=1534 * len(part),
                stationary=1500 * len(part),
                retained=sum(v["retained"] for v in part.values()),
                hits=sum(v["hits"] for v in part.values()),
                before_entry_false=sum(v["early"] for v in part.values()),
                unbroken=sum(v["unbroken"] for v in part.values()),
                median_longest_loss_s=float(
                    np.median([v["longest_loss"] * 0.04 for v in part.values()])
                ),
                jointly_successful=sum(
                    v["retained"] >= 1350 and not empty[i][0] for i, v in part.items()
                ),
            )
        results[method] = dict(
            empty_takes=len(empty),
            empty_takes_with_emission=sum(events),
            empty_slots=len(empty) * 1546,
            empty_false=sum(v[0] for v in empty.values()),
            affected_by_phase=events,
            upper_95=upper,
            positive_by_level=strata,
        )
    return dict(
        protocol=tag,
        scope="fixed native readouts in long count simulations only",
        methods=results,
        state_order=native.STATES,
        reference_seconds=len(rows) * 48 / 25,
        empty_reference_frames=len(rows) * 24,
    )


def run(stage, directory, output):
    tag = fingerprint()
    output.mkdir(exist_ok=True, parents=True)
    if stage == "check":
        lib, compiler = build(directory)
        receipt = crosscheck(lib, compiler)
        verify_cross(receipt)
        save_report(output / RECEIPT.name, receipt)
        return
    receipt = json.loads(RECEIPT.read_bytes())
    verify_cross(receipt)
    if stage == "test":
        lib, compiler = build(directory)
        if receipt["compiler"] != compiler:
            raise ValueError("recheck the implementation on the same compiler before combining")
        for i, k in schedule():
            path = directory / f"{i}-{k}.gz"
            if not path.exists():
                write_result(path, episode(lib, i, k, tag, compiler))
            r = read_result(path)
            if (r["block"], r["case"], r["protocol"], r["compiler"]) != (i, k, tag, compiler):
                raise ValueError("interrupted or stale episode")
            decode(r)
            print(i, k, flush=True)
        return
    if stage == "report":
        rows = [read_result(directory / f"{i}-{k}.gz") for i, k in schedule()]
    else:
        rows = unpack(BASE / "episodes.jsonl.gz")
    report = summarize(rows, receipt)
    if stage == "report":
        path = output / "episodes.jsonl.gz"
        if path.exists():
            if unpack(path) != rows:
                raise ValueError("use another output directory")
        else:
            with path.open("xb") as dest:
                dest.write(pack(rows))
    save_report(output / "episodes.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("check", "test", "report", "audit"))
    p.add_argument("--trials", type=Path, default=Path("work/episodes"))
    p.add_argument("--out", type=Path, default=BASE)
    args = p.parse_args()
    run(args.stage, args.trials, args.out)
