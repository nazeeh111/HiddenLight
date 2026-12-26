"""Predefined scattering-family by background comparison on the optical stress study.

Repeat the original 24 pilot takes and test on exactly the same 144 exposures
as transport_study. The additional pilots are not independent subjects.
One fitted subspace and one decision rule are fixed before testing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from hiddenlight import calibrate
from hiddenlight.recording import canonical, digest

from . import families as f
from . import transport as sim
from . import transport_study as parent
from .bench import FIELDS, read_result, write_result
from .report import BASE, benchmark_hash, pack, save_report, unpack
from .transport_report import metrics, validate

METHODS = ("common-average", "common-split", "trained-average", "trained-split")
FREEZE = BASE / "families-pilot.json"
CANDIDATES = "q score x z radius diffuse_mass offset".split()


def protocol():
    return digest([parent.fingerprint(), Path(f.__file__).read_text(), Path(__file__).read_text()])


def learn(records):
    """Only designated pilot empty control records may enter the SVD."""
    expected = [(i, c) for i in parent.PILOT for c in sim.CHANNELS]
    if [(i, c) for i, c, _ in records] != expected:
        raise ValueError("expected eight ordered pilot controls")
    start = time.perf_counter()
    controls = []
    for _, _, rec in records:
        refs = rec.frames[:48]
        cal = calibrate(refs[:24], refs[24:], rec.settings, rec.geometry)
        controls.append((rec.frames[48:], cal))
    basis = f.background(controls)
    return dict(
        controls=[benchmark_hash(rec) for _, _, rec in records],
        basis=basis.tolist(),
        fitting_s=time.perf_counter() - start,
        training_scene_slots=8 * sim.END,
        training_ref_slots=8 * 48,
    )


def basis_from(pilot):
    basis = np.asarray(pilot["model"]["basis"], float)
    if (
        pilot["protocol"] != protocol()
        or pilot["parent"] != parent.fingerprint()
        or list(parent.TEST) != pilot["test"]
        or list(parent.PILOT) != pilot["pilot"]
        or basis.shape != (5, 416)
        or not np.allclose(basis @ basis.T, np.eye(f.RANK), atol=1e-8)
        or pilot["basis_sha256"] != digest(basis.tolist())
    ):
        raise ValueError("unexpected frozen background or procedure")
    return basis


def measure(rec, method, basis):
    start = time.perf_counter()
    reader = f.Readout(
        rec.settings,
        rec.geometry,
        rec.frames[:48],
        basis if method.startswith("trained") else None,
        method.endswith("split"),
    )
    setup = time.perf_counter() - start
    frames, proposals = [], []
    for frame in rec.frames[48:]:
        start, cpu = time.perf_counter_ns(), time.process_time_ns()
        decision, proposal = reader.update(frame)
        wall, cost = (time.perf_counter_ns() - start) / 1e6, (time.process_time_ns() - cpu) / 1e6
        frames.append([frame.seq, *decision, *proposal[:2], wall, cost])
        proposals.append(proposal)
    return dict(
        calibration=reader.cal.id, setup_s=setup, issue=None, frames=frames, proposals=proposals
    )


def checked(row, tag, basis_hash):
    if (
        row["protocol"] != tag
        or row["basis_sha256"] != basis_hash
        or row["candidates"] != CANDIDATES
        or row["fields"] != FIELDS
        or set(row["data"]) != set(METHODS)
    ):
        raise ValueError("unexpected family experiment")
    i, c, k = row["block"], row["channel"], row["case"]
    expected = [METHODS[parent.METHODS.index(key)] for key in parent.ordered(i, c, k)]
    if row["order"] != expected:
        raise ValueError("unexpected method order")
    for actual, expected_label in zip(row["truth"], sim.program(sim.room(i), k), strict=True):
        if (
            actual[:2] != expected_label[:2]
            or actual[-1] != expected_label[-1]
            or (actual[1] and math.dist(actual[2:4], expected_label[2:4]) > 1e-9)
            or (not actual[1] and actual[2:4] != [None, None])
        ):
            raise ValueError("unexpected scene program")
    if (row["wall"], row["empty"], row["hz"], row["source"]) != (24, 24, 25, "simulation"):
        raise ValueError("reference accounting differs")
    for method, item in row["data"].items():
        guard = f.Coherence()
        if item["issue"] is not None or len(item["frames"]) != sim.END or not item["calibration"]:
            raise ValueError("an input has missing data or a failed fit")
        for j, (out, cand) in enumerate(
            zip(item["frames"], item["proposals"], strict=True), start=48
        ):
            if not all(math.isfinite(v) for v in (*cand, *out[-2:]) if v is not None):
                raise ValueError("nonfinite row")
            if (
                out[:8] != [j, *guard.decide(cand), *cand[:2]]
                or min(out[-2:]) < 0
                or method.endswith("split") != (cand[5] is not None)
            ):
                raise ValueError("causal decision or time check failed")
    return row


def acquire(folder, stage):
    if json.loads(parent.FREEZE.read_bytes())["protocol"] != parent.fingerprint():
        raise ValueError("missing optical pilot")
    tag = protocol()
    directory = folder / stage
    directory.mkdir(parents=True, exist_ok=True)
    development = stage == "pilot"
    cache = {}
    if development:
        for i in parent.PILOT:
            cache[i] = list(sim.synthesize(i))
        model = learn(
            [(i, c, rec) for i in parent.PILOT for c, k, rec, _ in cache[i] if k == "empty"]
        )
        basis = np.array(model["basis"])
    else:
        pilot = json.loads(FREEZE.read_bytes())
        basis = basis_from(pilot)
    stamp = digest(basis.tolist())
    rows = []
    for i in parent.PILOT if development else parent.TEST:
        for channel, case, rec, truth in cache[i] if development else sim.synthesize(i):
            key = parent.key(i, channel, case)
            path = directory / (key + ".gz")
            if not path.exists():
                order = [METHODS[parent.METHODS.index(k)] for k in parent.ordered(i, channel, case)]
                data = {m: measure(rec, m, basis) for m in order}
                ref = hashlib.sha256()
                for r in rec.frames[:48]:
                    ref.update(canonical(r.payload()))
                write_result(
                    path,
                    dict(
                        block=i,
                        channel=channel,
                        case=case,
                        protocol=tag,
                        basis_sha256=stamp,
                        order=order,
                        fields=FIELDS,
                        candidates=CANDIDATES,
                        source=rec.source,
                        hz=rec.settings.hz,
                        wall=24,
                        empty=24,
                        profile=rec.profile,
                        references=ref.hexdigest(),
                        inputs=benchmark_hash(rec),
                        data=data,
                        truth=truth,
                    ),
                )
            row = checked(read_result(path), tag, stamp)
            if row["inputs"] != benchmark_hash(rec) or (i, channel, case) != (
                row["block"],
                row["channel"],
                row["case"],
            ):
                raise ValueError("different recording")
            rows.append(row)
            print(key, "checked", flush=True)
    if development:
        result = dict(
            protocol=tag,
            parent=parent.fingerprint(),
            pilot=list(parent.PILOT),
            test=list(parent.TEST),
            model=model,
            basis_sha256=stamp,
            rule="One common pilot setting, score >= 2, q >= 0.5, 3 matches in preceding 4.",
            metrics={m: metrics(rows, m) for m in METHODS},
        )
        save_report(folder / "families-pilot.json", result)
        save_trace(folder / "families-pilot.jsonl.gz", rows)


def check_pilot(rows):
    pilot = json.loads(FREEZE.read_bytes())
    basis_from(pilot)
    if [(r["block"], r["channel"], r["case"]) for r in rows] != [
        (i, c, k) for i in parent.PILOT for c in sim.CHANNELS for k in sim.PANELS
    ]:
        raise ValueError("missing pilot rows")
    for row in rows:
        checked(row, pilot["protocol"], pilot["basis_sha256"])
    inputs = [r["inputs"] for r in rows if r["case"] == "empty"]
    if pilot["model"]["controls"] != inputs:
        raise ValueError("training control mismatch")
    return {m: metrics(rows, m) for m in METHODS}


def check_model():
    """Reconstruct the pilot-only subspace and compare projections, independent of signs."""
    pilot = json.loads(FREEZE.read_bytes())
    basis = basis_from(pilot)
    raw = [(i, c, rec) for i in parent.PILOT for c, k, rec, _ in sim.synthesize(i) if k == "empty"]
    fresh = learn(raw)
    rebuilt = np.array(fresh["basis"])
    if fresh["controls"] != pilot["model"]["controls"] or not np.allclose(
        rebuilt.T @ rebuilt, basis.T @ basis, atol=1e-8, rtol=1e-7
    ):
        raise ValueError("could not reproduce the pilot subspace")


def effects(rows):
    pairs = {}
    for i in parent.TEST:
        g = [r for r in rows if r["block"] == i]
        pairs[i] = {m: metrics(g, m) for m in METHODS}
    rng = np.random.default_rng(89320)
    draws = rng.integers(0, len(parent.TEST), size=(10000, len(parent.TEST)))
    result = {}
    for suffix, terms in [
        ("optical_given_common", [-1, 1, 0, 0]),
        ("optical_given_trained", [0, 0, -1, 1]),
        ("background_given_average", [-1, 0, 1, 0]),
        ("background_given_split", [0, -1, 0, 1]),
        ("interaction", [1, -1, -1, 1]),
    ]:
        result[suffix] = {}
        for metric in ("coverage", "false_fraction", "retention"):
            array = np.asarray([[v[m][metric] for m in METHODS] for v in pairs.values()])
            delta = array @ np.array(terms)
            result[suffix][metric] = dict(
                difference=float(delta.mean()),
                paired_95=np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            )
    return result


def summarize(rows, original):
    validate(original)
    pilot = json.loads(FREEZE.read_bytes())
    basis_from(pilot)
    neutral = set(pilot["model"]["controls"])
    for x, y in zip(rows, original, strict=True):
        checked(x, pilot["protocol"], pilot["basis_sha256"])
        if any(
            x[name] != y[name]
            for name in (
                "inputs",
                "references",
                "profile",
                "truth",
                "hz",
                "block",
                "channel",
                "case",
            )
        ):
            raise ValueError("unmatched optical trial")
        if x["inputs"] in neutral:
            raise ValueError("pilot recording in test")
        if any(
            q["calibration"] != y["data"]["consensus"]["calibration"] for q in x["data"].values()
        ):
            raise ValueError("calibration mismatch")
    groups = {"all": rows}
    for channel in sim.CHANNELS:
        subset = [r for r in rows if r["channel"] == channel]
        groups[channel] = subset
        for panel in sim.PANELS:
            groups[channel + "/" + panel] = [r for r in subset if r["case"] == panel]
    for level in (600, 1200):
        groups[str(level)] = [r for r in rows if sim.room(r["block"]).total == level]
    for challenge in ("broad", "local"):
        groups[challenge] = [r for r in rows if sim.room(r["block"]).challenge == challenge]
    return dict(
        scope="paired synthetic optical test only, same takes as transport",
        protocol=pilot["protocol"],
        basis_sha256=pilot["basis_sha256"],
        takes=len(rows),
        blocks=len(parent.TEST),
        profiles={group: {m: metrics(sub, m) for m in METHODS} for group, sub in groups.items()},
        paired_effects=effects(rows),
        empty_reference_frames=len(rows) * 24,
        reference_s=len(rows) * 48 / 25,
        learned_from_empty_pilot_slots=pilot["model"]["training_scene_slots"],
    )


def save_trace(path, rows):
    if path.exists():
        if unpack(path) != rows:
            raise ValueError("choose a new output path")
    else:
        with path.open("xb") as stream:
            stream.write(pack(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "test", "report", "check"))
    p.add_argument("--trials", type=Path, default=Path("work/families"))
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--reference", type=Path, default=BASE / "transport.jsonl.gz")
    args = p.parse_args()
    if args.stage in {"pilot", "test"}:
        acquire(args.trials, args.stage)
    else:
        if args.stage == "report":
            rows = [
                read_result(args.trials / "test" / (parent.key(i, c, k) + ".gz"))
                for i in parent.TEST
                for c in sim.CHANNELS
                for k in sim.PANELS
            ]
        else:
            rows = unpack(BASE / "families.jsonl.gz")
            check_model()
        report = summarize(rows, unpack(args.reference))
        args.out.mkdir(exist_ok=True, parents=True)
        if args.stage == "report":
            save_trace(args.out / "families.jsonl.gz", rows)
        save_report(args.out / "families.json", report)
        for name, m in report["profiles"]["all"].items():
            print(name, m["retained"], m["false"], m["p90_error_m"])
