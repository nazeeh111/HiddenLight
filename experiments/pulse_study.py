"""Unannounced source timing. Matched native inference and Python replay.

See docs/pulses.md for development choices, endpoints and timing.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from hiddenlight.recording import canonical, digest

from . import family_study, generalization, pulse, pulse_pilot, pulse_scene
from . import transport as sim
from .bench import FIELDS, read_result, write_result
from .fast import pulse as kernel
from .fast import report as timing
from .fast import run as native
from .report import BASE, benchmark_hash, pack, save_report, unpack
from .transport_report import localized, metrics

PILOT = pulse_pilot.BLOCKS
TEST = tuple(range(3216, 3256))
ARMS = pulse.OPTIONS
TEST_WINDOW = ("unlit", "both")
DIAGNOSTICS = ["basis_index", "first_applied_seq", "peak"]
ROOT = Path(__file__).resolve().parent


def protocol():
    files = [Path(m.__file__) for m in (pulse, pulse_scene, pulse_pilot, kernel, native, timing)]
    files += [Path(__file__), kernel.SOURCE, ROOT / "report.py", ROOT / "bench.py"]
    return digest([generalization.tag(), *[f.read_text() for f in files]])


def order(i, c, k):
    # Every method appears once at every rank per test stratum, detector and case.
    start = (i // 8 + i % 8 + sim.CHANNELS.index(c) + sim.PANELS.index(k)) % len(ARMS)
    return list(ARMS[start:] + ARMS[:start])


def acquire(lib, compiler, rec, truth, block, channel, case, bases, tag, pilot):
    sequence = order(block, channel, case)
    original = benchmark_hash(rec)
    data = {}
    for method in sequence:
        data[method] = kernel.measure(
            lib, rec.settings, rec.geometry, rec.frames[:48], rec.frames[48:], bases[method], method
        )
        if benchmark_hash(rec) != original:
            raise ValueError("a method modified a shared observation")
    # Only the scorer gets the schedule and labels.
    row = dict(
        source="simulation",
        protocol=tag,
        compiler=compiler,
        inputs=original,
        block=block,
        channel=channel,
        case=case,
        profile=rec.profile,
        order=sequence,
        time_hz=25,
        reference_slots=[24, 24],
        fields=FIELDS,
        selection_fields=DIAGNOSTICS,
        event=pulse_scene.event(block),
        truth=truth,
        data=data,
    )
    if pilot:
        row["pilot"] = pulse_pilot.traces(rec, bases["fixed"])
    return row


def check_readout(d, truth, method):
    if d["setup_s"] < 0 or d["issue"] is not None or len(d["frames"]) != sim.END:
        raise ValueError("incomplete take")
    previous = [-1, -1, 0.0]
    for out, s, t in zip(d["frames"], d["selections"], truth, strict=True):
        if len(out) != len(FIELDS) or out[0] != t[0] or min(out[8:]) < 0 or not 0 <= out[6] <= 1:
            raise ValueError("unexpected decision")
        if out[1:3] not in [
            ["tracking", "supported"],
            ["insufficient", "weak"],
            ["insufficient", "confirmation"],
        ] or any((v is not None) != (out[1] == "tracking") for v in out[3:6]):
            raise ValueError("invalid output state")
        index, first, score = s
        if index == -1:
            if s != [-1, -1, 0.0] or previous[0] != -1:
                raise ValueError("unexpected detector reset")
        elif (
            method in ARMS[:2]
            or not 0 <= index < 51
            or score < pulse.THRESHOLD
            or first != (out[0] if previous[1] == -1 else previous[1])
            or score < previous[2]
            or (s != previous and (out[0] - first >= 4 or score <= previous[2]))
        ):
            raise ValueError("invalid choice or revision")
        previous = s
    p = d["agreement"]
    if (
        p["decisions"] != sim.END
        or len(p["max_abs"]) != 6
        or min(p["max_abs"]) < 0
        or p["shared"] > sum(f[1] == "tracking" for f in d["frames"])
    ):
        raise ValueError("incomplete implementation check")


def validate(rows, blocks):
    tag = protocol()
    expected = [(i, c, k) for i in blocks for c in sim.CHANNELS for k in sim.PANELS]
    if set(PILOT) & set(TEST) or [(r["block"], r["channel"], r["case"]) for r in rows] != expected:
        raise ValueError("unexpected block schedule")
    if len({r["inputs"] for r in rows}) != len(rows) or len({r["compiler"] for r in rows}) != 1:
        raise ValueError("repeated acquisition or mixed builds")
    calibrations = {}
    for r in rows:
        i, c, k = r["block"], r["channel"], r["case"]
        if (
            r["source"] != "simulation"
            or r["protocol"] != tag
            or r["order"] != order(i, c, k)
            or set(r["data"]) != set(ARMS)
            or r["fields"] != FIELDS
            or r["selection_fields"] != DIAGNOSTICS
            or r["time_hz"] != 25
            or r["reference_slots"] != [24, 24]
            or r["event"] != pulse_scene.event(i)
            or ("pilot" in r) != (i in PILOT)
        ):
            raise ValueError("inconsistent comparison")
        for a, b in zip(r["truth"], sim.program(sim.room(i), k), strict=True):
            if (
                a[:2] != b[:2]
                or a[4] != b[4]
                or (a[1] and math.dist(a[2:4], b[2:4]) > 1e-10)
                or (not a[1] and a[2:4] != [None, None])
            ):
                raise ValueError("unexpected truth")
        for method, d in r["data"].items():
            if calibrations.setdefault((i, c), d["calibration"]) != d["calibration"]:
                raise ValueError("different reference fits within a detector")
            check_readout(d, r["truth"], method)
    if len(set(calibrations.values())) != len(blocks) * 2:
        raise ValueError("unintended calibration reuse")


def endpoints(rows, method):
    """First 36 samples affected by a pulse during a hold, including detection lag."""
    hits = emitted = total = timely = 0
    delays = []
    premature = missed = wrong = lamp = 0
    for r in rows:
        e = r["event"]
        onset = e["onset"]
        d = r["data"][method]
        if e["condition"] in TEST_WINDOW and r["case"] != "empty":
            for j in range(onset, onset + 36):
                y, o = r["truth"][j], d["frames"][j]
                if y[4] != "stationary":
                    raise ValueError("hold does not span the evaluation window")
                total += 1
                hits += int(localized(o, y))
                timely += int(localized(o, y) and o[8] <= 40)
                emitted += int(o[1] == "tracking")
        if method not in ARMS[:2]:
            index, first, _ = d["selections"][-1]
            if not e["pulse"]:
                lamp += int(first >= 0)
            elif first < 0:
                missed += 1
            elif first - 48 <= onset:
                premature += 1
            elif index // 17 != e["column"] or abs(39 + index % 17 - e["centre"]) > 1.5:
                wrong += 1
            else:
                delays.append(first - 48 - onset)
    result = dict(hits=hits, timely=timely, reported=emitted, slots=total)
    if method not in ARMS[:2]:
        result["detector"] = dict(
            correct=len(delays),
            missed=missed,
            early=premature,
            wrong=wrong,
            lamp_activations=lamp,
            median_delay_frames=float(np.median(delays)) if delays else None,
        )
    return result


def profile(rows, method):
    arms = [r["data"][method] for r in rows]
    cases = [dict(frames=a["frames"], truth=r["truth"]) for r, a in zip(rows, arms, strict=True)]
    parity = [a["agreement"] for a in arms]
    return dict(
        **metrics(rows, method),
        change=endpoints(rows, method),
        queue=timing.queue_sensitivity(cases),
        comparison=dict(
            decisions=sum(p["decisions"] for p in parity),
            common_tracks=sum(p["shared"] for p in parity),
            mismatches=sum(len(p["discrepancies"]) for p in parity),
            max_abs=np.max([p["max_abs"] for p in parity], axis=0).tolist(),
        ),
    )


def differences(rows, blocks):
    """Resample room blocks within source schedule and brightness, sharing indices."""
    samples = []
    for i in blocks:
        group = [r for r in rows if r["block"] == i]
        scores = []
        for method in ARMS:
            m = metrics(group, method)
            c = endpoints(group, method)
            scores.append(
                [
                    m["coverage"],
                    m["retention"],
                    m["false_fraction"],
                    m["timely_coverage"],
                    c["hits"] / 144,
                    c["timely"] / 144,
                ]
            )
        samples.append(scores)
    values = np.array(samples)
    mask = np.array([pulse_scene.event(i)["condition"] in TEST_WINDOW for i in blocks])
    if not np.isclose(mask.mean(), 0.5):
        raise ValueError("unbalanced source design")
    values[:, :, 4:] *= 2  # fixed half of the block strata contribute change windows
    groups = np.array([np.flatnonzero(np.asarray(blocks) % 8 == i) for i in range(8)])
    rng = np.random.default_rng(17931)
    indices = groups[
        np.arange(8)[None, :, None], rng.integers(groups.shape[1], size=(10000, *groups.shape))
    ].reshape(10000, -1)
    result = {}
    for j, arm in enumerate(ARMS[:-1]):
        delta = values[:, -1] - values[:, j]
        boot = delta[indices].mean(axis=1)
        result[arm] = dict(
            point=delta.mean(axis=0).tolist(),
            paired_95=np.quantile(boot, [0.025, 0.975], axis=0).tolist(),
        )
    return result


def summarize(rows, pilot=False):
    blocks = PILOT if pilot else TEST
    validate(rows, blocks)
    out = dict(
        protocol=protocol(),
        source="simulation",
        stage="pilot" if pilot else "test",
        fields=FIELDS,
        arms=list(ARMS),
        compiler=rows[0]["compiler"],
        pilot=list(PILOT),
        test=list(TEST),
        threshold=pulse.THRESHOLD,
        takes_per_arm=len(rows),
        calibration_s_per_arm=len(rows) * 48 / 25,
        empty_reference_frames_per_arm=len(rows) * 24,
        comparison_error_fields=["x", "z", "radius", "weight", "score", "pulse_peak"],
        profiles={m: profile(rows, m) for m in ARMS},
    )
    if pilot:
        out["detector"] = pulse_pilot.verify(rows)
        for p in out["profiles"].values():
            check = p["comparison"]
            if check["mismatches"] or max(check["max_abs"]) >= 1e-4:
                raise ValueError("native and reference pilots disagree")
    else:
        subgroups = {
            k: [r for r in rows if r["event"]["condition"] == k] for k in pulse_scene.CONDITIONS
        }
        subgroups.update({k: [r for r in rows if r["channel"] == k] for k in sim.CHANNELS})
        out["groups"] = {k: {m: metrics(g, m) for m in ARMS} for k, g in subgroups.items()}
        out["contrast_check_minus"] = differences(rows, blocks)
        out["difference_fields"] = [
            "coverage",
            "retention",
            "false_fraction",
            "timely_coverage",
            "change_coverage",
            "timely_change_coverage",
        ]
    return out


def audit(path, pilot):
    stem = "pulse-pilot" if pilot else "pulse"
    rows = unpack(path / (stem + ".jsonl.gz"))
    expected = json.loads((path / (stem + ".json")).read_bytes())
    regenerated = summarize(rows, pilot)
    if canonical(regenerated) != canonical(expected):
        raise ValueError("pulse summary disagrees with traces or code")
    return rows


def run(stage, directory, dest):
    if stage == "audit":
        pilot_rows = audit(BASE, True)
        test_rows = audit(BASE, False)
        if {r["inputs"] for r in pilot_rows} & {r["inputs"] for r in test_rows}:
            raise ValueError("reused pilot acquisition")
        print("verified pilot, test, parity, diagnostics, resampling and queue")
        return
    pilot = stage == "pilot"
    if not pilot:
        audit(BASE, True)
    stem = "pulse-pilot" if pilot else "pulse"
    tag = protocol()
    model = json.loads(family_study.FREEZE.read_bytes())
    fixed = family_study.basis_from(model)
    bases = {m: generalization.expand(fixed) if m == "expanded" else fixed for m in ARMS}
    folder = directory / stage
    lib, compiler = kernel.build(folder)
    rows = []
    for i in PILOT if pilot else TEST:
        for c, k, rec, y in pulse_scene.draws(i):
            file = folder / f"{i}-{c}-{k}.gz"
            if not file.exists():
                print(i, c, k, flush=True)
                row = acquire(lib, compiler, rec, y, i, c, k, bases, tag, pilot)
                write_result(file, row)
            row = read_result(file)
            if (
                row["protocol"] != tag
                or row["compiler"] != compiler
                or row["inputs"] != benchmark_hash(rec)
                or row["truth"] != y
            ):
                raise ValueError("a prior trial differs. Use a new directory")
            rows.append(row)
    summary = summarize(rows, pilot)
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / (stem + ".jsonl.gz")
    if not archive.exists():
        with archive.open("xb") as out:
            out.write(pack(rows))
    if unpack(archive) != rows:
        raise ValueError("existing trial archive differs")
    save_report(dest / (stem + ".json"), summary)
    audit(dest, pilot)
    print("verified", archive)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "test", "audit"))
    p.add_argument("--trials", type=Path, default=Path("work/pulse"))
    p.add_argument("--out", type=Path, default=Path("work/recomputed"))
    args = p.parse_args()
    run(args.stage, args.trials, args.out)
