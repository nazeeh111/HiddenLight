"""Matched prior empty references under stale versus current illumination.

The recording starts a new visit. It cannot demonstrate uninterrupted tracking
while a target is removed. All observations are fresh numerical simulations.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from hiddenlight import Frame, Recording, Settings, calibrate
from hiddenlight.recording import digest

from . import family_study as model
from . import generalization as shift
from . import transport as sim
from .bench import FIELDS, read_result, write_result
from .report import BASE, benchmark_hash, pack, save_report, unpack
from .transport_report import metrics

PILOT = (790, 791)
TEST = tuple(i for i in range(810, 842) if i % 4 in (2, 3))
ARMS = ("stale", "renewed")
FREEZE = BASE / "refresh-pilot.json"


def protocol():
    if json.loads(shift.FREEZE.read_bytes())["protocol"] != shift.tag():
        raise ValueError("unregistered disturbance")
    return digest([shift.tag(), Path(__file__).read_text()])


def draws(i):
    """Draw each true empty reference before any subsequent scene exposure."""
    r = sim.room(i)
    relay = sim.Relay(r)
    nuisance = shift.shifted_mean(i)
    lamp, _ = sim.change(r, sim.CHANGE)
    bright = r.ambient + lamp
    base = relay.direct + r.background
    shapes = relay.target(r.end)
    scale = r.total / np.sum(shapes, axis=(1, 2))
    program = []
    for t in range(sim.END):
        xy = sim.position(r, t)
        raw = relay.target(xy) if sim.ENTRY <= t < sim.HOLD else shapes if xy else (0, 0)
        program.append((0, *(x * k for x, k in zip(raw, scale, strict=True))))
    for j, channel in enumerate(sim.CHANNELS):
        settings = Settings(
            sensor="simulated",
            firmware="transport-" + channel,
            unit="signed synthetic bins",
            clip=32767,
        )

        def frame(k, phase, rng, signal=0, changed=False, channel=channel, settings=settings):
            ambient = bright if changed else r.ambient
            incident = base + ambient + signal + (nuisance if changed else 0)
            hist, aux = sim.readout(incident, ambient, channel, rng)
            mm = np.rint(relay.range_mm + rng.normal(0, 2.7, 16)).astype(np.int32)
            start = settings.wall_start if phase == "wall" else settings.start
            return Frame(k, k * settings.dt_ns, phase, hist[:, start : start + 48], mm, aux)

        ref_rng = np.random.default_rng([829012, i, j])
        wall = tuple(frame(k, "wall", ref_rng) for k in range(24))
        stale = tuple(frame(k, "empty", ref_rng) for k in range(24, 48))
        new_rng = np.random.default_rng([36519, i, j])
        renewed = tuple(frame(k, "empty", new_rng, changed=True) for k in range(24, 48))
        if any(np.array_equal(a.hist, b.hist) for a, b in zip(stale, renewed, strict=True)):
            raise ValueError("unchanged reference exposure")
        for n, case in enumerate(sim.PANELS):
            rng = np.random.default_rng([401172, i, j, n])
            scene = tuple(frame(k + 48, "track", rng, s[n], True) for k, s in enumerate(program))
            left = Recording(
                f"refresh-{i}-{j}-{n}",
                "simulation",
                settings,
                r.pose,
                wall + stale + scene,
                origin="Paired synthetic reference test",
            )
            right = replace(left, frames=wall + renewed + scene)
            yield channel, case, list(sim.program(r, case)), left, right


def capture(i, c, k, y, a, b, basis, tag):
    records = {"stale": a, "renewed": b}
    start = (i + i // 4 + sim.CHANNELS.index(c) + sim.PANELS.index(k)) % 2
    order = ARMS[start:] + ARMS[:start]
    data = {}
    for key in order:
        rec = records[key]
        try:
            r = shift.readout(rec, basis)
        except ValueError:
            # Only a rejected fit is an abstaining trial. Propagate all other failures.
            try:
                calibrate(rec.frames[:24], rec.frames[24:48], rec.settings, rec.geometry)
            except ValueError as exc:
                r = dict(
                    setup_s=0.0,
                    issue=str(exc),
                    calibration=None,
                    frames=[
                        [
                            f.seq,
                            "insufficient",
                            "recalibrate",
                            None,
                            None,
                            None,
                            None,
                            None,
                            0.0,
                            0.0,
                        ]
                        for f in rec.frames[48:]
                    ],
                )
            else:
                raise
        r["inputs"] = benchmark_hash(rec)
        r["wall"] = benchmark_hash(rec.prefix(24))
        r["reference"] = benchmark_hash(rec.prefix(48))
        # Compare both full recordings with the same reference substituted only
        # for this identity check. The readout above sees the original record.
        r["standardized"] = benchmark_hash(replace(rec, frames=a.frames[:48] + rec.frames[48:]))
        data[key] = r
    return dict(
        block=i,
        channel=c,
        case=k,
        protocol=tag,
        order=order,
        data=data,
        fields=FIELDS,
        truth=y,
        references=[24, 24],
        hz=25,
        source=a.source,
    )


def validate(rows, blocks):
    expected = [(i, c, k) for i in blocks for c in sim.CHANNELS for k in sim.PANELS]
    if [(x["block"], x["channel"], x["case"]) for x in rows] != expected:
        raise ValueError("incorrect refresh groups")
    tag = protocol()
    inputs = set()
    for r in rows:
        if (
            r["protocol"] != tag
            or r["references"] != [24, 24]
            or r["hz"] != 25
            or r["fields"] != FIELDS
            or r["source"] != "simulation"
            or sorted(r["order"]) != sorted(ARMS)
        ):
            raise ValueError("changed protocol")
        a, b = (r["data"][k] for k in ARMS)
        if (
            a["wall"] != b["wall"]
            or a["reference"] == b["reference"]
            or a["standardized"] != b["standardized"]
            or a["standardized"] != a["inputs"]
        ):
            raise ValueError("a mismatched scene or copied reference")
        for x, y in zip(r["truth"], sim.program(sim.room(r["block"]), r["case"]), strict=True):
            if (
                x[:2] != y[:2]
                or x[-1] != y[-1]
                or (y[1] and not np.allclose(x[2:4], y[2:4], atol=1e-10, rtol=0))
                or (not y[1] and x[2:4] != [None, None])
            ):
                raise ValueError("unexpected truth")
        for arm in (a, b):
            if arm["inputs"] in inputs:
                raise ValueError("repeated trial")
            inputs.add(arm["inputs"])
            for f, y in zip(arm["frames"], r["truth"], strict=True):
                if (
                    f[0] != y[0]
                    or f[1] not in ("insufficient", "tracking")
                    or any((v is not None) != (f[1] == "tracking") for v in f[3:6])
                    or min(f[-2:]) < 0
                ):
                    raise ValueError("missing or inconsistent decision")


def summarize(rows, blocks=TEST):
    validate(rows, blocks)
    groups = {"all": rows}
    for channel in sim.CHANNELS:
        groups[channel] = [r for r in rows if r["channel"] == channel]
    result = {key: {m: metrics(g, m) for m in ARMS} for key, g in groups.items()}
    delta = []
    for i in blocks:
        subset = [r for r in rows if r["block"] == i]
        a, b = [metrics(subset, m) for m in ARMS]
        delta.append([b[k] - a[k] for k in ("retention", "false_fraction", "coverage")])
    values = np.asarray(delta)
    draws = np.random.default_rng(6017).integers(0, len(blocks), size=(10000, len(blocks)))
    return dict(
        scope="separate fresh sessions with a cleared reference and a persistent nuisance",
        protocol=protocol(),
        blocks=len(blocks),
        takes_per_arm=len(rows),
        reference_s_per_arm=48 * len(rows) / 25,
        empty_reference_frames_per_arm=24 * len(rows),
        profiles=result,
        renewed_minus_stale=dict(
            fields=["retention", "false_fraction", "coverage"],
            point=values.mean(axis=0).tolist(),
            paired_95=np.quantile(values[draws].mean(axis=1), [0.025, 0.975], axis=0).tolist(),
        ),
    )


def collect(folder, blocks):
    return [
        read_result(folder / f"{i}-{c}-{k}.gz")
        for i in blocks
        for c in sim.CHANNELS
        for k in sim.PANELS
    ]


def acquire(stage, folder):
    tag = protocol()
    basis = model.basis_from(json.loads(model.FREEZE.read_bytes()))
    if stage == "test" and json.loads(FREEZE.read_bytes())["protocol"] != tag:
        raise ValueError("missing pilot")
    root = folder / stage
    root.mkdir(exist_ok=True, parents=True)
    blocks = PILOT if stage == "pilot" else TEST
    for i in blocks:
        for c, k, y, a, b in draws(i):
            path = root / f"{i}-{c}-{k}.gz"
            if not path.exists():
                write_result(path, capture(i, c, k, y, a, b, basis, tag))
            r = read_result(path)
            if r["protocol"] != tag or any(
                r["data"][m]["inputs"] != benchmark_hash(o)
                for m, o in zip(ARMS, (a, b), strict=True)
            ):
                raise ValueError("stored take differs")
            print(i, c, k, flush=True)
    if stage == "pilot":
        save_report(folder / "pilot.json", summarize(collect(root, blocks), blocks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "test", "report", "audit"))
    p.add_argument("--trials", type=Path, default=Path("work/refresh"))
    p.add_argument("--out", type=Path, default=BASE)
    args = p.parse_args()
    if args.stage in ("pilot", "test"):
        acquire(args.stage, args.trials)
    else:
        name = "refresh.jsonl.gz"
        rows = (
            collect(args.trials / "test", TEST) if args.stage == "report" else unpack(BASE / name)
        )
        if json.loads(FREEZE.read_bytes())["protocol"] != protocol():
            raise ValueError("unexpected procedure")
        summary = summarize(rows)
        args.out.mkdir(exist_ok=True, parents=True)
        if args.stage == "report":
            path = args.out / name
            if path.exists():
                if unpack(path) != rows:
                    raise ValueError("different results already exist")
            else:
                with path.open("xb") as stream:
                    stream.write(pack(rows))
        save_report(args.out / "refresh.json", summary)
        for m, v in summary["profiles"]["all"].items():
            print(m, v["retained"], v["stationary"], v["false"], v["empty"])
