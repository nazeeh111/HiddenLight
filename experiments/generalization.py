"""Paired transfer to a displaced nuisance. One fixed exposure prefix per pair.

The first 76 scene slots are shared. Each alternative after that point uses
a new Poisson or categorical draw at the changed mean. Nothing is shifted
in a recording. The transformation in the estimator acts on pilot vectors.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from hiddenlight import Frame
from hiddenlight.recording import digest

from . import families as tracker
from . import family_study as previous
from . import transport as sim
from .bench import FIELDS, read_result, write_result
from .report import BASE, benchmark_hash, pack, save_report, unpack
from .transport_report import metrics

PILOT = (690, 691)
BLOCKS = tuple(i for i in range(710, 742) if i % 4 in (2, 3))
METHODS = ("fixed", "expanded")
LEVELS = ("original", "displaced")
FREEZE = BASE / "generalization-pilot.json"


def expand(basis):
    """Augment the pilot span with translated copies of its dominant direction.

    Only training controls enter this transformation. Zero padding is applied
    along delay. Column shifts are cyclic. Rows are demeaned again.
    """
    vectors = list(basis)
    lead = basis[0].reshape(4, 4, 26)
    for dx in range(4):
        for dt in (-4, -2, 0, 2, 4):
            if (dx, dt) == (0, 0):
                continue
            values = np.roll(lead, dx, axis=1)
            values = np.pad(values, ((0, 0), (0, 0), (4, 4)))[:, :, 4 - dt : 30 - dt]
            vectors.append((values - values.mean(axis=-1, keepdims=True)).ravel())
    _, s, vh = np.linalg.svd(np.array(vectors), full_matrices=False)
    return vh[s > 1e-7]


def tag():
    return digest([previous.protocol(), previous.FREEZE.read_text(), Path(__file__).read_text()])


def parameters(i):
    # Balance direction, delay sign and intensity, without choosing by result.
    j = i // 4
    return (1 if j % 2 else -1), (2.75 if (j // 2) % 2 else -2.75)


def shifted_mean(i):
    dx, dt = parameters(i)
    weights = np.roll(np.array([0.0, 24.0, 11.0, 0.0]), dx)
    delay = np.arange(sim.BINS)[None, :]
    return weights[np.arange(16)[:, None] % 4] * np.exp(-0.5 * ((delay - 47 - dt) / 2.1) ** 2)


def pairs(i):
    r = sim.room(i)
    if r.challenge != "local":
        raise ValueError("expected the local illumination condition")
    relay = sim.Relay(r)
    paths = relay.target(r.end)
    fixed = [0, *(v * r.total / v.sum() for v in paths)]
    shifted = shifted_mean(i)
    for channel, case, rec, truth in sim.synthesize(i):
        settings = rec.settings
        start = settings.start
        prefix = rec.frames[: 48 + sim.CHANGE]
        suffix = []
        rng = np.random.default_rng(
            [773414, i, sim.CHANNELS.index(channel), sim.PANELS.index(case)]
        )
        for t in range(sim.CHANGE, sim.END):
            lamp, _ = sim.change(r, t)
            signal = fixed[sim.PANELS.index(case)] if t < sim.EXIT else 0
            ambient = r.ambient + lamp
            hist, measured = sim.readout(
                r.background + relay.direct + ambient + shifted + signal, ambient, channel, rng
            )
            mm = np.rint(relay.range_mm + rng.normal(0, 2.7, 16)).astype(np.int32)
            seq = t + 48
            suffix.append(
                Frame(seq, seq * settings.dt_ns, "track", hist[:, start : start + 48], mm, measured)
            )
        alt = replace(rec, frames=prefix + tuple(suffix))
        if any(
            np.array_equal(a.hist, b.hist)
            for a, b in zip(rec.frames[len(prefix) :], suffix, strict=True)
        ):
            raise ValueError("reused exposure")
        yield channel, case, truth, rec, alt


def readout(rec, basis):
    # The only inputs are settings, survey, designated references, a
    # pilot-trained basis and one ordered scene measurement per update.
    start = time.perf_counter()
    reader = tracker.Readout(rec.settings, rec.geometry, rec.frames[:48], basis, True)
    setup = time.perf_counter() - start
    results = []
    for frame in rec.frames[48:]:
        w, t = time.perf_counter_ns(), time.process_time_ns()
        decision, candidate = reader.update(frame)
        results.append(
            [
                frame.seq,
                *decision,
                *candidate[:2],
                (time.perf_counter_ns() - w) / 1e6,
                (time.process_time_ns() - t) / 1e6,
            ]
        )
    return dict(calibration=reader.cal.id, issue=None, setup_s=setup, frames=results)


def item(i, channel, case, truth, a, b, tag_id, bases):
    j = sim.CHANNELS.index(channel) + sim.PANELS.index(case) + i // 4 + i
    order = METHODS if j % 2 else METHODS[::-1]
    views = {}
    for level in LEVELS if (j // 2) % 2 else LEVELS[::-1]:
        rec = a if level == "original" else b
        views[level] = dict(
            inputs=benchmark_hash(rec),
            prefix=benchmark_hash(rec.prefix(48 + sim.CHANGE)),
            data={m: readout(rec, bases[m]) for m in order},
        )
    return dict(
        block=i,
        case=case,
        channel=channel,
        order=order,
        profile=a.profile,
        change=parameters(i),
        protocol=tag_id,
        views=views,
        unit="simulation",
        fields=FIELDS,
        truth=truth,
        hz=25,
        references=[24, 24],
    )


def validate(rows, blocks):
    t = tag()
    seen = set()
    if [(r["block"], r["channel"], r["case"]) for r in rows] != [
        (i, c, k) for i in blocks for c in sim.CHANNELS for k in sim.PANELS
    ]:
        raise ValueError("unexpected pairing")
    for row in rows:
        i = row["block"]
        original, alt = (row["views"][name] for name in LEVELS)
        if (
            row["protocol"] != t
            or row["references"] != [24, 24]
            or row["hz"] != 25
            or row["fields"] != FIELDS
            or row["unit"] != "simulation"
            or row["change"] != list(parameters(i))
            or original["prefix"] != alt["prefix"]
        ):
            raise ValueError("unexpected exposure")
        for x, y in zip(row["truth"], sim.program(sim.room(i), row["case"]), strict=True):
            if (
                x[:2] != y[:2]
                or x[-1] != y[-1]
                or (y[1] and math.dist(x[2:4], y[2:4]) > 1e-9)
                or (not y[1] and x[2:4] != [None, None])
            ):
                raise ValueError("invalid reference program")
        for view in (original, alt):
            if view["inputs"] in seen:
                raise ValueError("repeated full take")
            seen.add(view["inputs"])
        if len({v["calibration"] for view in (original, alt) for v in view["data"].values()}) != 1:
            raise ValueError("calibration changed within a pair")
        for m in METHODS:
            a, b = (v["data"][m]["frames"] for v in (original, alt))
            for j, (p, q, truth) in enumerate(zip(a, b, row["truth"], strict=True)):
                if j < sim.CHANGE and p[:-2] != q[:-2]:
                    raise ValueError("noncausal prefix")
                for f in (p, q):
                    if (
                        f[0] != truth[0]
                        or min(f[-2:]) < 0
                        or f[1] not in ("tracking", "insufficient")
                        or any((x is not None) != (f[1] == "tracking") for x in f[3:6])
                    ):
                        raise ValueError("inconsistent decision")


def summarize(rows, blocks=BLOCKS):
    validate(rows, blocks)
    cases = {}
    effects = {}
    samples = np.random.default_rng(37424).integers(0, len(blocks), size=(10000, len(blocks)))
    for level in LEVELS:
        g = [dict(case=r["case"], truth=r["truth"], data=r["views"][level]["data"]) for r in rows]
        cases[level] = {m: metrics(g, m) for m in METHODS}
        for m in METHODS:
            assert cases[level][m]["after_total"] == len(blocks) * 4 * (sim.EXIT - sim.CHANGE)
    for name, coeff in [
        ("fixed_transfer", [-1, 0, 1, 0]),
        ("expanded_transfer", [0, -1, 0, 1]),
        ("expanded_under_shift", [0, 0, -1, 1]),
        ("interaction", [1, -1, -1, 1]),
    ]:
        counts = []
        for i in blocks:
            subtotal = []
            for level in LEVELS:
                group = [
                    dict(case=r["case"], truth=r["truth"], data=r["views"][level]["data"])
                    for r in rows
                    if r["block"] == i
                ]
                for m in METHODS:
                    v = metrics(group, m)
                    subtotal.append([v["after_hits"] / v["after_total"], v["false_fraction"]])
            counts.append(np.asarray(coeff) @ np.asarray(subtotal))
        d = np.stack(counts)
        effects[name] = dict(
            point=d.mean(axis=0).tolist(),
            paired_95=np.quantile(d[samples].mean(axis=1), [0.025, 0.975], axis=0).tolist(),
        )
    return dict(
        scope="paired simulated transfer, nuisance varied at scene slot 76",
        protocol=tag(),
        blocks=len(blocks),
        paired_takes=len(rows),
        charged_reference_s=2 * len(rows) * 48 / 25,
        charged_empty_frames=2 * len(rows) * 24,
        common_prefix=76,
        profiles=cases,
        effects=effects,
        effect_fields=["post_change_retention", "false_fraction"],
    )


def acquire(stage, folder):
    fixed = previous.basis_from(json.loads(previous.FREEZE.read_bytes()))
    bases = {"fixed": fixed, "expanded": expand(fixed)}
    code = tag()
    if stage == "test" and json.loads(FREEZE.read_bytes())["protocol"] != code:
        raise ValueError("pilot changed")
    folder = folder / stage
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in PILOT if stage == "pilot" else BLOCKS:
        for c, k, y, a, b in pairs(i):
            dest = folder / f"{i}-{c}-{k}.gz"
            if not dest.exists():
                write_result(dest, item(i, c, k, y, a, b, code, bases))
            r = read_result(dest)
            if r["protocol"] != code or any(
                benchmark_hash(o) != r["views"][mode]["inputs"]
                for mode, o in zip(LEVELS, (a, b), strict=True)
            ):
                raise ValueError("stale generated take")
            rows.append(r)
            print(i, c, k, "matched", flush=True)
    if stage == "pilot":
        receipt = summarize(rows, PILOT)
        receipt["rank"] = len(bases["expanded"])
        save_report(folder.parent / "pilot.json", receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "test", "report", "audit"))
    p.add_argument("--trials", type=Path, default=Path("work/generalization"))
    p.add_argument("--out", type=Path, default=BASE)
    a = p.parse_args()
    if a.stage in ("pilot", "test"):
        acquire(a.stage, a.trials)
    else:
        trace = "generalization.jsonl.gz"
        if a.stage == "report":
            rows = [
                read_result(a.trials / "test" / f"{i}-{c}-{k}.gz")
                for i in BLOCKS
                for c in sim.CHANNELS
                for k in sim.PANELS
            ]
        else:
            rows = unpack(BASE / trace)
        if json.loads(FREEZE.read_bytes())["protocol"] != tag():
            raise ValueError("wrong transferred procedure")
        result = summarize(rows)
        a.out.mkdir(exist_ok=True, parents=True)
        if a.stage == "report":
            path = a.out / trace
            if path.exists():
                if unpack(path) != rows:
                    raise ValueError("choose a different output path")
            else:
                with path.open("xb") as stream:
                    stream.write(pack(rows))
        save_report(a.out / "generalization.json", result)
        for level, g in result["profiles"].items():
            for m, x in g.items():
                print(level, m, x["after_hits"], x["after_total"], x["false"], x["empty"])
