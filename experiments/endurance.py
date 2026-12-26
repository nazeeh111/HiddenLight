"""Long holds and matched failures under fresh, cyclic illumination."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import replace
from itertools import groupby
from pathlib import Path

import numpy as np

from hiddenlight import Tracker, simulate
from hiddenlight.consensus import RULE
from hiddenlight.recording import canonical, digest

from .bench import frozen, read_result, write_result
from .consensus import code_id

ROOMS = (41, 42, 43, 44, 45, 46)
METHODS = ("consensus", "particle-check", "ema")
CASES = (
    "empty",
    "hold-35",
    "hold-65",
    "hold-100",
    "faults",
    "ambiguous",
    "impostor",
    "carry",
    "replace",
)
SLOTS = 1546


def sequence(room, case):
    """The extra light is an independent Poisson source in the synthetic scene."""
    long_case = case == "empty" or case.startswith("hold")
    base = "carry" if case.startswith("hold") else case
    signal = int(case.split("-")[-1]) / 100 if case.startswith("hold") else 1.0
    rec, truth = simulate(
        base,
        44000 + room,
        room=room,
        obj=room,
        drift="quiet" if long_case else "step",
        signal=signal,
        duration=SLOTS if long_case else 242,
    )
    if not long_case:
        return rec, truth
    rng = np.random.default_rng([375, room])
    n = SLOTS
    t = np.arange(n)[:, None, None] / 25
    zone = np.arange(16)[None, :, None]
    b = np.arange(48)[None, None, :]
    # Repeated broad changes, a traveling delayed component, and a local source
    # in one column. Refresh the corrupted column every ten seconds.
    level = 12 * (1 + np.sin(2 * np.pi * t / 17)) + 27 * ((t % 11) >= 5)
    sweep = 17 * np.exp(-0.5 * ((b - 30 - 7 * np.sin(2 * np.pi * t / 23)) / 2.3) ** 2)
    stripe = zone % 4 == (room + (t // 10)) % 4
    spot = 31 * stripe * np.exp(-0.5 * ((b - 35) / 2.5) ** 2) * ((t % 10) >= 4)
    extra = rng.poisson(level + sweep + spot).astype(np.int32)
    frames = tuple(replace(f, hist=f.hist + extra[i]) for i, f in enumerate(rec.frames[48:]))
    return replace(
        rec,
        frames=rec.frames[:48] + frames,
        origin="Simulation, finite hold with cyclical additive illumination",
    ), truth


def _longest(values, value):
    return max((len(list(g)) for v, g in groupby(values) if v == value), default=0)


def assess(rec, labels, method):
    tracker = Tracker(rec.settings, rec.geometry, method=method)
    rows = []
    for f, truth in zip(rec.frames, labels, strict=True):
        start = time.perf_counter_ns()
        o = tracker.update(f)
        cost = (time.perf_counter_ns() - start) / 1e6
        if truth.present is None:
            continue
        pos = o.state == "tracking"
        error = None
        if pos and truth.present:
            error = float(np.hypot(truth.x - o.x_m, truth.z - o.z_m))
        hit = error is not None and error <= 0.15
        rows.append(
            (truth.elapsed, truth.event, pos, hit, truth.present, error, o.state, o.reason, cost)
        )
    stationary = [r for r in rows if r[1] == "stationary"]
    hits = [r[3] for r in stationary]
    neg = [r for r in rows if not r[4]]
    errors = [r[5] for r in rows if r[5] is not None]

    def recovery(start, end):
        result = next((r[0] - start for r in rows if start <= r[0] < end and r[3]), None)
        return result / 25 if result is not None else None

    def first_loss():
        return hits.index(False) / 25 if False in hits else None

    # Reconstruct the complete binary decision trace from the run lengths.
    spans = [
        [k[0], k[1], k[2], len(list(g))] for k, g in groupby(rows, key=lambda r: (r[6], r[7], r[3]))
    ]
    return dict(
        slots=len(rows),
        positive=len(rows) - len(neg),
        empty=len(neg),
        false=sum(r[2] for r in neg),
        correct=sum(r[3] for r in rows),
        p90_error_m=float(np.quantile(errors, 0.9)) if errors else None,
        stationary=len(hits),
        retained=sum(hits),
        loss_s=first_loss(),
        max_break_s=_longest(hits, False) / 25,
        continuous_s=_longest(hits, True) / 25,
        first_entry_s=recovery(12, 46),
        post_gap_s=recovery(64, 89),
        post_clip_s=recovery(95, 112),
        return_s=recovery(193, 242),
        after_movement_positions=sum(r[2] for r in rows if 132 <= r[0] < 177),
        late=sum(r[8] > 40 for r in rows),
        spans=spans,
        windows=[sum(hits[j : j + 250]) for j in range(0, len(hits), 250)],
    )


def run(folder):
    policy = frozen()
    assert json.loads(RULE.read_text())["code"] == code_id()
    tag = digest([policy["protocol"], code_id(), Path(__file__).read_text()])
    folder.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for room in ROOMS:
        hashes = {}
        for case in CASES:
            path = folder / f"{room}-{case}.gz"
            if not path.exists():
                rec, truth = sequence(room, case)
                h = hashlib.sha256(canonical(rec.header()))
                for f in rec.frames:
                    h.update(canonical([f.seq, f.t_ns, f.phase, f.issue]))
                    for a in (f.hist, f.distance_mm, f.ambient):
                        if a is not None:
                            h.update(a.astype("<i4", copy=False).tobytes())
                row = dict(
                    room=room,
                    case=case,
                    protocol=tag,
                    inputs=h.hexdigest(),
                    methods={m: assess(rec, truth, m) for m in METHODS},
                )
                write_result(path, row)
            row = read_result(path)
            if row["protocol"] != tag or row["room"] != room or row["case"] != case:
                raise ValueError(f"inconsistent cached result {path}")
            hashes[case] = row["inputs"]
            all_rows.append(row)
            print(room, case, flush=True)
        if hashes["ambiguous"] != hashes["impostor"] or hashes["carry"] != hashes["replace"]:
            raise ValueError("semantic controls lost their coupling")
    write_result(folder / "endurance.json.gz", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("work/endurance"))
    run(p.parse_args().out)
