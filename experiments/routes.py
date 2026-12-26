"""Post-benchmark spatial transfer challenge. Freeze all readouts before drawing.

Only the trajectory changes. Use the pinned one-view simulator unmodified under
a scoped path replacement, then restore the original path before inference.
Run this experiment in its own single-threaded interpreter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np

from hiddenlight import Tracker
from hiddenlight.consensus import RULE
from hiddenlight.recording import digest

from .bench import ROOT, frozen, read_result, write_result
from .consensus import code_id
from .design import DRIFTS
from .report import benchmark_hash
from .sightlines import check

SIM = import_module("hiddenlight.simulate")
ROOMS = tuple(range(151, 171))
METHODS = ("consensus", "grid-check", "particle-check", "cnn")
CASES = ("anchor", "rotated", "empty")
DWELL = 120
CENTER = (0.84, 0.69)


def signature():
    network = json.loads((ROOT / "results/temporal.json").read_bytes())
    if (
        hashlib.sha256(Path(__file__).with_name("conv.py").read_bytes()).hexdigest()
        != network["architecture_sha256"]
        or network["protocol"] != frozen()["protocol"]
        or json.loads(RULE.read_bytes())["code"] != code_id()
    ):
        raise ValueError("frozen readout mismatch")
    return digest([network, code_id(), RULE.read_text(), Path(__file__).read_text()])


@dataclass(frozen=True)
class Route:
    room: int
    case: str
    drift: str
    seed: int
    angle_deg: float
    entry: int
    travel: int

    @property
    def key(self):
        return f"{self.room}-{self.case}"

    def path(self, t, case, offset):
        if case == "empty" or t < self.entry:
            return None, "empty"
        start = self.entry + self.travel
        if t < start:
            f = (start - t) / self.travel
            event = "entry"
        elif t < start + DWELL:
            f = 0
            event = "stationary"
        elif t < start + DWELL + self.travel:
            f = (t - start - DWELL) / self.travel
            event = "leaving"
        else:
            return None, "exit"
        origin = np.array(CENTER) + np.array([offset, -offset / 2]) / 7
        direction = -1 if self.angle_deg > 0 else 1
        swept = direction * 10.25 * f * f * (3 - 2 * f)
        angle = math.radians(swept + (self.angle_deg if self.case == "rotated" else 0))
        c, s = math.cos(angle), math.sin(angle)
        return np.array([[c, -s], [s, c]]) @ origin, event

    def inputs(self):
        variant = "empty" if self.case == "empty" else "stop"
        with patch.object(SIM, "_path", self.path):
            return SIM.simulate(variant, self.seed, room=self.room, obj=self.room, drift=self.drift)


def route(room, case):
    i = room - 151
    rng = np.random.default_rng(730_000 + room)
    angle = rng.uniform(14, 22.5) if i % 2 == 0 else rng.uniform(-12.5, -11.5)
    return Route(
        room,
        case,
        DRIFTS[(i // 2) % 5],
        710_000 + room,
        float(angle),
        int(rng.integers(12, 26)),
        int(rng.integers(18, 25)),
    )


def traces(rec, method):
    model = Tracker(rec.settings, rec.geometry, method=method)
    for f in rec.frames[:48]:
        model.update(f)
    model.finish_calibration()
    rows = []
    for f in rec.frames[48:]:
        start, cpu = time.perf_counter_ns(), time.process_time_ns()
        o = model.update(f)
        w, c = (time.perf_counter_ns() - start) / 1e6, (time.process_time_ns() - cpu) / 1e6
        rows.append(
            [
                f.seq,
                o.state,
                o.reason,
                o.x_m,
                o.z_m,
                o.radius_m,
                o.weight,
                o.score,
                round(w, 6),
                round(c, 6),
            ]
        )
    return rows


def learned(net, cfg, t, expected):
    from .conv import predict

    item = predict(net, t)
    if item["inputs"] != expected:
        raise ValueError("different acquisition")
    for x in item["frames"]:
        if x[6] < cfg["threshold"]:
            x[1] = "absent" if x[6] < 0.2 else "insufficient"
            x[3] = x[4] = None
        else:
            x[5] = cfg["radius_m"]
    return item["frames"]


def take(t, tag, net, cfg):
    rec, labels = t.inputs()
    key = benchmark_hash(rec)
    truth = [[r.seq, r.present, r.x, r.z, r.event] for r in labels[48:]]
    shift = (t.room + CASES.index(t.case)) % len(METHODS)
    order = METHODS[shift:] + METHODS[:shift]
    outputs = {m: learned(net, cfg, t, key) if m == "cnn" else traces(rec, m) for m in order}
    visible = None
    if t.case != "empty":
        visible = check(rec.geometry, [(p.x, p.z) for p in labels if p.present])
    return dict(
        protocol=tag,
        trial=asdict(t),
        inputs=key,
        reference=benchmark_hash(rec.prefix(48)),
        truth=truth,
        order=order,
        data=outputs,
        geometry_check=visible,
    )


def run(folder):
    import torch

    from .conv import load_frozen

    torch.set_num_threads(1)
    tag = signature()
    net, cfg = load_frozen()
    folder.mkdir(exist_ok=True, parents=True)
    for room in ROOMS:
        for case in CASES:
            t = route(room, case)
            path = folder / (t.key + ".gz")
            if not path.exists():
                write_result(path, take(t, tag, net, cfg))
            row = read_result(path)
            if row["trial"] != asdict(t) or row["protocol"] != tag:
                raise ValueError("mismatched or stale transfer study")
            print(room, case, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("work/routes"))
    run(p.parse_args().out)
