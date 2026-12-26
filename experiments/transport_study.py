"""Frozen geometry and readout stress test. Generate one block at a time.

No scene name, rendering law, target property or label is passed to update().
Files are independently checked before reuse. The receipts include all
reference costs and any rejected calibrations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from hiddenlight import PredictiveTracker, Tracker
from hiddenlight.model import project
from hiddenlight.recording import canonical, digest

from . import transport as sim
from .bench import FIELDS, read_result, write_result
from .predictive import protocol as base_protocol
from .report import BASE, benchmark_hash, save_report

PILOT = range(190, 194)
TEST = range(211, 235)
METHODS = ("consensus", "predictive", "diagonal", "mixed")
FREEZE = BASE / "transport-pilot.json"


def fingerprint():
    return digest(
        [
            base_protocol(),
            Path(sim.__file__).read_text(),
            Path(__file__).read_text(),
            Path(__file__).with_name("transport_report.py").read_text(),
        ]
    )


def path_delay(centre, path, j):
    """Path j out, i in. Fitted clock offsets apply at the receiver only."""
    return centre + 0.5 * (path[:, j, None] - path)


def dictionary(bank, geometry, settings, mixture):
    """Approximate nonconfocal returns using zone centres instead of ray samples.

    Both intervention dictionaries share a Gaussian pulse, a flat face aimed
    at the wall origin, centre visibility and a projected-area range weight.
    The mixture is specified in advance and constant across all positions.
    """
    x, z = bank.grid.T[:, :, None]
    u, v, _ = bank.cal.spots.T
    d = np.sqrt((x - u) ** 2 + v * v + z * z)
    visible = (u >= geometry.screen_x) | (z * (geometry.screen_x - u) / (x - u) < geometry.screen_z)
    facing = (x * (x - u) + z * z) / (np.hypot(x, z) * d)
    mass = visible * np.maximum(facing, 0) * z / d**3
    # Each leg includes the sensor to relay distance. The fitted direct
    # time origin is half of the full timing path in the same bin units.
    centre = bank.cal.wall_bins + d / settings.bin_m
    path = (np.sqrt(geometry.wall_m**2 + u * u + v * v) + d) / settings.bin_m
    bins = np.arange(bank.gate, settings.bins)

    def normalize(arr):
        return arr / np.maximum(arr.sum(axis=(1, 2), keepdims=True), 1e-20)

    def pulse(t):
        return np.exp(-0.5 * ((t[..., None] - bins) / 1.55) ** 2)

    retrace = normalize(pulse(centre) * mass[..., None])
    # Accumulate over transmitting zones j, keep receiving zones i.
    cross = np.zeros_like(retrace)
    for j in range(16):
        cross += pulse(path_delay(centre, path, j)) * (mass * mass[:, j, None])[..., None]
    combined = project((1 - mixture) * retrace + mixture * normalize(cross))
    mat = combined.reshape(len(x), -1)
    return (mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-10)).astype(np.float32)


class Intervention(Tracker):
    def __init__(self, settings, geometry, mixture):
        super().__init__(settings, geometry)
        self.mixture = mixture

    def finish_calibration(self):
        first = self.bank is None
        result = super().finish_calibration()
        if first:
            self.bank.templates = dictionary(self.bank, self.geometry, self.settings, self.mixture)
        return result


def run(settings, geometry, frames, method):
    start = time.perf_counter()
    if method == "consensus":
        tracker = Tracker(settings, geometry)
    elif method == "predictive":
        tracker = PredictiveTracker(settings, geometry)
    else:
        tracker = Intervention(settings, geometry, {"diagonal": 0.0, "mixed": 0.5}[method])
    for f in frames[: 2 * sim.REF]:
        tracker.update(f)
    issue = None
    try:
        cal = tracker.finish_calibration().id
    except ValueError as error:
        # Rejected references count as a miss on every positive slot.
        cal = None
        issue = str(error)
    setup = time.perf_counter() - start
    data = []
    for f in frames[2 * sim.REF :]:
        start, cpu = time.perf_counter_ns(), time.process_time_ns()
        if issue is None:
            o = tracker.update(f)
            row = [o.seq, o.state, o.reason, o.x_m, o.z_m, o.radius_m, o.weight, o.score]
        else:
            row = [f.seq, "insufficient", "recalibrate", None, None, None, None, None]
        data.append(
            row + [(time.perf_counter_ns() - start) / 1e6, (time.process_time_ns() - cpu) / 1e6]
        )
    return dict(calibration=cal, issue=issue, setup_s=setup, frames=data)


def key(block, channel, case):
    return f"{block}-{channel}-{case}"


def ordered(block, channel, case):
    replicate, cell = divmod(block - TEST.start, 4)
    at = (
        replicate + cell + sim.CHANNELS.index(channel) * len(sim.PANELS) + sim.PANELS.index(case)
    ) % len(METHODS)
    return METHODS[at:] + METHODS[:at]


def measure(block, channel, case, rec, truth, tag):
    order = ordered(block, channel, case)
    data = {m: run(rec.settings, rec.geometry, rec.frames, m) for m in order}
    ref = hashlib.sha256()
    for f in rec.frames[: 2 * sim.REF]:
        ref.update(canonical(f.payload()))
    return dict(
        block=block,
        channel=channel,
        case=case,
        protocol=tag,
        inputs=benchmark_hash(rec),
        references=ref.hexdigest(),
        source=rec.source,
        profile=rec.profile,
        hz=rec.settings.hz,
        wall=sim.REF,
        empty=sim.REF,
        order=order,
        fields=FIELDS,
        truth=truth,
        data=data,
    )


def check(row, block, channel, case, tag):
    if (
        row["protocol"] != tag
        or row["source"] != "simulation"
        or (row["block"], row["channel"], row["case"]) != (block, channel, case)
        or row["order"] != list(ordered(block, channel, case))
        or row["fields"] != FIELDS
        or sorted(row["data"]) != sorted(METHODS)
        or (row["wall"], row["empty"], row["hz"]) != (24, 24, 25)
    ):
        raise ValueError("stale or mispaired observation")
    truth = list(sim.program(sim.room(block), case))
    if len(row["truth"]) != sim.END:
        raise ValueError("wrong duration")
    for a, b in zip(row["truth"], truth, strict=True):
        if (
            a[:2] != b[:2]
            or a[4] != b[4]
            or (b[1] and not np.allclose(a[2:4], b[2:4], rtol=0, atol=1e-10))
            or (not b[1] and a[2:4] != [None, None])
        ):
            raise ValueError("unmatched program")
    if len({v["calibration"] for v in row["data"].values()}) != 1:
        raise ValueError("different fitted references")
    for item in row["data"].values():
        if (item["calibration"] is None) != (item["issue"] is not None):
            raise ValueError("missing calibration issue")
        for frame, label in zip(item["frames"], truth, strict=True):
            if frame[0] != label[0] or len(frame) != len(FIELDS) or min(frame[-2:]) < 0:
                raise ValueError("missing decision or measurement")
            if frame[1] not in ("tracking", "lost", "absent", "insufficient") or any(
                (x is not None) != (frame[1] == "tracking") for x in frame[3:6]
            ):
                raise ValueError("inconsistent state")
    for p, q in zip(
        row["data"]["predictive"]["frames"], row["data"]["consensus"]["frames"], strict=True
    ):
        if p[1] == "tracking" and (p[1] != q[1] or p[3:6] != q[3:6]):
            raise ValueError("predictive rule changed a proposal")
    return row


def acquire(stage, out):
    pilot = stage == "pilot"
    tag = fingerprint()
    if not pilot and json.loads(FREEZE.read_bytes())["protocol"] != tag:
        raise ValueError("the experiment differs from the pilot")
    base = out / stage
    base.mkdir(exist_ok=True, parents=True)
    for block in PILOT if pilot else TEST:
        for channel, case, rec, truth in sim.synthesize(block):
            name = key(block, channel, case)
            path = base / (name + ".gz")
            if not path.exists():
                write_result(path, measure(block, channel, case, rec, truth, tag))
            row = check(read_result(path), block, channel, case, tag)
            if row["inputs"] != benchmark_hash(rec):
                raise ValueError("recording changed on regeneration")
            print(name, "checked", flush=True)


def convergence():
    """Pilot-only quadrature check against finer angular and surface sampling."""
    rows = []
    for block in PILOT:
        r = sim.room(block)
        for event, point in (("entry", r.start), ("hold", r.end)):
            x = sim.Relay(r).target(point)
            y = sim.Relay(r, 4, 5).target(point)
            diffs = []
            for a, b in zip(x, y, strict=True):
                p, q = a / a.sum(), b / b.sum()
                diffs.append(
                    dict(
                        tv=float(0.5 * np.abs(p - q).sum()),
                        relative_mass=float(a.sum() / b.sum() - 1),
                        delta_bins=float(((p - q) * np.arange(sim.BINS)).sum()),
                    )
                )
            rows.append(dict(block=block, point=event, retrace=diffs[0], diffuse=diffs[1]))
    return rows


def record_pilot(directory, output):
    from .transport_report import collect, metrics

    rows = collect(directory / "pilot", PILOT)
    result = dict(
        protocol=fingerprint(),
        pilot=list(PILOT),
        test=list(TEST),
        fixed="No tuning. Original thresholds, mixture 0.5, width 1.55 bins.",
        comparison=convergence(),
        pilot_results={m: metrics(rows, m) for m in METHODS},
    )
    save_report(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "test"))
    p.add_argument("--out", type=Path, default=Path("work/transport"))
    a = p.parse_args()
    acquire(a.stage, a.out)
    if a.stage == "pilot":
        record_pilot(a.out, a.out / "pilot.json")
