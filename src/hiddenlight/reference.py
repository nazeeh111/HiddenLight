"""Evaluation-only clock registration for independent physical measurements."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .analysis import Run


@dataclass(frozen=True)
class Reference:
    time_ns: int
    present: bool | None
    x_m: float | None
    z_m: float | None
    sigma_m: float | None


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["time_ns", "present", "x_m", "z_m", "sigma_m"]:
            raise ValueError("expected time_ns,present,x_m,z_m,sigma_m")
        refs = []
        for row in reader:
            if row["present"] not in ("0", "1", "?"):
                raise ValueError("presence is 0, 1 or ?")
            t = int(row["time_ns"])
            if t < 0 or (refs and t <= refs[-1].time_ns):
                raise ValueError("reference times must increase")
            pos = [float(row[k]) if row[k] else None for k in ("x_m", "z_m", "sigma_m")]
            if any(x is not None and not math.isfinite(x) for x in pos):
                raise ValueError("nonfinite reference")
            if row["present"] == "1":
                if any(x is None for x in pos) or pos[-1] < 0:
                    raise ValueError("positive labels require a surveyed position and uncertainty")
            elif any(x is not None for x in pos):
                raise ValueError("absent and unknown labels cannot have a position")
            refs.append(Reference(t, {"?": None, "1": True, "0": False}[row["present"]], *pos))
    if not refs:
        raise ValueError("no reference data")
    return refs


def _register(anchors, frames, tolerance_ns):
    if len(anchors) < 3 or any(
        len(a) != 2 or any(type(t) is not int or t < 0 for t in a) for a in anchors
    ):
        raise ValueError("at least three (reference_ns, host_ns) pulse pairs required")
    if any(a[0] >= b[0] or a[1] >= b[1] for a, b in zip(anchors, anchors[1:], strict=False)):
        raise ValueError("sync anchors must increase on both clocks")
    if anchors[0][1] > frames[0].t_ns or anchors[-1][1] < frames[-1].t_ns:
        raise ValueError("bracket the full scene with sync pulses")
    t0, h0 = anchors[0]
    x = np.asarray([a - t0 for a, _ in anchors], dtype=float)
    y = np.asarray([b - h0 for _, b in anchors], dtype=float)
    slope = float(np.dot(x - x.mean(), y - y.mean()) / np.dot(x - x.mean(), x - x.mean()))
    delta = y.mean() - slope * x.mean()
    residual = float(np.max(np.abs(delta + slope * x - y)))
    if not 0.995 < slope < 1.005 or residual > tolerance_ns / 2:
        raise ValueError("synchronization residual or clock drift too large")
    return lambda t: h0 + round(delta + slope * (t - t0)), residual, slope


def evaluate_reference(run: Run, refs, sync, *, tolerance_ms=12.0):
    """Join nearest independent samples once only. Abstentions remain in coverage."""
    rec = run.recording
    if rec.source != "device" or run.indexed:
        raise ValueError("independent physical assessment requires a device recording")
    if not 0 < tolerance_ms <= 500 / rec.settings.hz:
        raise ValueError("tolerance must be positive and no more than half a frame")
    if sync.get("profile") != rec.profile or sync.get("session") != rec.session:
        raise ValueError("reference does not match session and survey")
    a, b = [sync.get(k) for k in ("position_source", "presence_source")]
    if not (
        isinstance(a, str)
        and isinstance(b, str)
        and a.strip()
        and b.strip()
        and a.strip().casefold() != b.strip().casefold()
        and sync.get("independent") is True
    ):
        raise ValueError("declare two distinct independent measurement channels")
    frames = [f for f in rec.frames if f.phase == "track"]
    if not refs or not frames:
        raise ValueError("both streams need data")
    convert, residual, slope = _register(sync["anchors"], frames, tolerance_ms * 1e6)
    stamp = np.array([convert(r.time_ns) for r in refs], dtype=np.int64)
    if np.any(np.diff(stamp) <= 0):
        raise ValueError("reference timestamps must be unique and ordered")
    used, rows = set(), []
    errors, empty, false, present = [], 0, 0, 0
    for f in frames:
        j = int(np.searchsorted(stamp, f.t_ns))
        choices = [i for i in (j - 1, j) if 0 <= i < len(refs) and i not in used]
        idx = min(choices, key=lambda i: abs(int(stamp[i]) - f.t_ns), default=None)
        row = dict(seq=f.seq, matched=False, known=False)
        if idx is not None and abs(int(stamp[idx]) - f.t_ns) <= tolerance_ms * 1e6:
            used.add(idx)
            r = refs[idx]
            row.update(
                matched=True,
                known=r.present is not None,
                present=r.present,
                dt_ns=int(stamp[idx]) - f.t_ns,
                sigma_m=r.sigma_m,
            )
            o = run.observations[f.seq]
            if r.present is True:
                present += 1
                if o.state == "tracking":
                    error = math.hypot(o.x_m - r.x_m, o.z_m - r.z_m)
                    errors.append(error)
                    row.update(error_m=error)
            elif r.present is False:
                empty += 1
                false += o.state == "tracking"
        rows.append(row)
    return dict(
        scope="operator-declared independent reference, host receive time",
        position_source=a,
        presence_source=b,
        sync_residual_ns=residual,
        clock_scale=slope,
        tolerance_ms=tolerance_ms,
        matched=len(used),
        scene_slots=len(frames),
        unknown=len(frames) - empty - present,
        present=present,
        empty=empty,
        false_tracks=false,
        false_fraction=false / empty if empty else None,
        localization_coverage=sum(e <= 0.15 for e in errors) / present if present else None,
        p90_error_m=float(np.quantile(errors, 0.9)) if errors else None,
        abstentions=present - len(errors),
        rows=rows,
    )
