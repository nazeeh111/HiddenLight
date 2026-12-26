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

    def __post_init__(self):
        if type(self.time_ns) is not int or not 0 <= self.time_ns < 2**63:
            raise ValueError("use a nonnegative nanosecond timestamp")
        if self.present is not None and type(self.present) is not bool:
            raise ValueError("presence must be True, False or None")
        pos = self.x_m, self.z_m, self.sigma_m
        if self.present:
            if (
                any(type(x) not in (int, float) or not math.isfinite(x) for x in pos)
                or self.sigma_m < 0
            ):
                raise ValueError("positive labels require a finite position and uncertainty")
        elif any(x is not None for x in pos):
            raise ValueError("absent and unknown labels cannot have a position")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["time_ns", "present", "x_m", "z_m", "sigma_m"]:
            raise ValueError("expected time_ns,present,x_m,z_m,sigma_m")
        refs = []
        for row in reader:
            if None in row or any(x is None for x in row.values()):
                raise ValueError("reference row must contain exactly five columns")
            if row["present"] not in ("0", "1", "?"):
                raise ValueError("presence is 0, 1 or ?")
            t = int(row["time_ns"])
            if t < 0 or (refs and t <= refs[-1].time_ns):
                raise ValueError("reference times must increase")
            pos = [float(row[k]) if row[k] else None for k in ("x_m", "z_m", "sigma_m")]
            refs.append(Reference(t, {"?": None, "1": True, "0": False}[row["present"]], *pos))
    if not refs:
        raise ValueError("no reference data")
    return refs


def _register(anchors, frames, tolerance_ns):
    if len(anchors) < 3 or any(
        len(a) != 2 or any(type(t) is not int or not 0 <= t < 2**63 for t in a) for a in anchors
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


def _ordered_join(times, stamps, tolerance, ambiguous=None):
    """Return only pairs shared by every optimal monotone clock alignment.

    Maximize count, then minimize total absolute lag. Forward and backward
    prefix maxima give the best path through each edge. Every optimal path
    contains one edge of each rank. A pair is compulsory exactly when it is
    the sole optimal edge at its rank. Ties are never settled by the labels.
    """
    size = len(stamps)
    edges = []
    for i, t in enumerate(times):
        start = int(np.searchsorted(stamps, t - tolerance, side="left"))
        end = int(np.searchsorted(stamps, t + tolerance, side="right"))
        # Reference indices decrease within a row so a frame cannot be reused.
        for j in range(end - 1, start - 1, -1):
            edges.append((i, j, abs(int(stamps[j]) - t)))

    def sweep(reverse):
        best = [(0, 0)] * (size + 1)
        scores = []
        for _, column, lag in reversed(edges) if reverse else edges:
            j = size - 1 - column if reverse else column
            optimum = (0, 0)
            k = j
            while k:
                optimum = max(optimum, best[k])
                k -= k & -k
            value = (optimum[0] + 1, optimum[1] - lag)
            scores.append(value)
            k = j + 1
            while k <= size:
                best[k] = max(best[k], value)
                k += k & -k
        if reverse:
            scores.reverse()
        return scores

    left = sweep(False)
    right = sweep(True)
    optimum = max(left, default=(0, 0))
    ranks = [[] for _ in range(optimum[0])]
    for (i, j, lag), a, b in zip(edges, left, right, strict=True):
        if (a[0] + b[0] - 1, a[1] + b[1] + lag) == optimum:
            ranks[a[0] - 1].append((i, j))
    out = [None] * len(times)
    for possible in ranks:
        if len(possible) == 1:
            i, j = possible[0]
            out[i] = j
        elif ambiguous is not None:
            ambiguous.update(i for i, _ in possible)
    return out


def _sensitivity(rows, hits, present, empty, false):
    """Marginal bounds over unknown labels, conditional on a nonzero denominator.

    Unknown emissions can be true hits, misses or empty errors. Unknown
    abstentions can be empty successes or positive misses. Optimize each
    endpoint separately. A single completion need not attain both metrics.
    """
    u = sum(not r["known"] for r in rows)
    k = sum(not r["known"] and r["emitted"] for r in rows)
    coverage = None
    if present + u:
        coverage = [hits / (present + u), (hits + k) / (present + k) if present + k else 0.0]
    error = None
    if empty + u:
        low = false / (empty + u - k) if empty + u - k else 1.0
        high = (false + k) / (empty + k) if empty + k else 0.0
        error = [low, high]
    # A one-sigma disk is a perturbation scale, not a confidence region.
    scale = None
    if present:
        observed = [(r["error_m"], r["sigma_m"]) for r in rows if "error_m" in r]
        scale = [
            sum(e + s <= 0.15 for e, s in observed) / present,
            sum(e - s <= 0.15 for e, s in observed) / present,
        ]
    return dict(
        unknown_emissions=k,
        coverage_over_unknown_labels=coverage,
        false_fraction_over_unknown_labels=error,
        known_coverage_one_sigma_disk=scale,
    )


def evaluate_reference(run: Run, refs, sync, *, tolerance_ms=12.0):
    """Join independent samples in acquisition order. Abstentions remain in coverage."""
    run.verify()
    rec = run.recording
    virtual = rec.source == "simulation" and sync.get("source") == "simulation"
    if (rec.source != "device" and not virtual) or run.indexed:
        raise ValueError("independent physical assessment requires a device recording")
    if not 0 < tolerance_ms <= 500 / rec.settings.hz:
        raise ValueError("tolerance must be positive and no more than half a frame")
    if (
        sync.get("profile") != rec.profile
        or sync.get("session") != rec.session
        or sync.get("source") != rec.source
        or sync.get("content_sha256") != run.content_sha256
    ):
        raise ValueError("reference does not match exact recording, source or survey")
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
    if any(not isinstance(r, Reference) for r in refs):
        raise ValueError("expected independently timed Reference rows")
    convert, residual, slope = _register(sync["anchors"], frames, tolerance_ms * 1e6)
    stamp = np.array([convert(r.time_ns) for r in refs], dtype=np.int64)
    if np.any(np.diff(stamp) <= 0):
        raise ValueError("reference timestamps must be unique and ordered")
    ambiguous = set()
    indices = _ordered_join([f.t_ns for f in frames], stamp, round(tolerance_ms * 1e6), ambiguous)
    rows = []
    errors, empty, false, present = [], 0, 0, 0
    for slot, (f, idx) in enumerate(zip(frames, indices, strict=True)):
        o = run.observations[f.seq]
        row = dict(seq=f.seq, matched=False, known=False, emitted=o.state == "tracking")
        row["ambiguous_match"] = slot in ambiguous
        if idx is not None:
            r = refs[idx]
            row.update(
                reference_ns=r.time_ns,
                x_m=r.x_m,
                z_m=r.z_m,
                matched=True,
                known=r.present is not None,
                present=r.present,
                dt_ns=int(stamp[idx]) - f.t_ns,
                sigma_m=r.sigma_m,
            )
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
    hits = sum(e <= 0.15 for e in errors)
    return dict(
        scope="simulation with virtual reference instruments"
        if virtual
        else "operator-declared independent reference, host receive time",
        content_sha256=run.content_sha256,
        position_source=a,
        presence_source=b,
        sync_residual_ns=residual,
        clock_scale=slope,
        tolerance_ms=tolerance_ms,
        matched=sum(k is not None for k in indices),
        ambiguous_matches=len(ambiguous),
        scene_slots=len(frames),
        unknown=len(frames) - empty - present,
        present=present,
        empty=empty,
        false_tracks=false,
        false_fraction=false / empty if empty else None,
        localized=hits,
        localization_coverage=hits / present if present else None,
        sensitivity=_sensitivity(rows, hits, present, empty, false),
        p90_error_m=float(np.quantile(errors, 0.9)) if errors else None,
        abstentions=present - len(errors),
        rows=rows,
    )
