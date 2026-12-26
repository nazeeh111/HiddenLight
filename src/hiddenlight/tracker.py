"""Streaming tracker. No future frame, truth, event schedule or scenario name."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .calibration import calibrate, nominal, quality
from .model import Bank, Bernoulli
from .recording import Frame, Geometry, Settings, digest

METHODS = ("guarded", "grid", "particle", "ema", "gated-ema", "fixed", "nominal", "nominal-fixed")


@lru_cache
def thresholds():
    return json.loads(Path(__file__).with_name("thresholds.json").read_text())["thresholds"]


@dataclass(frozen=True)
class Observation:
    seq: int
    t_ns: int
    epoch: int
    calibration: str | None
    state: str
    reason: str
    action: str
    x_m: float | None = None
    z_m: float | None = None
    radius_m: float | None = None
    weight: float | None = None
    score: float | None = None

    def row(self):
        return asdict(self)


class Tracker:
    def __init__(
        self, settings=Settings(), geometry=Geometry(), *, method="guarded", threshold=None, seed=42
    ):
        if method not in METHODS:
            raise ValueError("unknown tracker")
        if settings.bins != 48:
            raise ValueError("processed inputs lack calibration. Use the upstream replay path")
        self.settings, self.geometry = settings, geometry
        self.method, self.seed = method, seed
        self.threshold = thresholds()[method] if threshold is None else float(threshold)
        if not 0 <= self.threshold <= 1:
            raise ValueError("weight threshold outside [0,1]")
        self.history = []
        self.epoch = 0
        self.last = None
        self.wall, self.empty = [], []
        self.bank = self.filter = None
        self.invalid = None
        self._clear()

    def _clear(self):
        self.witness = deque(maxlen=24)
        self.locked = False
        self.weak = 0
        self.was_tracking = False
        self.last_positive_ns = None
        self.quiet = 0
        self.disrupted = 0

    @property
    def policy_id(self):
        return digest(["v1", self.method, self.threshold, self.seed])[:16]

    def _obs(self, f, state, reason, action, point=None, radius=None, weight=None, score=None):
        xy = (None, None) if point is None else tuple(map(float, point))
        cid = self.bank.cal.id if self.bank is not None else None
        return Observation(
            f.seq, f.t_ns, self.epoch, cid, state, reason, action, *xy, radius, weight, score
        )

    def _reference(self, f, previous):
        if f.phase == "wall":
            if previous != "wall":
                self.wall, self.empty = [], []
                self.bank = self.filter = self.invalid = None
                self._clear()
                self.epoch += 1
            self.wall.append(f)
            return self._obs(
                f, "calibrating", "wall", "Keep the wall in view. Then clear the scene."
            )
        if previous not in ("wall", "empty") or self.bank is not None:
            self.invalid = "Begin with a new wall reference."
        self.empty.append(f)
        return self._obs(f, "calibrating", "empty", "Keep the search area empty and mount fixed.")

    def finish_calibration(self):
        """Fit at the reference boundary. Can be called before the first scene frame."""
        if self.invalid:
            raise ValueError(self.invalid)
        if self.bank is not None:
            return self.bank.cal
        cal = calibrate(self.wall, self.empty, self.settings, self.geometry)
        if self.method in ("nominal", "nominal-fixed"):
            cal = nominal(cal)
        self.bank = Bank(
            self.geometry,
            self.settings,
            cal,
            self.method in ("guarded", "grid", "particle", "nominal"),
        )
        self.filter = Bernoulli(self.bank.grid, self.method == "particle", self.seed)
        self.history.append(cal)
        return cal

    def _fault(self, f, reason):
        self.disrupted += 1
        self.witness.clear()
        self.quiet = 0
        state = "lost" if self.was_tracking else "insufficient"
        if reason == "movement":
            self.invalid = "Mount moved. Repeat wall and empty references."
        elif self.disrupted >= 10:
            self.locked = self.was_tracking = False
            if self.bank:
                self.filter = Bernoulli(self.bank.grid, self.method == "particle", self.seed)
        hint = (
            "Check exposure and collect another frame."
            if reason == "saturation"
            else "Wait for a complete frame. Check the connection if this persists."
        )
        return self._obs(f, state, reason, self.invalid or hint)

    def update(self, f: Frame):
        """Consume one ordered sample or explicit gap. Return a decision for every slot."""
        f.validate(self.settings)
        if f.seq != (self.last.seq + 1 if self.last else 0) or (
            self.last and f.t_ns <= self.last.t_ns
        ):
            raise ValueError("out-of-order frame. Represent missing slots explicitly")
        previous = self.last.phase if self.last else None
        elapsed = f.t_ns - self.last.t_ns if self.last else 0
        self.last = f
        if f.phase != "track":
            return self._reference(f, previous)
        if self.bank is None and not self.invalid:
            try:
                self.finish_calibration()
            except ValueError as exc:
                self.invalid = str(exc)
        if self.invalid:
            return self._obs(f, "insufficient", "recalibrate", self.invalid)
        issue = quality(f, self.settings)
        if issue:
            return self._fault(f, issue)
        if previous == "track" and elapsed > 2.5 * self.settings.dt_ns:
            self._clear()
            self.filter = Bernoulli(self.bank.grid, self.method == "particle", self.seed)
        h = f.hist
        cal = self.bank.cal
        wall_shift = np.median(np.abs(h.argmax(1) - cal.wall_bins))
        range_shift = np.median(np.abs(f.distance_mm.astype(float) - cal.ranges_mm))
        if wall_shift > 1.75 or range_shift > 42:
            return self._fault(f, "movement")
        self.disrupted = 0
        scores = self.bank.scores(h)
        point, radius, support = self.filter.step(scores)
        q = self.filter.q
        if self.method == "ema" or (self.method == "gated-ema" and q < 0.18):
            self.bank.adapt(h)
        peak = float(scores.max())
        stats = dict(weight=q, score=peak)
        supported = q >= self.threshold and radius <= 0.18 and support >= 2.0
        if supported:
            self.quiet = self.weak = 0
            if (
                self.last_positive_ns is not None
                and f.t_ns - self.last_positive_ns > 12 * self.settings.dt_ns
            ):
                self.locked = False
                self.witness.clear()
            self.last_positive_ns = f.t_ns
            self.witness.append((f.seq, point))
            # Require a coherent displacement, not just a stationary excess.
            if not self.locked and len(self.witness) >= 8:
                first, last = list(self.witness)[:4], list(self.witness)[-4:]
                a = np.array([p for _, p in first])
                b = np.array([p for _, p in last])
                jump = np.linalg.norm(a.mean(0) - b.mean(0))
                scatter = np.sqrt(a.var(0).sum() + b.var(0).sum())
                span = last[-1][0] - first[0][0]
                self.locked = bool(
                    span <= 32
                    and 0.09 <= jump <= 0.03 * span
                    and scatter < 0.069
                    and jump > 2.25 * scatter
                )
            if self.method in ("guarded", "fixed", "nominal", "nominal-fixed") and not self.locked:
                return self._obs(
                    f,
                    "insufficient",
                    "unwitnessed",
                    "Move the test object across the view or verify a new empty scene.",
                    **stats,
                )
            self.was_tracking = True
            return self._obs(
                f, "tracking", "supported", "Continue observing.", point, radius, **stats
            )
        self.weak += 1
        self.quiet = self.quiet + 1 if q < 0.2 and peak < 4.0 else 0
        if self.quiet >= 3:
            self.was_tracking = self.locked = False
            self.witness.clear()
            return self._obs(
                f, "absent", "quiet", "No supported return above the sensitivity limit.", **stats
            )
        if self.weak > 12:
            self.was_tracking = self.locked = False
            self.witness.clear()
        return self._obs(
            f,
            "lost" if self.was_tracking else "insufficient",
            "diffuse" if radius > 0.18 and q >= self.threshold else "weak",
            "Take another observation. If ambiguous, verify the empty reference.",
            **stats,
        )


def replay(recording, *, method="guarded", threshold=None, seed=42):
    tracker = Tracker(
        recording.settings, recording.geometry, method=method, threshold=threshold, seed=seed
    )
    return [tracker.update(f) for f in recording.frames]
