"""Fit an empty-scene noise floor and per-zone delay origin on a fixed rig."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .recording import Frame, Geometry, Settings, digest

MIN_REFERENCE = 8


def quality(frame: Frame, settings: Settings):
    if frame.issue:
        return frame.issue
    h = frame.hist
    if np.max(h) >= settings.clip or np.min(h) <= -(settings.clip + 1):
        return "saturation"
    if np.ptp(h.astype(float), axis=-1).max() == 0:
        return "flat"
    return None


def centroid(hist):
    """Sub-bin timing from three samples around a direct peak."""
    x = hist.astype(float)
    peak = x.argmax(1)
    zone = np.arange(len(x))
    left = x[zone, np.maximum(0, peak - 1)]
    c = x[zone, peak]
    r = x[zone, np.minimum(x.shape[1] - 1, peak + 1)]
    return peak + np.clip(0.5 * (r - left) / np.maximum(2 * c - left - r, 1e-6), -0.5, 0.5)


@dataclass(frozen=True)
class Calibration:
    id: str
    wall_slots: tuple[int, ...]
    empty_slots: tuple[int, ...]
    wall_bins: np.ndarray
    ranges_mm: np.ndarray
    background: np.ndarray
    noise: np.ndarray
    spots: np.ndarray
    rms_mm: float
    seconds: float
    elapsed_s: float

    def summary(self):
        return dict(
            id=self.id,
            wall_slots=self.wall_slots,
            empty_slots=self.empty_slots,
            wall_bins=self.wall_bins.tolist(),
            ranges_mm=self.ranges_mm.tolist(),
            spots_m=self.spots.tolist(),
            rms_mm=self.rms_mm,
            seconds=self.seconds,
            elapsed_s=self.elapsed_s,
        )


def calibrate(wall, empty, settings: Settings, geometry: Geometry):
    """Fit from explicitly designated references. No science frames allowed."""
    for items, phase in ((wall, "wall"), (empty, "empty")):
        if len(items) < MIN_REFERENCE:
            raise ValueError(f"Need at least {MIN_REFERENCE} valid {phase} frames")
        for frame in items:
            frame.validate(settings)
            if frame.phase != phase or quality(frame, settings):
                raise ValueError(f"Retake the {phase} reference without missing or clipped frames")
    both = [*wall, *empty]
    if any(a.seq >= b.seq or a.t_ns >= b.t_ns for a, b in zip(both, both[1:], strict=False)):
        raise ValueError("References must be in acquisition order")
    h = np.mean([f.hist for f in wall], axis=0)
    if np.any(
        np.ptp(h, axis=1)
        < 4 * np.maximum(1, np.median(np.abs(h - np.median(h, axis=1)[:, None]), axis=1))
    ):
        raise ValueError("Weak wall return. Fill the view with the relay wall")
    peaks = centroid(h)
    if np.min(peaks) < 2 or np.max(peaks) > settings.bins - 3:
        raise ValueError("Direct peak outside calibration window")
    w_bins = peaks + (settings.wall_start - settings.start) / settings.subsample
    if w_bins.min() < 2 or w_bins.max() > settings.bins - 18:
        raise ValueError("Keep the wall peak and delayed returns inside the tracking window")
    e = np.stack([f.hist for f in empty]).astype(float)
    b = e.mean(axis=0)
    if np.max(np.abs(centroid(b) - w_bins)) > 1.25:
        raise ValueError("Wall timing changed. Check the bin window and remount")
    ranges = np.median([f.distance_mm for f in wall], axis=0)
    spots = geometry.spots()
    expected = np.sqrt(geometry.wall_m**2 + (spots[:, :2] ** 2).sum(axis=1)) * 1000
    rms = float(np.sqrt(np.mean((ranges - expected) ** 2)))
    if rms > 60 or (ranges <= 0).any():
        raise ValueError(
            "Wall ranges disagree with the survey. Check mount, distance and field of view"
        )
    if np.median(np.abs(np.median([f.distance_mm for f in empty], axis=0) - ranges)) > 35:
        raise ValueError("Wall changed during the empty reference")
    # Pool variance across the delayed window to stabilize short references.
    sd = e.std(axis=0, ddof=1)
    floor = float(np.median(sd[:, -20:]))
    if floor <= 0:
        raise ValueError("Frozen or quantized empty reference. Check histogram output")
    noise = np.sqrt(0.35 * sd**2 + 0.65 * floor**2) * np.sqrt(1 + 1 / len(empty))
    cid = digest([vars(settings), vars(geometry), [f.payload() for f in both]])[:16]
    wall_slots = tuple(f.seq for f in wall)
    empty_slots = tuple(f.seq for f in empty)
    seconds = sum(
        (items[-1].t_ns - items[0].t_ns) * 1e-9 + 1 / settings.hz for items in (wall, empty)
    )
    return Calibration(
        cid,
        wall_slots,
        empty_slots,
        w_bins,
        ranges,
        b,
        noise,
        spots,
        rms,
        seconds,
        (empty[-1].t_ns - wall[0].t_ns) * 1e-9 + 1 / settings.hz,
    )


def nominal(calibration):
    """Calibration ablation. Keep the same input budget and replace timing by one delay."""
    return replace(calibration, wall_bins=np.full(16, np.round(calibration.wall_bins.mean())))
