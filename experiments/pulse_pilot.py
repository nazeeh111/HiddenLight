"""Reviewable detector pilot. Use direct correlations, independent of native optimizations.

Each scalar peak at sequence i uses the preceding samples ending at i-1.
We considered the two transforms, both references, and the decision grid
below during development. This archive records that exploratory comparison.
"""

from __future__ import annotations

import numpy as np

from hiddenlight import calibrate

from . import families, pulse

BLOCKS = tuple(range(896, 904))
CUTS = (5, 6, 7, 8, 9)
MARGINS = (None, 0, 1, 2)


def traces(rec, basis):
    refs = rec.frames[:48]
    cal = calibrate(refs[:24], refs[24:], rec.settings, rec.geometry)
    scale = cal.noise[:, families.GATE :]
    templates = families.templates(rec.geometry, rec.settings, cal)
    source = pulse.pulse_bank()
    bank = np.concatenate([source[:, 0] + 0.5 * source[:, 2], templates.reshape(624, 16, 26)])
    # Never include the last scene exposure. All windows end before the slot to score.
    raw = (
        np.stack([f.hist[:, families.GATE :] for f in rec.frames[36:-1]])
        - cal.background[:, families.GATE :]
    )
    curves = {}
    for key in ("raw", "projected"):

        def transform(x, key=key):
            v = families._rows(x).reshape(len(x), -1)
            if key == "projected":
                v = v - (v @ basis.T) @ basis
            return v / scale.ravel()

        values = transform(raw) @ pulse.normalize(transform(bank)).T
        windows = np.lib.stride_tricks.sliding_window_view(values, 12, axis=0)
        last = windows[:, :, -4:].mean(axis=2)
        older = windows[:, :, :8].mean(axis=2)
        for name, stats in [
            ("level", last / np.sqrt(1 / 4 + 1 / 24)),
            ("contrast", (last - older) / np.sqrt(1 / 4 + 1 / 8)),
        ]:
            field = key + "-" + name
            curves[field] = [
                [int(j), float(local), float(other)]
                for j, local, other in zip(
                    stats[:, :51].argmax(1), stats[:, :51].max(1), stats[:, 51:].max(1), strict=True
                )
            ]
    return curves


def choices(curve, cut, margin):
    index = first = -1
    peak = 0.0
    for seq, (j, score, panel) in enumerate(curve, 48):
        if (
            (first < 0 or seq < first + 4)
            and score >= cut
            and score > peak
            and (margin is None or score >= panel + margin)
        ):
            if first < 0:
                first = seq
            index, peak = j, score
        yield [index, first, peak]


def grid(rows):
    """Evaluate selection, separate from the positional accuracy of the tracker."""
    table = []
    for field in ("raw-contrast", "raw-level", "projected-contrast", "projected-level"):
        for cut in CUTS:
            for margin in MARGINS:
                early = lamp = missed = wrong = 0
                delays = []
                for r in rows:
                    i, first, _ = list(choices(r["pilot"][field], cut, margin))[-1]
                    event = r["event"]
                    if not event["pulse"]:
                        lamp += int(first >= 0)
                    elif first < 0:
                        missed += 1
                    elif first - 48 <= event["onset"]:
                        early += 1
                    else:
                        column, j = divmod(i, 17)
                        if column != event["column"] or abs(39 + j - event["centre"]) > 1.5:
                            wrong += 1
                        else:
                            delays.append(first - 48 - event["onset"])
                table.append(
                    dict(
                        field=field,
                        cut=cut,
                        margin=margin,
                        early=early,
                        lamp=lamp,
                        missed=missed,
                        wrong=wrong,
                        localized=len(delays),
                        delay_sum=sum(delays),
                    )
                )
    return table


def verify(rows):
    """Reconstruct the three decision traces including first activation and peak."""
    for r in rows:
        for method in pulse.OPTIONS[2:]:
            curve = r["pilot"]["raw-level" if method == "level-check" else "raw-contrast"]
            margin = None if method == "contrast" else 0
            expected = choices(curve, pulse.THRESHOLD, margin)
            for actual, target in zip(r["data"][method]["selections"], expected, strict=True):
                if actual[:2] != target[:2] or abs(actual[2] - target[2]) > 1e-4:
                    raise ValueError("direct and optimized detector disagree")
    fits = grid(rows)
    eligible = [
        v
        for v in fits
        if v["field"] == "raw-contrast"
        and v["margin"] is not None
        and v["early"] == v["lamp"] == v["wrong"] == 0
    ]
    winner = min(eligible, key=lambda v: (-v["localized"], v["delay_sum"], v["cut"], v["margin"]))
    if (winner["cut"], winner["margin"]) != (pulse.THRESHOLD, 0):
        raise ValueError("threshold or margin differs from the development pilot")
    return dict(choices=fits, selected=winner)
