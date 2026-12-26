"""Leave-one-column-out checks on positions proposed by a causal tracker."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .model import project
from .recording import digest
from .tracker import METHODS as BASE
from .tracker import Observation
from .tracker import Tracker as BaseTracker

CHECKED = {"consensus": "guarded", "grid-check": "grid", "particle-check": "particle"}
METHODS = (*CHECKED, *BASE)
RULE = Path(__file__).with_name("consensus.json")
# Column j contains zones j, 4+j, 8+j and 12+j.
KEEP = np.array([np.flatnonzero(np.arange(16) % 4 != j) for j in range(4)])


def leave_out(hist, bank, point):
    """A candidate has to survive every allowed single-column deletion.

    Project again *after* omission. Restricting the original projection without
    this step leaks the excluded measurements through the column means.
    """
    cal = bank.cal
    i = int(np.argmin(np.sum((bank.grid - point) ** 2, axis=1)))
    template = bank.templates[i].astype(float).reshape(16, -1)
    a = project(template[KEEP])
    b = project((hist[:, bank.gate :] - cal.background[:, bank.gate :])[KEEP])
    # Normalize each contrast by its propagated diagonal empty-reference variance.
    numerator = (a * b).sum(axis=(1, 2))
    denominator = np.sqrt(((a * cal.noise[:, bank.gate :][KEEP]) ** 2).sum(axis=(1, 2)))
    return numerator / np.maximum(denominator, 1e-9)


@dataclass(frozen=True)
class VerifiedObservation(Observation):
    column_support: float | None = None


class Tracker(BaseTracker):
    """The normal app tracker. Confirmation is a readout; it never feeds the filter."""

    def __init__(self, *args, method="consensus", threshold=None, seed=42, support=None, **kwargs):
        self.variant = method
        self.published = False
        self.support = None
        self.minimum = None
        if method in CHECKED:
            if threshold is None:
                threshold = 0.5
            if support is None:
                support = json.loads(RULE.read_text())["support"][method]
            if not np.isfinite(support):
                raise ValueError("invalid minimum support")
            self.support = float(support)
        elif support is not None:
            raise ValueError("support only applies to column checks")
        super().__init__(
            *args, method=CHECKED.get(method, method), threshold=threshold, seed=seed, **kwargs
        )

    @property
    def policy_id(self):
        return digest([super().policy_id, self.variant, self.support])[:16]

    def update(self, f):
        o = super().update(f)
        self.minimum = None
        if self.support is not None and o.state == "tracking":
            self.minimum = float(leave_out(f.hist, self.bank, [o.x_m, o.z_m]).min())
            if self.minimum < self.support:
                o = replace(
                    o,
                    state="insufficient",
                    reason="column",
                    action="Check for localized clutter or acquire a registered second view.",
                    x_m=None,
                    z_m=None,
                    radius_m=None,
                )
        if o.state == "tracking":
            self.published = True
        elif o.state == "lost" and not self.published:
            # The proposal can have a history even when every output was vetoed.
            o = replace(o, state="insufficient")
        if not self.was_tracking or o.state in ("calibrating", "absent"):
            self.published = False
        return VerifiedObservation(**vars(o), column_support=self.minimum)


def replay(recording, *, method="consensus", threshold=None, seed=42, support=None):
    tracker = Tracker(
        recording.settings,
        recording.geometry,
        method=method,
        threshold=threshold,
        seed=seed,
        support=support,
    )
    return [tracker.update(f) for f in recording.frames]
