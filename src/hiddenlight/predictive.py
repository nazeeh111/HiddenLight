"""Optional sequential confirmation using a predictable template.

The probe point is selected before the current histogram arrives. A finite-
horizon bound requires a conditional noise assumption described in the paper.
No such bound is established for a device or for an estimated background.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .consensus import Tracker, VerifiedObservation, leave_out
from .recording import digest

HORIZON = 10_000
LEVEL = 0.01
SCALE = 1.5
BET = 2.0
BOUNDARY = math.log(HORIZON / LEVEL)
MAX_STEP = 6.0
HEADROOM = 4.0
MAX_JUMP_M = 0.12


@dataclass(frozen=True)
class Prediction(VerifiedObservation):
    probe_x_m: float | None = None
    probe_z_m: float | None = None
    probe_support: float | None = None
    accumulated: float = 0.0


class PredictiveTracker(Tracker):
    """Restrict the default tracker, without changing its proposals.

    The optional log evidence is a model-based score. Never interpret it as a
    probability of occupancy. Restart after a new reference, gap or pose fault.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, method="consensus", **kwargs)
        self.probe = None
        self.accumulated = 0.0
        self.reported = False

    @property
    def policy_id(self):
        return digest(
            [
                super().policy_id,
                "predictive-v1",
                SCALE,
                BET,
                BOUNDARY,
                MAX_STEP,
                HEADROOM,
                MAX_JUMP_M,
            ]
        )[:16]

    def update(self, f):
        # This value is determined by the prefix ending strictly before f.
        point = self.probe
        prior = self.last
        o = super().update(f)
        valid = f.phase == "track" and o.weight is not None and o.score is not None
        if not valid or prior is None or f.t_ns - prior.t_ns > 2.5 * self.settings.dt_ns:
            point = None
        score = None
        if point is not None:
            score = float(leave_out(f.hist, self.bank, point).min())
            delta = min(MAX_STEP, BET * score / SCALE - 0.5 * BET**2)
            self.accumulated = max(0.0, min(BOUNDARY + HEADROOM, self.accumulated + delta))
        else:
            self.accumulated = 0.0
        self.probe = None
        if valid and o.weight >= 0.5:
            self.probe = tuple(map(float, self.bank.grid[int(self.filter.p.argmax())]))
            if point is not None and math.dist(self.probe, point) > MAX_JUMP_M:
                self.accumulated = 0.0
        else:
            self.accumulated = 0.0

        fields = vars(o).copy()
        if o.state == "tracking":
            if (
                self.accumulated >= BOUNDARY
                and point is not None
                and math.dist(point, (o.x_m, o.z_m)) <= MAX_JUMP_M
            ):
                self.reported = True
            else:
                fields.update(
                    state="lost" if self.reported else "insufficient",
                    reason="prediction",
                    x_m=None,
                    z_m=None,
                    radius_m=None,
                    action="Collect more frames to confirm the previous position. Check the background if support stays weak.",
                )
        elif o.state == "lost" and not self.reported:
            fields["state"] = "insufficient"
        if not self.published:
            self.reported = False
        return Prediction(
            **fields,
            probe_x_m=None if point is None else point[0],
            probe_z_m=None if point is None else point[1],
            probe_support=score,
            accumulated=self.accumulated,
        )
