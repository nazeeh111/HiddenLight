"""Predefined simulation design. Different latent parameters across splits."""

from dataclasses import asdict, dataclass

from hiddenlight.simulate import simulate

LIMITS = {
    "false_fraction": 0.01,
    "error_m": 0.15,
    "p90_error_m": 0.15,
    "deadline_ms": 40,
    "cpu_threads": 1,
    "candidates": 625,
    "slots": 242,
    "reference_per_stage": 24,
}
DRIFTS = ("quiet", "ramp", "step", "sweep", "local")
THRESHOLDS = (0.5, 0.9, 0.99, 0.9999)
UPSTREAM_GATES = (0.0, 0.35, 0.5, 0.65, 0.8, 0.9, 0.98)
# A block denotes one synthetic survey, object and session with paired takes.
PILOT = [(1, 1, 1001), (2, 2, 1002)]
TEST = [
    (11, 11, 2011),
    (11, 12, 2012),
    (12, 12, 2021),
    (12, 13, 2022),
    (13, 13, 2031),
    (13, 14, 2032),
    (14, 14, 2041),
    (14, 11, 2042),
]


@dataclass(frozen=True)
class Trial:
    split: str
    room: int
    obj: int
    session: int
    case: str
    drift: str
    seed: int

    @property
    def key(self):
        return f"{self.split}-{self.session}-{self.drift}-{self.case}"

    def inputs(self):
        return simulate(self.case, self.seed, room=self.room, obj=self.obj, drift=self.drift)


def trials(split):
    if split not in ("pilot", "test"):
        raise ValueError("specify pilot or test")
    for axis in range(3):
        if set(x[axis] for x in TEST) & set(x[axis] for x in PILOT):
            raise ValueError("split leakage")
    for room, obj, session in PILOT if split == "pilot" else TEST:
        for i, drift in enumerate(DRIFTS):
            for case in ("stop", "empty"):
                yield Trial(split, room, obj, session, case, drift, session * 100 + i)


def design():
    return dict(
        limits=LIMITS,
        gates=THRESHOLDS,
        upstream_gates=UPSTREAM_GATES,
        trials=[asdict(t) for split in ("pilot", "test") for t in trials(split)],
    )
