"""Stage-by-stage calibration and acquisition used by the CLI and local app."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from .analysis import Run
from .calibration import quality
from .consensus import Tracker
from .recording import Geometry, Recording, Settings, load
from .sensor import capture

GUIDE = {
    "wall": "Fill the field of view with the flat wall. Measure the mount distance.",
    "empty": "Keep the mount fixed. Remove the target and independently confirm absence.",
    "track": "Start the independent log and sync pulses. Then run the scene.",
}


@dataclass
class Instrument:
    port: str
    session: str
    directory: Path
    settings: Settings = field(default_factory=Settings)
    geometry: Geometry = field(default_factory=Geometry)
    previous: Recording | None = None

    def __post_init__(self):
        import re

        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", self.session):
            raise ValueError("use a short pseudonymous device session name")
        self.directory = Path(self.directory)
        if self.previous:
            self.previous.require(self.settings, self.geometry)
            if self.previous.origin.startswith("Incomplete"):
                raise ValueError("Inspect the incomplete file and start a new session")
            if self.previous.frames[-1].phase == "wall":
                last = [f for f in reversed(self.previous.frames)]
                end = next((i for i, f in enumerate(last) if f.phase != "wall"), len(last))
                if end < 8 or any(quality(f, self.settings) for f in last[:end]):
                    raise ValueError("Bad wall reference. Start a new session")
            if self.previous.source != "device" or self.previous.session != self.session:
                raise ValueError("use the original device session")

    def take(self, phase, slots, callback=None):
        """Capture once and verify the new snapshot before updating in-memory state."""
        if phase not in GUIDE or type(slots) is not int or not 1 <= slots <= 3000:
            raise ValueError("choose a stage and 1 to 3000 slots")
        if phase != "track" and slots < 8:
            raise ValueError("references require at least eight frames")
        self.directory.mkdir(parents=True, exist_ok=True)
        done = len(self.previous.frames) if self.previous else 0
        path = self.directory / f"{self.session}-{done:05d}-{phase}.hlz"
        partial = self.directory / f"{self.session}-{done:05d}-{phase}.incomplete.hlz"
        if partial.exists():
            raise FileExistsError(f"Inspect {partial.name} and use a new session for a retake")
        if path.exists():
            raise FileExistsError(f"{path.name} already exists. Verify and resume that snapshot.")
        tracker = Tracker(self.settings, self.geometry)
        observations = []
        if self.previous:
            for f in self.previous.frames:
                observations.append(tracker.update(f))
        if phase == "track":
            tracker.finish_calibration()

        received = []

        def consume(frame):
            received.append(frame)
            obs = tracker.update(frame)
            observations.append(obs)
            if callback:
                callback(frame, obs)

        def persist(rec, target):
            rec.save(target)
            saved = load(target)
            if saved.dumps() != rec.dumps():
                raise OSError(f"Check {target.name} before retrying")
            return saved

        try:
            rec = capture(
                self.port,
                phase,
                slots,
                self.session,
                self.settings,
                self.geometry,
                self.previous,
                consume,
            )
        except (Exception, KeyboardInterrupt) as exc:
            if not received:
                raise
            old = self.previous.frames if self.previous else ()
            prefix = Recording(
                self.session,
                "device",
                self.settings,
                self.geometry,
                old + tuple(received),
                "host-monotonic",
                f"Incomplete {phase} acquisition, {len(received)} of {slots} new slots",
            )
            persist(prefix, partial)
            raise RuntimeError(
                f"Interrupted. Verified {len(received)} new slots in {partial.name}. Inspect before starting a new session."
            ) from exc
        incomplete = (
            len(rec.frames) != done + slots
            or not any(f.hist is not None for f in rec.frames[done:])
            or (phase != "track" and any(quality(f, self.settings) for f in rec.frames[done:]))
        )
        if incomplete:
            persist(replace(rec, origin=f"Incomplete {phase} acquisition"), partial)
            raise RuntimeError(
                f"Incomplete stage saved to {partial.name}. Check the board and use a new session."
            )
        saved = persist(rec, path)
        self.previous = saved
        if phase == "empty":
            try:
                tracker.finish_calibration()
            except ValueError as exc:
                raise ValueError(
                    f"{path.name} saved. {exc}. Restart with a wall reference."
                ) from exc
        return path, Run(
            saved,
            tuple(observations),
            tuple(tracker.history),
            tracker.variant,
            dict(
                id=tracker.policy_id,
                threshold=tracker.threshold,
                support=tracker.support,
                seed=tracker.seed,
                mode="causal capture",
                version="0.1.0",
            ),
        )
