"""Versioned, non-executable recordings. Truth always travels separately."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import zlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

SCHEMA = "hiddenlight/1"
SPEED = 299_792_458.0
MAX_BYTES = 80 << 20
MAX_FRAMES = 10_000
PHASES = {"wall", "empty", "track"}
SOURCES = {"simulation", "device", "upstream-processed", "serial-fixture"}
ISSUES = {"gap", "saturation", "movement", "corrupt", "timeout"}


def canonical(data) -> bytes:
    return json.dumps(data, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()


def digest(data) -> str:
    return hashlib.sha256(canonical(data)).hexdigest()


def _number(x, low, high):
    return type(x) in (int, float) and math.isfinite(x) and low <= x <= high


@dataclass(frozen=True)
class Settings:
    """Requested profile. A UI change cannot relabel a recording."""

    sensor: str = "VL53L8CH"
    firmware: str = "consumer-nlos@15314de"
    zones: int = 16
    bins: int = 48
    wall_start: int = 1
    start: int = 12
    bin_ps: float = 250.0
    hz: int = 25
    integration_ms: int = 10
    subsample: int = 1
    mode: str = "continuous"
    unit: str = "CNH_x1000"
    clip: int = 2_147_483_647

    def __post_init__(self):
        expected = (
            self.zones,
            self.bins,
            self.wall_start,
            self.start,
            self.hz,
            self.integration_ms,
            self.subsample,
            self.clip,
        )
        if not all(type(x) is int for x in expected):
            raise ValueError("integer acquisition parameters required")
        if self.zones != 16 or self.bins not in (48, 128) or not 1 <= self.hz <= 30:
            raise ValueError("unsupported sensor shape or rate")
        if not (
            0 <= self.start <= 80
            and 0 <= self.wall_start <= 80
            and 1 <= self.integration_ms <= 1000
            and 1 <= self.subsample <= 8
            and 1 <= self.clip <= 2**31 - 1
            and _number(self.bin_ps, 25, 2000)
        ):
            raise ValueError("invalid acquisition parameters")
        if not all(
            isinstance(x, str) and 0 < len(x) < 100
            for x in (self.sensor, self.unit, self.firmware, self.mode)
        ):
            raise ValueError("invalid acquisition identifiers")

    @property
    def bin_m(self):
        return SPEED * self.bin_ps * self.subsample * 1e-12 / 2

    @property
    def dt_ns(self):
        return round(1e9 / self.hz)


@dataclass(frozen=True)
class Geometry:
    """Metres in the relay-wall frame. A single, surveyed target height."""

    wall_m: float = 0.78
    fov_deg: float = 45.0
    screen_x: float = 0.27
    screen_z: float = 0.54
    height_m: float = 0.0
    x_min: float = 0.42
    x_max: float = 1.02
    z_min: float = 0.48
    z_max: float = 1.08

    def __post_init__(self):
        if not all(_number(x, -10, 10) for k, x in asdict(self).items() if k != "fov_deg"):
            raise ValueError("invalid survey")
        if not (
            _number(self.fov_deg, 10, 100)
            and 0.3 <= self.wall_m <= 2.5
            and 0.01 <= self.screen_x < self.x_min < self.x_max
            and 0.01 <= self.screen_z < self.wall_m
            and 0.05 <= self.z_min < self.z_max
        ):
            raise ValueError("check wall, screen and search region in metres")

    def spots(self):
        # Facing the relay plane. Register the shield orientation during commissioning.
        d = np.tan(np.radians((np.arange(4) - 1.5) * self.fov_deg / 4)) * self.wall_m
        x, y = np.meshgrid(-d, d)
        return np.column_stack((x.ravel(), y.ravel(), np.zeros(16)))

    def grid(self):
        x, z = np.meshgrid(
            np.linspace(self.x_min, self.x_max, 25), np.linspace(self.z_min, self.z_max, 25)
        )
        return np.column_stack((x.ravel(), z.ravel()))


@dataclass(frozen=True)
class Frame:
    seq: int
    t_ns: int
    phase: str
    hist: np.ndarray | None
    distance_mm: np.ndarray | None = None
    ambient: np.ndarray | None = None
    issue: str | None = None
    spots_m: np.ndarray | None = None

    def payload(self):
        obj = dict(seq=self.seq, t_ns=self.t_ns, phase=self.phase, issue=self.issue)
        for k in ("hist", "distance_mm", "ambient", "spots_m"):
            a = getattr(self, k)
            if a is not None:
                obj[k] = a.tolist()
        return obj

    def validate(self, settings: Settings, processed=False):
        if self.phase not in PHASES or self.issue not in ISSUES | {None}:
            raise ValueError("invalid frame phase or issue")
        if not all(type(x) is int and 0 <= x < 2**63 for x in (self.seq, self.t_ns)):
            raise ValueError("invalid sequence or timestamp")
        if self.hist is None:
            if self.issue not in ("gap", "timeout", "corrupt"):
                raise ValueError("only explicit missing frames may omit histograms")
            if any(x is not None for x in (self.ambient, self.distance_mm, self.spots_m)):
                raise ValueError("unexpected data on missing frame")
            return
        for k, shape in (
            ("hist", (settings.zones, settings.bins)),
            ("distance_mm", (16,)),
            ("ambient", (16,)),
            ("spots_m", (16, 3)),
        ):
            a = getattr(self, k)
            if a is None:
                if (processed and k == "spots_m") or (
                    not processed and k in ("distance_mm", "ambient")
                ):
                    raise ValueError(f"missing {k}")
                continue
            if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype.kind not in "iuf":
                raise ValueError(f"wrong {k} shape or dtype")
            if not np.isfinite(a).all() or np.any(a > 2**31 - 1) or np.any(a < -(2**31)):
                raise ValueError(f"invalid {k} value")
            if not processed and (k == "spots_m" or a.dtype.kind == "f"):
                raise ValueError("expected signed integer wire data")
            a.flags.writeable = False
        if processed and self.phase != "track":
            raise ValueError("processed upstream inputs have no reference frames")


@dataclass(frozen=True)
class Recording:
    session: str
    source: str
    settings: Settings
    geometry: Geometry
    frames: tuple[Frame, ...]
    clock: str = "simulated"
    origin: str = ""

    def __post_init__(self):
        if not isinstance(self.session, str) or not re.fullmatch(
            r"[a-zA-Z0-9_.-]{1,90}", self.session
        ):
            raise ValueError("use a short pseudonymous session ID")
        if self.source not in SOURCES or not isinstance(self.origin, str) or len(self.origin) > 240:
            raise ValueError("invalid provenance")
        processed = self.source == "upstream-processed"
        if processed != (self.settings.bins == 128):
            raise ValueError("source incompatible with histogram format")
        clocks = {
            "simulation": "simulated",
            "device": "host-monotonic",
            "serial-fixture": "host-monotonic",
            "upstream-processed": "index-only",
        }
        if self.clock != clocks[self.source]:
            raise ValueError("clock incompatible with source")
        if not 1 <= len(self.frames) <= MAX_FRAMES:
            raise ValueError("empty or oversized recording")
        prior = -1
        for i, f in enumerate(self.frames):
            if f.seq != i or f.t_ns <= prior:
                raise ValueError("expected consecutive slots and increasing timestamps")
            f.validate(self.settings, processed)
            prior = f.t_ns

    @property
    def profile(self):
        return digest(dict(settings=asdict(self.settings), geometry=asdict(self.geometry)))

    def require(self, settings: Settings, geometry: Geometry | None = None):
        if self.settings != settings or (geometry is not None and self.geometry != geometry):
            raise ValueError("Sensing change requires a matching recording or new acquisition.")
        return self

    def header(self):
        return dict(
            schema=SCHEMA,
            session=self.session,
            source=self.source,
            clock=self.clock,
            origin=self.origin,
            settings=asdict(self.settings),
            geometry=asdict(self.geometry),
            profile=self.profile,
            slots=len(self.frames),
        )

    def prefix(self, count):
        return replace(self, frames=self.frames[:count])

    def dumps(self):
        lines = [canonical(self.header()), *(canonical(f.payload()) for f in self.frames)]
        body = b"\n".join(lines) + b"\n"
        if len(body) > MAX_BYTES:
            raise ValueError("split long acquisitions before exporting")
        return gzip.compress(body + hashlib.sha256(body).hexdigest().encode(), mtime=0)

    def save(self, path):
        # Exclusive creation. An interrupted capture is evidence, never overwritten.
        blob = self.dumps()
        with Path(path).open("xb") as dest:
            dest.write(blob)
            dest.flush()
            os.fsync(dest.fileno())
        return Path(path)


def loads(blob: bytes):
    from io import BytesIO

    try:
        if len(blob) > MAX_BYTES:
            raise ValueError("recording too large")
        with gzip.GzipFile(fileobj=BytesIO(blob)) as f:
            raw = f.read(MAX_BYTES + 65)
        body, checksum = raw[:-64], raw[-64:]
        if len(body) > MAX_BYTES or hashlib.sha256(body).hexdigest().encode() != checksum:
            raise ValueError("recording is incomplete or checksum failed")
        lines = body.splitlines()
        header = json.loads(lines[0])
        if (
            header.pop("schema") != SCHEMA
            or header.pop("slots") != len(lines) - 1
            or not 1 <= len(lines) - 1 <= MAX_FRAMES
        ):
            raise ValueError("schema or slot count mismatch")
        profile = header.pop("profile")
        header["geometry"] = Geometry(**header["geometry"])
        header["settings"] = Settings(**header["settings"])
        frames = []
        for line in lines[1:]:
            row = json.loads(line)
            for k in ("hist", "distance_mm", "ambient", "spots_m"):
                if k in row:
                    row[k] = np.asarray(row[k])
            row.setdefault("hist", None)
            frames.append(Frame(**row))
        rec = Recording(**header, frames=tuple(frames))
        if rec.profile != profile:
            raise ValueError("acquisition profile mismatch")
        return rec
    except (
        OSError,
        EOFError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
        zlib.error,
    ) as exc:
        raise ValueError("invalid HiddenLight recording") from exc


def load(path):
    with Path(path).open("rb") as f:
        return loads(f.read(MAX_BYTES + 1))


def demo(name="stop"):
    if name not in ("stop", "empty", "faults", "ambiguous"):
        raise ValueError("unknown demo")
    return load(Path(__file__).with_name("examples") / (name + ".hlz"))
