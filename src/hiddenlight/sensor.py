"""Explicit, bounded acquisition from the upstream VL53L8CH UART protocol.

The firmware exposes signed compact normalized histograms (CNH x 1000) and
host receive times. No photon timestamps, device counter or optical clip bit.
"""

from __future__ import annotations

import struct
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .calibration import MIN_REFERENCE, quality
from .recording import MAX_FRAMES, Frame, Geometry, Recording, Settings, load

ACK = b"Sensor configuration applied and ranging started."
APPLY = b"Applying sensor configuration..."
BAUD = 2_250_000
ST_VID = 0x0483


def ports():
    """Enumerate only. This does not open a port or identify the attached shield."""
    try:
        from serial.tools.list_ports import comports
    except ImportError as exc:
        raise RuntimeError("Install hiddenlight[sensor] for USB access") from exc
    return [p.device for p in comports() if p.vid == ST_VID]


def packet(settings: Settings, phase: str):
    if (
        settings != replace(Settings(), start=settings.start, hz=settings.hz)
        or not 1 <= settings.hz <= 25
        or phase not in {"wall", "empty", "track"}
    ):
        raise ValueError("unsupported VL53L8CH profile")
    start = settings.wall_start if phase == "wall" else settings.start
    return struct.pack(
        "<13H", 16, 1, settings.hz, settings.integration_ms, start, 48, 1, 0, 0, 1, 1, 4, 4
    )


class BufferedLines:
    """Read available UART bytes together and keep incomplete rows bounded.

    pySerial's default line reader can dispatch a read for every digit. Never
    treat a suffix following a timeout or oversized row as a fresh marker.
    """

    def __init__(self, conn):
        self.conn = conn
        self.buffer = bytearray()
        self.discard = False

    def reset_input_buffer(self):
        self.buffer.clear()
        self.discard = False
        self.conn.reset_input_buffer()

    def write(self, payload):
        return self.conn.write(payload)

    def readline(self, limit):
        while True:
            pos = self.buffer.find(b"\n", 0, limit)
            if pos >= 0:
                line = bytes(self.buffer[: pos + 1])
                del self.buffer[: pos + 1]
                if self.discard:
                    self.discard = False
                    return b"\x00"
                return line
            if len(self.buffer) >= limit:
                del self.buffer[:limit]
                self.discard = True
                return b"\x00"
            data = self.conn.read(min(4096, max(1, self.conn.in_waiting)))
            if not data:
                if self.buffer:
                    self.buffer.clear()
                    self.discard = True
                    return b"\x00"
                return b""
            self.buffer.extend(data)


def _line(conn, deadline, *, configuring=False):
    while time.monotonic() < deadline:
        line = conn.readline(2048)
        if line:
            if len(line) == 2048 or not line.endswith(b"\n"):
                return b""
            line = line.strip()
            if line.lower().startswith(
                (b"error", b"vl53lmz not detected", b"vl53lmz uld loading failed")
            ):
                raise RuntimeError("Sensor or firmware rejected the configuration")
            if not configuring and (line in (APPLY, ACK) or line.startswith(b"Resolution:")):
                raise RuntimeError("Sensor restarted or changed configuration during capture")
            return line
    raise TimeoutError("No complete histogram response before timeout")


def configure(conn, settings: Settings, phase: str):
    payload = packet(settings, phase)
    conn.reset_input_buffer()
    conn._pending_marker = False
    if conn.write(payload) != len(payload):
        raise RuntimeError("Incomplete UART configuration")
    deadline = time.monotonic() + 8
    applied = matched = False
    while True:
        try:
            raw = _line(conn, deadline, configuring=True)
        except TimeoutError as exc:
            raise TimeoutError("No acknowledged 16-zone configuration before timeout") from exc
        if raw == APPLY:
            applied = True
            matched = False
        if applied and raw.startswith(b"Resolution:"):
            matched = raw == b"Resolution: 16"
        if applied and raw == ACK:
            # The board initially applies a 64-zone default before our command.
            if matched:
                return
            applied = False


def read_wire(conn, timeout=2.0):
    """Return exactly one frame or a corrupt slot, never splice adjacent frames."""
    deadline = time.monotonic() + timeout
    while not getattr(conn, "_pending_marker", False):
        if _line(conn, deadline) == b"D":
            break
    conn._pending_marker = False
    rows = []
    for i in range(16):
        line = _line(conn, deadline)
        if line == b"D":
            conn._pending_marker = True
            return None
        try:
            row = [int(x, 10) for x in line.split()]
        except ValueError:
            return None
        if len(row) != 51 or row[0] != i or min(row) < -(2**31) or max(row) >= 2**31:
            return None
        rows.append(row)
    raw = np.asarray(rows, dtype=np.int32)
    return raw[:, 3:].copy(), raw[:, 2].copy(), raw[:, 1].copy()


def acquire(conn, phase, count, settings=Settings(), after=None, on_frame=None):
    """Stream frames on an already open connection, including inferred gaps.

    Counting received slots (rather than inferring sensor sequence numbers)
    matters since this wire protocol has no sequence numbers.
    """
    if type(count) is not int or not 1 <= count <= 3000:
        raise ValueError("request 1 to 3000 slots per stage")
    seq = after.seq + 1 if after else 0
    if seq + count > MAX_FRAMES:
        raise ValueError("start a new recording")
    configure(conn, settings, phase)
    frames = []

    def add(frame):
        frame.validate(settings)
        frames.append(frame)
        if on_frame:
            on_frame(frame)

    misses = 0
    while len(frames) < count:
        try:
            data = read_wire(conn)
            issue = "corrupt" if data is None else None
        except TimeoutError:
            data, issue = None, "timeout"
        now = time.monotonic_ns()
        if after and now <= after.t_ns:
            raise ValueError("clock moved backwards or host rebooted, start a new calibration")
        if frames and issue != "timeout" and frames[-1].issue != "timeout":
            diff = now - frames[-1].t_ns
            missing = min(count - len(frames) - 1, max(0, round(diff / settings.dt_ns) - 1))
            for _ in range(missing):
                add(
                    Frame(
                        seq + len(frames),
                        frames[-1].t_ns + settings.dt_ns,
                        phase,
                        None,
                        issue="gap",
                    )
                )
        if data is None:
            add(Frame(seq + len(frames), now, phase, None, issue=issue))
            misses += 1
            if misses >= 3:
                break
        else:
            add(Frame(seq + len(frames), now, phase, *data))
            misses = 0
    return tuple(frames)


def incomplete_stage(frames, phase, count, settings):
    return (
        len(frames) != count
        or not any(f.hist is not None for f in frames)
        or (phase != "track" and any(quality(f, settings) for f in frames))
    )


def check_previous(previous, session, settings, geometry):
    """Validate the last completed reference before opening a port."""
    previous.require(settings, geometry)
    if previous.origin.startswith("Diagnostic"):
        raise ValueError("A diagnostic burst cannot replace a wall reference")
    if previous.origin.startswith("Incomplete"):
        raise ValueError("Inspect the incomplete file and start a new session")
    if previous.source != "device" or previous.session != session:
        raise ValueError("use the original device session")
    phase = previous.frames[-1].phase
    if phase in ("wall", "empty"):
        end = next(
            (i for i, f in enumerate(reversed(previous.frames)) if f.phase != phase),
            len(previous.frames),
        )
        if end < MIN_REFERENCE or any(quality(f, settings) for f in previous.frames[-end:]):
            raise ValueError(f"Bad {phase} reference. Start a new session")


def capture(
    port,
    phase,
    count,
    session="bench",
    settings=Settings(),
    geometry=Geometry(),
    previous=None,
    on_frame=None,
):
    """One stage, new immutable snapshot. The caller must explicitly select a board."""
    if previous is not None:
        check_previous(previous, session, settings, geometry)
        if previous.origin.startswith("Recalibration") and phase != "wall":
            raise ValueError("Mount moved. Repeat wall and empty references.")
    old = previous.frames if previous else ()
    last = old[-1] if old else None
    if phase == "wall" and last and last.phase == "wall":
        raise ValueError(
            "Start a new session for a wall retake. Consecutive wall takes cannot be merged."
        )
    if phase != "wall" and (
        not old
        or (phase == "empty" and last.phase != "wall")
        or (phase == "track" and last.phase not in ("empty", "track"))
    ):
        raise ValueError("record the wall, then an empty reference, then the scene")
    packet(settings, phase)
    if port not in ports():
        raise ValueError("choose a connected ST USB serial port and confirm the VL53L8CH shield")
    import serial

    with serial.Serial(port, BAUD, timeout=0.25, write_timeout=1) as conn:
        stream = BufferedLines(conn) if hasattr(conn, "in_waiting") else conn
        frames = acquire(stream, phase, count, settings, last, on_frame)
    return Recording(
        session,
        "device",
        settings,
        geometry,
        old + frames,
        "host-monotonic",
        (
            f"Incomplete {phase} acquisition"
            if incomplete_stage(frames, phase, count, settings)
            else "VL53L8CH UART, settings requested without device readback"
        ),
    )


def probe(port, settings=Settings(), *, geometry=Geometry(), out=None):
    """Inspect the actual signed UART values. Optionally archive the evidence.

    A diagnostic does not commission a survey or establish optical performance.
    Check the destination before issuing a device configuration.
    """
    if out is not None:
        out = Path(out)
        if out.suffix != ".hlz":
            raise ValueError("use a new .hlz file for probe evidence")
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"inspect {out.name} before repeating the probe")
        out.parent.mkdir(exist_ok=True, parents=True)
    rec = capture(port, "wall", 8, session="probe", settings=settings, geometry=geometry)
    rec = replace(rec, origin="Diagnostic wire probe. " + rec.origin)
    if out is not None:
        rec.save(out)
        saved = load(out)
        if saved.dumps() != rec.dumps():
            raise OSError(f"probe readback mismatch at {out.name}")
        rec = saved
    return inspect_probe(rec)


def inspect_probe(rec):
    """Summarize observed slots, independent of the live port or the sender's identity."""
    from .analysis import content_id

    if len(rec.frames) > 8 or any(f.phase != "wall" for f in rec.frames):
        raise ValueError("expected a wall probe of at most eight slots")
    settings = rec.settings
    usable = [f for f in rec.frames if f.hist is not None]
    if len(usable) < 4:
        raise RuntimeError("insufficient complete frames to verify CNH access")
    hist = np.stack([f.hist for f in usable])
    if np.any(np.ptp(hist.astype(float), axis=2).max(axis=0) == 0) or np.any(
        np.all(hist == hist[0], axis=(0, 2))
    ):
        raise RuntimeError("flat or frozen wire data, access unverified")
    seconds = (usable[-1].t_ns - usable[0].t_ns) * 1e-9
    return dict(
        complete=len(usable),
        requested_slots=8,
        source=rec.source,
        profile=rec.profile,
        content_sha256=content_id(rec),
        clock=rec.clock,
        incomplete=len(usable) != 8,
        negative_bins=int(np.count_nonzero(hist < 0)),
        per_zone_span=np.ptp(hist.astype(np.int64), axis=(0, 2)).tolist(),
        shape=list(hist.shape[1:]),
        unit=settings.unit,
        minimum=int(hist.min()),
        maximum=int(hist.max()),
        observed_hz=round((len(usable) - 1) / seconds, 2),
        requested_hz=settings.hz,
        scope="host wire data only" if rec.source == "device" else "fixture or simulation only",
    )
