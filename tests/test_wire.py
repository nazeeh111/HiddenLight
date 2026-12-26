import io
import struct
from dataclasses import replace

import numpy as np
import pytest

from hiddenlight import Settings, demo, load, sensor
from hiddenlight.guided import Instrument


def wire(f):
    rows = [b"D\n"]
    for i in range(16):
        values = [i, f.ambient[i], f.distance_mm[i], *f.hist[i]]
        rows.append((" ".join(map(str, values)) + "\n").encode())
    return b"".join(rows)


class Port(io.BytesIO):
    def __init__(self, frames, ack=True):
        super().__init__(
            (
                b"Applying sensor configuration...\nResolution: 16\n" + sensor.ACK + b"\n"
                if ack
                else b""
            )
            + b"".join(wire(f) for f in frames)
        )
        self.sent = []

    def write(self, b):
        self.sent.append(b)
        return len(b)

    def reset_input_buffer(self):
        pass


def test_packet_and_signed_bins():
    cfg = Settings()
    assert struct.unpack("<13H", sensor.packet(cfg, "track")) == (
        16,
        1,
        25,
        10,
        12,
        48,
        1,
        0,
        0,
        1,
        1,
        4,
        4,
    )
    assert struct.unpack("<13H", sensor.packet(cfg, "wall"))[4] == 1
    with pytest.raises(ValueError):
        sensor.packet(replace(cfg, hz=30), "wall")
    f = demo().frames[0]
    h = f.hist.copy()
    h[0, 2] = -913
    port = Port([replace(f, hist=h)])
    (got,) = sensor.acquire(port, "wall", 1)
    assert port.sent == [sensor.packet(cfg, "wall")]
    assert np.array_equal(got.hist, h) and got.hist[0, 2] == -913


def test_parser_never_splices():
    f = demo().frames[0]
    rows = wire(f).splitlines(keepends=True)
    for broken in [
        rows[:4],
        rows[:2] + rows[1:2],
        rows[:3] + [b"2 4 7 2\n"],
        rows[:1] + [b"X not numeric\n"],
        rows[:1] + [b"0 3\xff\n"],
    ]:
        port = io.BytesIO(b"".join(broken + rows))
        assert sensor.read_wire(port) is None
        assert np.array_equal(sensor.read_wire(port)[0], f.hist)
    with pytest.raises(TimeoutError):
        sensor.read_wire(io.BytesIO(), 0.001)


def test_ack_and_device_selection(monkeypatch):
    monkeypatch.setattr(sensor, "ports", lambda: [])
    with pytest.raises(ValueError):
        sensor.probe("/dev/wrong")
    with pytest.raises(RuntimeError):
        sensor.configure(io_port(), Settings(), "wall")


def io_port():
    port = Port([])
    port.readline = io.BytesIO(b"ERROR at set_resolution\n").readline
    return port


def test_guided_device_transport_simulation(tmp_path, monkeypatch):
    """In-memory stream only. Never claim this as a physical verification."""
    import serial

    rec = demo()
    data = iter([rec.frames[:24], rec.frames[24:48], rec.frames[48:90]])
    monkeypatch.setattr(sensor, "ports", lambda: ["test-board"])
    monkeypatch.setattr(serial, "Serial", lambda *a, **kw: Port(next(data)))

    class Clock:
        tick = 0

        @classmethod
        def monotonic_ns(cls):
            cls.tick += 40_000_000
            return cls.tick

    monkeypatch.setattr(sensor.time, "monotonic_ns", Clock.monotonic_ns)
    inst = Instrument("test-board", "fixture", tmp_path, geometry=rec.geometry)
    seen = []
    for phase, n in (("wall", 24), ("empty", 24), ("track", 42)):
        path, run = inst.take(phase, n, lambda f, o: seen.append((f.seq, o.seq)))
        assert len(load(path).frames) == len(seen)
    assert len(run.history) == 1
    assert seen == [(i, i) for i in range(90)]
    assert run.observations[-1].state == "tracking"
    assert np.array_equal(run.recording.frames[-1].hist, rec.frames[89].hist)
    with pytest.raises(FileExistsError):
        Instrument("test-board", "fixture", tmp_path, geometry=rec.geometry).take("wall", 24)


def test_no_flat_zone_passes_probe(monkeypatch):
    rec = demo().prefix(8)
    h = np.array([f.hist for f in rec.frames])
    h[:, 1:] = 1
    broken = replace(
        rec, frames=tuple(replace(f, hist=a) for f, a in zip(rec.frames, h, strict=True))
    )
    monkeypatch.setattr(sensor, "capture", lambda *a, **kw: broken)
    with pytest.raises(RuntimeError, match="flat"):
        sensor.probe("test-board")
    monkeypatch.setattr(sensor, "capture", lambda *a, **kw: rec)
    assert sensor.probe("test-board")["shape"] == [16, 48]


@pytest.mark.parametrize("exc", [OSError("cable removed"), KeyboardInterrupt()])
def test_interrupted_stage_preserves_verified_prefix(monkeypatch, tmp_path, exc):
    import hiddenlight.guided as guide

    rec = demo()
    prior = replace(
        rec.prefix(48),
        source="device",
        clock="host-monotonic",
        settings=Settings(),
        session="fixture",
        origin="transport fixture",
    )

    def disconnect(*args):
        for f in rec.frames[48:148]:
            args[-1](f)
        raise exc

    monkeypatch.setattr(guide, "capture", disconnect)
    inst = Instrument("fixture", "fixture", tmp_path, geometry=rec.geometry, previous=prior)
    with pytest.raises(RuntimeError, match="100 new slots"):
        inst.take("track", 120)
    saved = load(next(tmp_path.glob("*.incomplete.hlz")))
    assert saved.origin.startswith("Incomplete") and len(saved.frames) == 148
    assert np.array_equal(saved.frames[147].hist, rec.frames[147].hist)
    assert inst.previous is prior
    with pytest.raises(FileExistsError):
        inst.take("track", 120)
    with pytest.raises(ValueError, match="incomplete"):
        Instrument("fixture", "fixture", tmp_path, geometry=rec.geometry, previous=saved)


def test_duplicate_wall_stages_are_separate():
    rec = demo()
    prior = replace(
        rec.prefix(24),
        source="device",
        clock="host-monotonic",
        settings=Settings(),
        session="fixture",
        origin="transport fixture",
    )
    with pytest.raises(ValueError, match="wall retake"):
        sensor.capture("test-board", "wall", 24, "fixture", Settings(), rec.geometry, prior)


def test_partial_low_level_take_is_not_resumable(monkeypatch):
    import serial

    rec = demo()
    monkeypatch.setattr(sensor, "ports", lambda: ["test-board"])
    monkeypatch.setattr(serial, "Serial", lambda *a, **kw: Port([]))
    monkeypatch.setattr(sensor, "acquire", lambda *a, **kw: rec.frames[:8])
    prior = sensor.capture("test-board", "wall", 12, "fixture", Settings(), rec.geometry)
    assert prior.origin.startswith("Incomplete")
    monkeypatch.setattr(sensor, "ports", lambda: pytest.fail("attempted to access USB"))
    with pytest.raises(ValueError, match="incomplete"):
        sensor.capture("test-board", "empty", 12, "fixture", Settings(), rec.geometry, prior)
    too_short = replace(prior, origin="transport fixture", frames=prior.frames[:6])
    with pytest.raises(ValueError, match="Bad wall"):
        sensor.capture("test-board", "empty", 12, "fixture", Settings(), rec.geometry, too_short)


def test_probe_archive_reads_signed_evidence_and_never_becomes_a_fit(tmp_path, monkeypatch, capsys):
    import json
    from itertools import count

    import serial

    from hiddenlight import content_id, inspect_probe
    from hiddenlight.cli import main

    frames = list(demo().frames[:8])
    raw = frames[2].hist.copy()
    raw[2, 0] = -123
    frames[2] = replace(frames[2], hist=raw)
    ticks = count(1000000000, 40000000)
    monkeypatch.setattr(sensor.time, "monotonic_ns", ticks.__next__)
    monkeypatch.setattr(sensor, "ports", lambda: ["test-board"])
    monkeypatch.setattr(serial, "Serial", lambda *a, **kw: Port(frames))
    path = tmp_path / "private" / "first.hlz"
    command = ["probe", "--port", "test-board", "--out", str(path)]
    assert main(command) is None
    summary = json.loads(capsys.readouterr().out)
    rec = load(path)
    assert summary["observed_hz"] == 25 and not summary["incomplete"]
    assert summary["negative_bins"] == 1 and summary["complete"] == 8
    assert summary["content_sha256"] == content_id(rec)
    assert summary == inspect_probe(rec) and rec.frames[2].hist[2, 0] == -123
    assert main(["inspect", str(path)]) is None
    assert json.loads(capsys.readouterr().out)["diagnostic"] == summary
    monkeypatch.setattr(sensor, "ports", lambda: pytest.fail("attempted to access USB"))
    assert main(command) == 2 and "inspect" in capsys.readouterr().err
    with pytest.raises(ValueError, match="diagnostic"):
        sensor.capture("test-board", "empty", 24, "probe", Settings(), rec.geometry, rec)


def test_bad_burst_can_be_reviewed_after_probe_failure(tmp_path, monkeypatch, capsys):
    import json

    from hiddenlight.cli import main

    rec = demo().prefix(8)
    h = np.ones((16, 48), dtype=int)
    flat = replace(rec, frames=tuple(replace(f, hist=h) for f in rec.frames))
    monkeypatch.setattr(sensor, "capture", lambda *a, **kw: flat)
    path = tmp_path / "rejected.hlz"
    assert main(["probe", "--port", "test-board", "--out", str(path)]) == 2
    assert "flat" in capsys.readouterr().err
    assert main(["inspect", str(path)]) is None
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == "simulation"
    assert "flat" in report["diagnostic"]["error"]
    assert np.array_equal(load(path).frames[-1].hist, h)


class Fragments:
    """Serial-like bursts. An empty block simulates a read timeout."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.commands = []

    @property
    def in_waiting(self):
        return len(self.chunks[0]) if self.chunks else 0

    def reset_input_buffer(self):
        pass

    def write(self, b):
        self.commands.append(b)
        return len(b)

    def read(self, n):
        if not self.chunks:
            return b""
        b = self.chunks.pop(0)
        if len(b) > n:
            self.chunks.insert(0, b[n:])
        return b[:n]


def test_skip_boot_profile_and_reject_midstream_reset():
    frame = demo().frames[48]
    stale = replace(frame, hist=frame.hist + 23)
    stream = b"\n".join(
        [
            sensor.APPLY,
            b"Resolution: 64",
            sensor.ACK,
            wire(stale),
            sensor.APPLY,
            b"Resolution: 16",
            sensor.ACK,
            wire(frame),
            sensor.APPLY,
            b"Resolution: 16",
            sensor.ACK,
            wire(frame),
        ]
    )
    for width in [3, 157, 4096, len(stream)]:
        raw = Fragments([stream[i : i + width] for i in range(0, len(stream), width)])
        port = sensor.BufferedLines(raw)
        sensor.configure(port, Settings(), "track")
        assert raw.commands == [sensor.packet(Settings(), "track")]
        assert np.array_equal(sensor.read_wire(port)[0], frame.hist)
        with pytest.raises(RuntimeError, match="restarted"):
            sensor.read_wire(port)


def test_buffer_does_not_promote_a_fragment_to_a_marker():
    frame = demo().frames[1]
    wrong = replace(frame, hist=frame.hist + 409)
    for prefix in [[b"corrupt", b""], [b"x" * 2048], [b"z" * 55555]]:
        # The D here ends an already invalid, unterminated line.
        port = sensor.BufferedLines(Fragments([*prefix, wire(wrong) + wire(frame)]))
        assert np.array_equal(sensor.read_wire(port)[0], frame.hist)


def test_ack_without_matching_resolution_cannot_start_recording(monkeypatch):
    for resolution in (b"", b"Resolution: 64", b"Resolution: 16x"):
        stream = sensor.APPLY + b"\n" + resolution + b"\n" + sensor.ACK + b"\n"
        port = sensor.BufferedLines(Fragments([stream]))
        with monkeypatch.context() as m:
            ticks = iter(range(15))
            m.setattr(sensor.time, "monotonic", ticks.__next__)
            with pytest.raises(TimeoutError, match="16-zone"):
                sensor.configure(port, Settings(), "track")
