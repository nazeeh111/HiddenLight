"""Safety regressions exercised through the device transport with synthetic UART input."""

import io
import json
import zipfile
from dataclasses import replace
from itertools import count

import numpy as np
import pytest

from hiddenlight import Instrument, Settings, analyze, demo, evaluate_reference, load, loads, sensor
from hiddenlight.app import Workspace, payload


@pytest.fixture(scope="module")
def fixture():
    return replace(
        demo(),
        source="device",
        clock="host-monotonic",
        settings=Settings(),
        session="fixture",
        origin="simulated transport",
    )


def test_shift_aborts_preserves_and_rearms_only_after_new_references(
    fixture, tmp_path, monkeypatch
):
    import serial

    # Use the actual configuration, frame parser and serial acquisition loop.
    frames = fixture.frames
    first = replace(frames[48], distance_mm=frames[48].distance_mm + 100)
    batches = iter([(first, *frames[49:56]), frames[:24], frames[24:48], frames[48:90]])
    received = []

    class Port(io.BytesIO):
        def __init__(self, *a, **kw):
            rows = [b"Applying sensor configuration...", b"Resolution: 16", sensor.ACK]
            for f in next(batches):
                rows.append(b"D")
                for i in range(16):
                    row = [i, f.ambient[i], f.distance_mm[i], *f.hist[i]]
                    rows.append(" ".join(map(str, row)).encode())
            super().__init__(b"\n".join(rows) + b"\n")

        def write(self, data):
            return len(data)

        def reset_input_buffer(self):
            pass

        def readline(self, size=-1):
            line = super().readline(size)
            if line == b"D\n":
                received.append(line)
            return line

    ticks = count(first.t_ns, fixture.settings.dt_ns)
    monkeypatch.setattr(serial, "Serial", Port)
    monkeypatch.setattr(sensor, "ports", lambda: ["mock"])
    monkeypatch.setattr(sensor.time, "monotonic_ns", lambda: next(ticks))

    def workspace(previous):
        return Workspace(
            Instrument("mock", "fixture", tmp_path, geometry=fixture.geometry, previous=previous)
        )

    def finish(ws, stage, slots):
        ws.start(stage, slots)
        assert ws.jobs.acquire(timeout=180)
        ws.jobs.release()
        return ws.status()["job"]

    ws = workspace(fixture.prefix(48))
    job = finish(ws, "track", 8)
    assert job["stage"] == "recalibrate" and "Mount moved" in job["error"]
    assert job["done"] == len(received) == 1 and job["last"]["reason"] == "movement"
    (path,) = tmp_path.glob("*.hlz")
    assert path.name.endswith(".remount.hlz")
    saved = load(path)
    assert len(saved.frames) == 49
    assert np.array_equal(saved.frames[-1].distance_mm, first.distance_mm)
    run = ws.get(job["source"])
    assert run.calibration_issue and run.recording.dumps() == saved.dumps()
    assert run.observations[-1].x_m is None
    reopened = workspace(saved)
    for current in (ws, reopened):
        assert current.status()["job"]["stage"] == "recalibrate"
        for stage in ("empty", "track"):
            with pytest.raises(ValueError, match="Repeat"):
                current.start(stage, 24)
    with pytest.raises(ValueError, match="Mount moved"):
        sensor.capture("mock", "track", 24, "fixture", Settings(), fixture.geometry, saved)
    assert len(received) == 1
    assert finish(reopened, "wall", 24)["stage"] == "wall"
    with pytest.raises(ValueError, match="empty"):
        reopened.instrument.take("track", 8)
    assert finish(reopened, "empty", 24)["stage"] == "empty"
    job = finish(reopened, "track", 42)
    assert job["stage"] == "track" and "error" not in job
    after = reopened.get(job["source"])
    assert len(after.history) == 2
    assert after.observations[-1].state == "tracking"
    assert after.observations[-1].calibration != run.observations[-1].calibration
    assert after.observations == analyze(after.recording).observations


@pytest.mark.parametrize("n", (7, 8, 11))
def test_interrupted_reference_never_fits_but_remains_exportable(fixture, tmp_path, n):
    rec = replace(
        fixture.prefix(24 + n),
        origin=f"Incomplete empty acquisition, {n} of 12 new slots",
    )
    run = analyze(rec)
    view = payload(run)
    assert run.history == () and not view["backgrounds"]
    assert "Interrupted" in view["calibration_issue"]
    assert view["references"] == {"wall": 24, "empty": n}
    with zipfile.ZipFile(io.BytesIO(run.bundle())) as files:
        assert json.loads(files.read("manifest.json"))["history"] == []
        assert loads(files.read("recording.hlz")).dumps() == rec.dumps()
        assert len(files.read("tracks.jsonl").splitlines()) == 24 + n
    with pytest.raises(ValueError, match="incomplete"):
        Instrument("mock", "fixture", tmp_path, geometry=rec.geometry, previous=rec)
    scene = analyze(replace(fixture.prefix(48 + n), origin="Incomplete track acquisition"))
    assert scene.calibration_issue and len(scene.history) == 1


def test_equal_timestamps_do_not_authorize_mismatched_evidence(fixture):
    rec = fixture.prefix(49)
    run = analyze(rec)
    last = rec.frames[-1]
    for field in ("hist", "distance_mm", "ambient"):
        bad = replace(last, **{field: getattr(last, field) + 100})
        changed = replace(rec, frames=(*rec.frames[:-1], bad))
        with pytest.raises(ValueError, match="changed since inference"):
            replace(run, recording=changed)
    altered = replace(run.observations[-1], reason="unsupported")
    with pytest.raises(ValueError, match="changed since inference"):
        replace(run, observations=(*run.observations[:-1], altered))
    with pytest.raises(ValueError, match="changed since inference"):
        replace(run, history=())
    run.history[0].background.flags.writeable = True
    run.history[0].background[0, 0] += 1
    for operation in (run.bundle, run.csv, lambda: evaluate_reference(run, [], [])):
        with pytest.raises(ValueError, match="changed since inference"):
            operation()
    other = analyze(rec)
    other.policy["threshold"] = 0.999
    with pytest.raises(ValueError, match="changed since inference"):
        other.manifest()


def test_simulated_truth_is_separate_and_input_specific():
    for key in ("post-exit", "column-empty"):
        rec = demo(key)
        run = analyze(rec)
        assert run.simulated_reference["name"] == key
        modified = run.simulated_reference
        modified["slots"][218][1] = True
        assert run.simulated_reference["slots"][218][1] is False
        with zipfile.ZipFile(io.BytesIO(run.bundle())) as z:
            labels = json.loads(z.read("simulated-reference.json"))
            assert labels == run.simulated_reference
            assert loads(z.read("recording.hlz")).dumps() == rec.dumps()
        for i in (218, 229):
            assert labels["slots"][i][1] is False
            assert (run.observations[i].x_m is not None) == (key == "post-exit")
            assert "present" not in rec.frames[i].payload()
        last = rec.frames[-1]
        other = replace(last, hist=last.hist + 1)
        assert analyze(replace(rec, frames=(*rec.frames[:-1], other))).simulated_reference is None
        assert analyze(replace(rec, session="renamed")).simulated_reference is None
        assert (
            analyze(replace(rec, source="device", clock="host-monotonic")).simulated_reference
            is None
        )
