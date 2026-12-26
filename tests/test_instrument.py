import csv
import hashlib
import io
import json
import zipfile
from dataclasses import replace

import numpy as np
import pytest

from hiddenlight import (
    Frame,
    Geometry,
    Recording,
    Settings,
    Tracker,
    analyze,
    calibrate,
    demo,
    load,
    loads,
    reconstruct,
    replay,
    simulate,
)
from hiddenlight.tracker import METHODS


@pytest.fixture(scope="module")
def stop():
    return demo()


@pytest.fixture(scope="module")
def tracked(stop):
    return analyze(stop)


def test_stop_and_return(stop, tracked):
    rec, labels = simulate()
    assert rec.dumps() == stop.dumps()

    def count(event):
        return sum(
            o.state == "tracking" and np.hypot(o.x_m - t.x, o.z_m - t.z) < 0.15
            for o, t in zip(tracked.observations, labels, strict=True)
            if t.event == event
        )

    assert count("entry") > 0
    assert count("stationary") >= 98
    assert count("leaving") > 0
    assert count("restop") > 10
    assert any(o.state == "absent" for o in tracked.observations[216:238])
    assert all(o.x_m is None for o in tracked.observations[212:241])
    assert {o.reason for o in tracked.observations[94:198]} <= {"supported", "weak", "diffuse"}


def test_empty_and_counterexample():
    empty = demo("empty")
    obs = replay(empty)
    assert not any(o.state == "tracking" for o in obs)
    assert sum(o.state == "absent" for o in obs) > 100
    for a, b in [("ambiguous", "impostor"), ("carry", "replace")]:
        x, tx = simulate(a)
        y, ty = simulate(b)
        assert x.dumps() == y.dumps() and tx[-1].present and not ty[-1].present
        oo = replay(x)
        assert replay(y) == oo
        if a == "ambiguous":
            assert not any(o.state == "tracking" for o in oo)
            assert oo[-1].state == "insufficient"
        else:
            # An indistinguishable replacement is a documented failure.
            assert oo[-1].state == "tracking"


def test_loss_and_recovery():
    run = analyze(demo("faults"))
    oo = run.observations
    for i, reason in [(108, "gap"), (137, "saturation"), (180, "movement")]:
        assert oo[i].reason == reason
        assert oo[i].state == "lost"
        assert all(v is None for v in (oo[i].x_m, oo[i].z_m, oo[i].radius_m))
    assert oo[115].state == oo[148].state == "tracking"
    assert all(o.state == "insufficient" for o in oo[181:225])
    assert len(run.history) == 2
    assert oo[-1].state == "tracking" and oo[179].calibration != oo[-1].calibration


@pytest.mark.parametrize("method", METHODS)
def test_prefix_causality(method, stop):
    # Even an unrelated suffix, including a recalibration, cannot change this prefix.
    prefix = stop.prefix(113)
    n = len(prefix.frames)
    suffix = demo("empty").frames[n : n + 15]
    mixed = replace(stop, frames=prefix.frames + suffix, session="unrelated")
    assert replay(mixed, method=method)[:n] == replay(prefix, method=method)


def test_guard_on_order_and_profile(stop):
    tracker = Tracker(stop.settings, stop.geometry)
    tracker.update(stop.frames[0])
    with pytest.raises(ValueError):
        tracker.update(stop.frames[2])
    with pytest.raises(ValueError):
        tracker.update(stop.frames[0])
    for field, value in [
        ("start", 10),
        ("hz", 10),
        ("integration_ms", 12),
        ("bin_ps", 125),
        ("subsample", 2),
        ("firmware", "other"),
    ]:
        with pytest.raises(ValueError, match="matching recording"):
            analyze(stop, settings=replace(stop.settings, **{field: value}))
    with pytest.raises(ValueError, match="matching recording"):
        stop.require(stop.settings, replace(stop.geometry, wall_m=0.81))


def test_references_fail_closed(stop):
    bad = replace(stop, frames=tuple(replace(f, phase="track") for f in stop.frames[:100]))
    assert all(o.state == "insufficient" for o in replay(bad))
    with pytest.raises(ValueError):
        calibrate(stop.frames[:24], stop.frames[80:104], stop.settings, stop.geometry)
    with pytest.raises(ValueError):
        calibrate(stop.frames[:24], stop.frames[24:48], stop.settings, Geometry(wall_m=1.5))
    poisoned = replace(stop.frames[0], hist=np.zeros((16, 48), dtype=int))
    assert all(o.x_m is None for o in replay(replace(stop, frames=(poisoned,) + stop.frames[1:])))


def test_offline_is_separate(stop, tracked):
    before = tracked.observations
    result = reconstruct(stop, 124, 172)
    assert result.image.shape == (25, 25)
    assert (
        result.estimate is not None and np.hypot(*(np.array(result.estimate) - [0.85, 0.69])) < 0.15
    )
    assert reconstruct(demo("empty"), 124, 172).estimate is None
    assert reconstruct(demo("ambiguous"), 124, 172).estimate is not None
    assert tracked.observations == before
    for interval in [(130, 240), (181, 200), (0, 100)]:
        with pytest.raises(ValueError):
            reconstruct(demo("faults"), *interval)


def test_full_export_and_recording_integrity(stop, tracked, tmp_path):
    path = tmp_path / "export.zip"
    tracked.export(path)
    with pytest.raises(FileExistsError):
        tracked.export(path)
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read("manifest.json"))
        for key, expected in meta["sha256"].items():
            assert hashlib.sha256(archive.read(key)).hexdigest() == expected
        rec = loads(archive.read("recording.hlz"))
        assert rec.dumps() == stop.dumps()
        assert list(tracked.rows()) == [
            json.loads(x) for x in archive.read("tracks.jsonl").splitlines()
        ]
        rows = list(csv.DictReader(io.StringIO(archive.read("tracks.csv").decode())))
        assert len(rows) == len(rec.frames)
        assert int(rows[97]["t_ns"]) == stop.frames[97].t_ns
        assert rows[97]["calibration"] == meta["history"][0]["id"]
        assert (
            len(
                json.loads(archive.read("calibration/" + rows[97]["calibration"] + ".json"))[
                    "noise"
                ]
            )
            == 16
        )
    saved = stop.save(tmp_path / "data.hlz")
    with pytest.raises(FileExistsError):
        stop.save(saved)
    assert load(saved).profile == stop.profile
    data = saved.read_bytes()
    for corrupt in (b"", data[:-1], data[:42] + b"bad" + data[45:]):
        with pytest.raises(ValueError):
            loads(corrupt)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(5),
        np.full((16, 48), np.nan),
        np.zeros((16, 48), float),
        np.full((16, 48), 2**32, dtype=np.int64),
    ],
)
def test_bad_histogram(bad):
    with pytest.raises(ValueError):
        Recording(
            "test",
            "simulation",
            Settings(),
            Geometry(),
            (Frame(0, 0, "track", bad, np.zeros(16, int), np.zeros(16, int)),),
        )


def test_unexplained_timestamp_hole_not_implicit_continuation(stop):
    segment = stop.frames[:125]
    changed = replace(segment[-1], t_ns=segment[-1].t_ns + 5_000_000_000)
    latest = replay(replace(stop, frames=segment[:-1] + (changed,)))[-1]
    assert latest.state == "insufficient" and latest.x_m is None


def test_restricted_map_checks_every_position(stop):
    from hiddenlight.consensus import leave_out
    from hiddenlight.model import Bank
    from hiddenlight.offline import column_map

    c = calibrate(stop.frames[:24], stop.frames[24:48], stop.settings, stop.geometry)
    b = Bank(stop.geometry, stop.settings, c, True)
    h = np.mean([f.hist for f in stop.frames[124:173]], axis=0)
    grid = column_map(h, b)
    for i in (0, 80, 105, 215, 399, 607, 624):
        assert grid[i] == pytest.approx(leave_out(h, b, b.grid[i]).min(), abs=1e-8)
    with pytest.raises(ValueError, match="column-min"):
        reconstruct(stop, 124, 172, estimator="unknown")
