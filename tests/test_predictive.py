from dataclasses import replace

import pytest

from hiddenlight import PredictiveTracker, analyze, demo
from hiddenlight.predictive import BOUNDARY, MAX_STEP


def test_probe_precedes_observation_and_cannot_publish_early():
    rec = demo()
    a, b = [PredictiveTracker(rec.settings, rec.geometry) for _ in range(2)]
    for frame in rec.frames[:135]:
        x = a.update(frame)
        y = b.update(frame)
        assert x == y
        assert x.state != "tracking" or x.accumulated >= BOUNDARY
        assert x.probe_x_m is not None or x.accumulated == 0
    assert x.state == "tracking"
    point = a.probe
    assert point is not None
    f = rec.frames[135]
    h = f.hist.copy()
    h[:, 26:40] += 35
    one = a.update(f)
    two = b.update(replace(f, hist=h))
    assert (one.probe_x_m, one.probe_z_m) == point == (two.probe_x_m, two.probe_z_m)
    assert one.accumulated <= x.accumulated + MAX_STEP
    gap = replace(rec.frames[136], hist=None, ambient=None, distance_mm=None, issue="gap")
    missing = a.update(gap)
    assert missing.state == "lost" and missing.accumulated == 0
    resumed = a.update(rec.frames[137])
    assert resumed.probe_x_m is None and resumed.x_m is None


def test_predictive_can_only_remove_positions():
    rec = demo()
    base = analyze(rec)
    follow = analyze(rec, method="predictive")
    assert base.policy["id"] != follow.policy["id"]
    hits = 0
    for a, b in zip(base.observations, follow.observations, strict=True):
        if b.state == "tracking":
            assert a.state == "tracking"
            assert (a.x_m, a.z_m) == (b.x_m, b.z_m)
            hits += 1
        else:
            assert b.x_m is None and b.z_m is None
    assert hits > 90
    assert "probe_support" in follow.csv().splitlines()[0]
    assert follow.policy["boundary"] == pytest.approx(BOUNDARY)


def test_predictive_silence_and_remount():
    rec = demo("empty")
    assert not any(r.x_m is not None for r in analyze(rec, method="predictive").observations)
    flow = analyze(demo("faults"), method="predictive")
    assert all(r.accumulated == 0 and r.x_m is None for r in flow.observations[180:273])
    assert all(r.epoch == 2 for r in flow.observations[225:])
