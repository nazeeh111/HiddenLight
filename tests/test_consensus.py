from dataclasses import replace

import pytest

from hiddenlight import Tracker, analyze, demo, replay, simulate
from hiddenlight.consensus import CHECKED, leave_out


def test_removed_measurements_cannot_affect_restricted_score():
    rec = demo()
    tr = Tracker(rec.settings, rec.geometry)
    for f in rec.frames[:48]:
        tr.update(f)
    tr.finish_calibration()
    h = rec.frames[150].hist
    xy = [0.84, 0.69]
    original = leave_out(h, tr.bank, xy)
    for j in range(4):
        contaminated = h.copy()
        contaminated[j::4, 20:40] += 100000
        other = leave_out(contaminated, tr.bank, xy)
        assert other[j] == pytest.approx(original[j], abs=1e-11)
        assert max(abs(other - original)) > 10


def test_column_check_excludes_pilot_jump_after_exit():
    rec, truth = simulate("stop", 100104, room=1, obj=1, drift="local")
    baseline = replay(rec, method="guarded", threshold=0.5)
    run = analyze(rec)
    after = [t.seq for t in truth if t.event == "exit"]
    assert any(baseline[i].state == "tracking" for i in after)
    assert not any(run.observations[i].state == "tracking" for i in after)
    assert any(run.observations[i].reason == "column" for i in after)
    for o in run.observations:
        if o.reason == "column":
            assert o.column_support < run.policy["support"] and o.x_m is None


@pytest.mark.parametrize("method", CHECKED)
def test_confirmation_causality(method):
    rec = demo().prefix(115)
    a = replay(rec, method=method)
    b = replay(replace(rec, session="renamed", frames=rec.frames[:89]), method=method)
    assert a[:89] == b


def test_loss_requires_a_published_position():
    rec = demo()
    traces = []
    for threshold in (2.0, 1e6):
        tracker = Tracker(rec.settings, rec.geometry, support=threshold)
        seen = [tracker.update(f) for f in rec.frames[:108]]
        gap = replace(rec.frames[108], hist=None, distance_mm=None, ambient=None, issue="gap")
        traces.append((any(o.state == "tracking" for o in seen), tracker.update(gap).state))
    assert traces == [(True, "lost"), (False, "insufficient")]
