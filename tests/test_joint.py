"""Regression tests for joint hold, control and exit accounting."""

from copy import deepcopy

import pytest

from scripts import joint


def take(hits, *, slot_ms=3, false=()):
    frames = []
    labels = []
    for j in range(152):
        present = hits is not None and 16 <= j < 128
        event = "stationary" if present and j >= 52 else "entry" if present else "empty"
        labels.append([j + 48, present, 1 if present else None, 0 if present else None, event])
        emitted = j in false or (present and 52 <= j < 52 + hits)
        frames.append(
            [
                j + 48,
                "tracking" if emitted else "insufficient",
                None,
                1 if emitted else None,
                0 if emitted else None,
                None,
                0,
                0,
                slot_ms,
            ]
        )
    return dict(frames=frames, calibration="fit"), labels


def read(hits, **kwargs):
    d, t = take(hits, **kwargs)
    return joint.score(d["frames"], t)


def test_threshold_is_integer_and_held_hits_only():
    empty = read(None)
    assert joint.pair(read(69), empty, 76)["joint"]
    assert not joint.pair(read(68), empty, 76)["held"]
    d, t = take(69)
    d["frames"][52][3] = 1.17
    assert not joint.pair(joint.score(d["frames"], t), empty, 76)["held"]
    with pytest.raises(ValueError):
        joint.pair(read(76), read(0), 76)
    with pytest.raises(ValueError):
        joint.pair(read(76), empty, 104)


def test_negative_errors_are_not_erased_by_lateness():
    for when in [0, 15, 128, 151]:
        d = joint.pair(read(76, false=[when], slot_ms=41), read(None), 76)
        assert d["held"] and d["clear_control"] and not d["joint"]
        assert d["hold"]["pre"] == int(when < 16) and d["hold"]["post"] == int(when >= 128)
    d = joint.pair(read(76), read(None, slot_ms=400, false=[121]), 76)
    assert d["held"] and not d["clear_control"] and not d["unbroken"]


def test_queue_counts_stall_before_hold():
    d, t = take(76, slot_ms=40)
    d["frames"][51][8] = 41
    x = joint.pair(joint.score(d["frames"], t), read(None), 76)
    assert x["joint"] and x["timely"] and not x["queued"]
    d["frames"][52][8] = 39
    assert joint.pair(joint.score(d["frames"], t), read(None), 76)["queued"]


def test_two_targets_share_one_control_but_one_block():
    rows = []
    block = 896
    for channel in joint.transport.CHANNELS:
        for panel in joint.transport.PANELS:
            obs, truth = take(None if panel == "empty" else 76)
            rows.append(
                dict(
                    block=block,
                    channel=channel,
                    case=panel,
                    event=joint.pulse_scene.event(block),
                    truth=truth,
                    data={m: deepcopy(obs) for m in joint.pulse_study.ARMS},
                )
            )
    first = joint.pulse_study.ARMS[0]
    rows[0]["data"][first] = take(None, false=[50])[0]
    result = joint.panels(rows, [block])
    assert result[first]["all"]["held"] == 4 and result[first]["all"]["joint"] == 2
    assert result[first]["blocks"]["joint"] == 0
    assert result[joint.pulse_study.ARMS[-1]]["blocks"]["joint"] == 1
    with pytest.raises(ValueError):
        joint.panels(rows + [rows[1]], [block])
    rows[1]["data"][first]["calibration"] = "wrong"
    with pytest.raises(ValueError):
        joint.panels(rows, [block])
