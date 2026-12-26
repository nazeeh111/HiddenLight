"""Check attribution at the exact onset, departure and window boundaries."""

from copy import deepcopy

import pytest

from experiments import pulse_scene, transport
from scripts.check_onset import direct_choices
from scripts.onset import tally


def recording(block, activation=None):
    e = pulse_scene.event(block)
    index = e["column"] * 17 + round(e["centre"]) - 39
    labels = list(transport.program(transport.room(block), "retrace"))
    frames = []
    selections = []
    for t, (seq, present, x, z, _) in enumerate(labels):
        frames.append([seq, "tracking" if present else "insufficient", "", x, z, 0, 1, 0, 40.0, 0])
        selected = activation is not None and t >= activation
        selections.append([index, 48 + activation, 8.0] if selected else [-1, -1, 0.0])
    return dict(
        block=block,
        case="retrace",
        truth=labels,
        event=e,
        data={"contrast-check": dict(frames=frames, selections=selections)},
    )


@pytest.mark.parametrize("block", range(896, 904))
def test_precise_event_timing(block):
    onset = pulse_scene.event(block)["onset"]
    r = recording(block, 128)
    d = tally([r], "contrast-check")
    assert d["before_slots"] == max(0, onset - 52)
    assert d["after_hits"] == 128 - max(onset, 52)
    assert d["window_hits"] == (36 if r["event"]["condition"] in ("both", "unlit") else 0)
    assert d["reclassified"] == abs(76 - max(52, onset))
    assert d["selection"]["before_exit"] == 0
    assert d["selection"]["final_first_after_exit"] == int(r["event"]["pulse"])
    assert d["wait_p95_ms"] == 0 and d["latency_p95_ms"] == 40
    r["event"]["onset"] += 1
    with pytest.raises(ValueError):
        tally([r], "contrast-check")


def test_final_choice_must_not_relabel_window_or_pre_exit():
    block = 902
    start = pulse_scene.event(block)["onset"]
    for t, window, held in [
        (start, 0, 0),
        (start + 35, 1, 1),
        (start + 36, 0, 1),
        (127, 0, 1),
        (128, 0, 0),
    ]:
        d = tally([recording(block, t)], "contrast-check")["selection"]
        assert (d["by_window_end"], d["before_exit"]) == (window, held)
    r = recording(block, start + 35)
    # An improved choice one update later cannot rescue the previous output.
    r["data"]["contrast-check"]["selections"][start + 35][0] += 17
    d = tally([r], "contrast-check")["selection"]
    assert d["by_window_end"] == 0 and d["before_exit"] == 1


def test_queue_wait_excludes_current_service():
    r = recording(902)
    r["data"]["contrast-check"]["frames"][0][8] = 81.0
    d = tally([r], "contrast-check")
    assert d["wait_p95_ms"] == 41 and d["latency_p95_ms"] == 81


def test_direct_readout_does_not_use_current_or_later_samples():
    import numpy as np

    values = np.zeros((12 + 152, 675))
    changed = deepcopy(values)
    changed[12 + 76, 4] = 100
    a, b = [list(direct_choices(x, "contrast-check")) for x in (values, changed)]
    assert a[:77] == b[:77] and b[77][:2] == [4, 48 + 77]
