from dataclasses import replace

import numpy as np
import pytest

from experiments.paired.scene import acquire, world
from experiments.paired.study import affinity, episode, procedure
from hiddenlight.parallax import POLICY, confirm, contrast, plan


def test_identical_anchors_and_new_exposures():
    w = world(10)
    a = acquire(w, rho=1.0)
    assert acquire(w, rho=0.0).dumps() == a.dumps()
    p = plan(a)
    same = acquire(w, 0.0)
    assert same.dumps() != a.dumps()
    assert same.dumps() == acquire(w, 0.0, rho=0.0).dumps()
    assert contrast(p, same, 0.0).score == 0
    target = acquire(w, p.offset)
    echo = acquire(w, p.offset, rho=0.0)
    assert target.dumps() != echo.dumps()
    assert confirm(p, target)["state"] == "supported"
    assert confirm(p, echo)["state"] == "insufficient"
    assert confirm(p, target)["position_m"] is not None
    with pytest.raises(ValueError, match="new exposure"):
        contrast(p, a)
    with pytest.raises(ValueError, match="matching recording"):
        contrast(p, same)
    with pytest.raises(ValueError):
        contrast(p, replace(target, settings=replace(target.settings, start=10)))


def test_world_fixed_equivalence_and_frozen_design():
    import json

    sample = episode(15, False)
    assert sample["target"]["adaptive"] == sample["world"]
    assert sample["overlap"]["1.0"] == 1.0
    assert affinity(np.array([30]), np.array([31])) < 1
    assert json.loads(POLICY.read_text())["procedure"] == procedure()


def test_never_use_raw_burst_without_references():
    w = world(10)
    with pytest.raises(ValueError):
        plan(acquire(w).prefix(31))
    from hiddenlight import demo

    with pytest.raises(ValueError):
        plan(demo("stop"))


def test_builtin_exhibit_uses_actual_exposures():
    from hiddenlight.challenge import exhibit, view_pair

    display = exhibit()
    tw = display["cases"]["twin"]
    target = display["cases"]["target"]
    assert target["decision"] == tw["decision"]
    assert display["cases"]["echo"]["decision"]["position_m"] is None
    assert display["cases"]["repeat"]["decision"]["position_m"] is None
    assert target["decision"]["state"] == "supported"
    for case in ("target", "twin", "echo", "repeat"):
        first, second = view_pair(case)
        assert first.first.source == second.source == "simulation"
        assert second.session.endswith("-b")
        assert first.first.frames[-1].t_ns < second.frames[0].t_ns
