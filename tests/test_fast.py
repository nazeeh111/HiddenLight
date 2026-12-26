"""Compare the optional fixed-rate timing implementation with the causal reference."""

import shutil
import sys
from dataclasses import replace

import numpy as np
import pytest

from experiments.fast.run import Kernel, build, measure
from hiddenlight import demo, replay, simulate


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    compiler = "clang++" if sys.platform == "darwin" else "c++"
    if sys.platform not in ("linux", "darwin") or shutil.which(compiler) is None:
        pytest.skip("optional C++17 audit needs clang++ on macOS or c++ on Linux")
    return build(tmp_path_factory.mktemp("grid"))[0]


@pytest.mark.parametrize("method", ("consensus", "grid-check"))
def test_pilot_states_and_positions_match(lib, method):
    rec, _ = simulate("stop", 100104, room=1, obj=1, drift="local")
    _, rows = measure(lib, rec, method)
    python = replay(rec, method=method)
    for a, b in zip(rows, python[48:], strict=True):
        assert a[:2] == [b.seq, b.state]
        if b.state == "tracking":
            assert np.allclose(a[2:5], (b.x_m, b.z_m, b.radius_m), atol=1e-4)
        else:
            assert a[2:5] == [None, None, None]
        assert min(a[-2:]) >= 0


def test_no_readout_on_missing_corrupt_or_changed_input(lib):
    r = demo()
    with pytest.raises(ValueError):
        Kernel(lib, replace(r, source="device", clock="host-monotonic"), "consensus")
    model = Kernel(lib, r, "consensus")
    good = r.frames[48]
    bad = good.hist.copy()
    bad[:, 35] = r.settings.clip
    try:
        for f in (
            r.frames[49],
            replace(good, hist=good.hist[:, ::2]),
            replace(good, hist=bad),
            replace(good, hist=good.hist.astype(np.int64) + 2**32),
            replace(good, distance_mm=good.distance_mm + 80),
            replace(good, issue="gap", hist=None, ambient=None, distance_mm=None),
        ):
            with pytest.raises(ValueError):
                model.update(f)
        assert model.update(good)[0] == 48
    finally:
        model.close()
    with pytest.raises(ValueError):
        model.update(r.frames[49])


def test_fifo_accounts_for_previous_service_and_resets_at_take_boundary():
    from experiments.fast.report import queue_sensitivity

    def one_take(costs):
        return dict(
            frames=[
                [j, "tracking", "native", 0.84, 0.69, 0.1, 1, 9, c, 1] for j, c in enumerate(costs)
            ],
            truth=[[j, True, 0.84, 0.69, "stationary"] for j in range(len(costs))],
        )

    # 90 ms then 5 ms gives a second response at 55 ms even with a fast call.
    result = queue_sensitivity([one_take([90, 5, 5, 101]), one_take([5])])
    assert result["fifo_late_slots"] == 3
    assert result["fifo_timely"] == result["fifo_timely_stationary"] == 2
    assert result["no_backlog_timely_stationary"] == 3
