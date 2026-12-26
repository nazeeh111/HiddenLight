import math
import shutil
import sys

import numpy as np
import pytest

from experiments.fast import episodes
from hiddenlight import analyze, demo


def test_monotone_independent_take_endpoint():
    assert episodes.one_side(0, 300, 0.05) == pytest.approx(1 - 0.05 ** (1 / 300))
    values = [episodes.one_side(i, 300, 0.05) for i in range(301)]
    assert all(a < b for a, b in zip(values, values[1:], strict=False))
    assert values[-1] == 1
    # For a common risk, the exact lower tail must be bounded by alpha.
    for k in (0, 1, 2, 10, 50, 90, 150, 199, 288, 299):
        p = values[k]
        observed = math.fsum(math.comb(300, j) * p**j * (1 - p) ** (300 - j) for j in range(k + 1))
        assert observed <= 0.05000001


def test_fixed_trials_have_no_overlap_and_paired_strengths():
    cases = list(episodes.schedule())
    assert len(set(cases)) == len(cases) == 360
    assert [i for i, k in cases if k == "empty"] == list(range(301, 601))
    for k in ("hold-65", "hold-100"):
        assert [i for i, m in cases if k == m] == list(range(301, 331))


@pytest.mark.skipif(
    sys.platform not in ("darwin", "linux")
    or not shutil.which("clang++" if sys.platform == "darwin" else "c++"),
    reason="optional native audit",
)
def test_compiled_prefix_clocks_and_emission_agree(tmp_path):
    lib, _ = episodes.build(tmp_path)
    rec = demo("post-exit")
    out = episodes.compute(lib, rec)
    assert np.array_equal(episodes.compute(lib, rec.prefix(112)), out[:64])
    for j, method in enumerate(("consensus", "predictive")):
        actual = analyze(rec, method=method)
        for expected, r in zip(actual.observations[48:], out, strict=True):
            assert episodes.native.STATES[int(r[j])] == expected.state
            if expected.x_m is not None:
                assert np.allclose(
                    r[2:5], [expected.x_m, expected.z_m, expected.radius_m], atol=1e-4, rtol=0
                )
    with pytest.raises(ValueError, match="intact"):
        episodes.compute(lib, demo("faults"))
