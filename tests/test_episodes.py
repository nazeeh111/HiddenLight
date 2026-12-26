import math
import shutil
import sys

import numpy as np
import pytest

from experiments.fast import episodes
from hiddenlight import Geometry, analyze, demo
from hiddenlight.simulate import _path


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


def test_same_room_holds_counted_separately(monkeypatch):
    # Exercise aggregation with a small explicit truth table for both strengths.
    monkeypatch.setattr(episodes, "verify_cross", lambda _: None)
    tag = episodes.fingerprint()
    rows = []
    for room, k in episodes.schedule():
        occupied = k != "empty"
        hit = k == "hold-65"
        offset = np.random.default_rng(44000 + room).uniform(-0.035, 0.035)
        label = _path(46, "carry", offset)[0]
        probe = int(np.linalg.norm(Geometry().grid() - label, axis=1).argmin())
        frames = [[0, 0, 46], [1, 1, 1500]] if hit else [[0, 0, 1546]]
        rows.append(
            dict(
                block=room,
                case=k,
                compiler="test",
                protocol=tag,
                reference=str(room),
                references=[24, 24],
                hz=25,
                inputs=f"{room}/{k}",
                target=label.tolist() if occupied else None,
                entry=[_path(t, "carry", offset)[0].tolist() for t in range(12, 46)]
                if occupied
                else [],
                max_accumulated=14.0 if hit else 0.0,
                evidence=[[14.0, probe]] * 1500 if hit else [],
                spans=frames,
                emissions=[[i, *label, 0.025] for i in range(46, 1546)] if hit else [],
            )
        )
    summary = episodes.summarize(rows, {"compiler": "test"})
    for method in summary["methods"].values():
        assert method["empty_takes"] == 300
        levels = method["positive_by_level"]
        assert levels["hold-65"]["episodes"] == levels["hold-100"]["episodes"] == 30
        assert levels["hold-65"]["retained"] == 45000
        assert levels["hold-100"]["retained"] == 0
        assert levels["hold-65"]["jointly_successful"] == 30
        assert levels["hold-100"]["jointly_successful"] == 0


def test_fabricated_confirmation_fails_below_threshold():
    from experiments.report import BASE, unpack

    row = next(
        v for v in unpack(BASE / "episodes.jsonl.gz") if v["block"] == 489 and v["case"] == "empty"
    )
    assert row["max_accumulated"] < episodes.rule.BOUNDARY
    span = next(span for span in row["spans"] if span[0] == 1)
    span[1] = 1
    with pytest.raises(ValueError, match="below the evidence boundary"):
        episodes.decode(row)


def test_a_high_score_elsewhere_cannot_authorize_another_frame():
    from experiments.report import BASE, unpack

    row = next(v for v in unpack(BASE / "episodes.jsonl.gz") if v["case"] == "hold-100")
    j = next(j for j, (score, _) in enumerate(row["evidence"]) if score < episodes.rule.BOUNDARY)
    index = row["emissions"][j][0]
    t = 0
    for span in row["spans"]:
        if t <= index < t + span[2]:
            span[1] = 1
            break
        t += span[2]
    with pytest.raises(ValueError, match="prior location"):
        episodes.decode(row)


def test_stationary_truth_is_computed_from_session_seed():
    from experiments.report import BASE, unpack

    row = next(v for v in unpack(BASE / "episodes.jsonl.gz") if v["case"] == "hold-65")
    row["target"][0] += 0.001
    with pytest.raises(ValueError, match="programmed entry or stop"):
        episodes.decode(row)
