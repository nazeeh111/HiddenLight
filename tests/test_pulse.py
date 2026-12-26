"""Checks on development exposures only. The test schedule stays unseen."""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace

import numpy as np
import pytest

from experiments import families, family_study, pulse, pulse_pilot, pulse_scene, pulse_study
from experiments.fast import pulse as native
from hiddenlight import calibrate


@pytest.fixture(scope="module")
def example():
    c, k, rec, y = next(pulse_scene.draws(902))
    assert c == "linear" and k == "empty"
    basis = family_study.basis_from(json.loads(family_study.FREEZE.read_bytes()))
    return rec, basis, y


def test_low_rank_identity_and_partial_projection(example):
    rec, basis, _ = example
    cal = calibrate(rec.frames[:24], rec.frames[24:48], rec.settings, rec.geometry)
    shapes = families.templates(rec.geometry, rec.settings, cal)
    ev = pulse.SelectiveEvidence(shapes, cal, basis, rec.frames[:48], "contrast-check")
    explicit = pulse.normalize(families._rows(shapes.reshape(624, 16, 26)) / ev.scale)
    # Inject large bins so that recovering the unclipped score matters.
    y = rec.frames[90].hist[:, 22:] - ev.background
    y[0, 7] += 300
    y[4, 18] -= 300
    raw = families._rows(y).ravel()
    z = ev.remove(y).ravel() / ev.scale.ravel()
    assert np.abs(z).max() > 8
    score = ev.templates @ z.clip(-8, 8)
    actual = ev.recover(raw, z, score)
    np.testing.assert_allclose(actual, explicit @ (raw / ev.scale.ravel()), atol=2e-5, rtol=0)
    j = 17
    q = ev.q[j]
    np.testing.assert_allclose(q @ q.T, np.eye(4), atol=1e-10)
    projected = ev.templates - (ev.templates @ q.T) @ q
    desired = pulse.normalize(projected) @ z.clip(-8, 8)
    efficient = (score - ev.overlap[j] @ (q @ z.clip(-8, 8))) * ev.gain[j]
    np.testing.assert_allclose(efficient, desired, atol=2e-5, rtol=0)


def test_panel_competition_and_basis_lock():
    s = pulse.Selector(np.zeros((12, 675)), "contrast-check")
    impulse = np.zeros(675)
    impulse[2], impulse[52] = 30, 35
    assert s.select(48) and s.first == -1
    s.remember(impulse)
    assert s.select(49) and s.first == -1
    impulse[52] = 0
    s.remember(impulse)
    assert s.select(50) and (s.first, s.index) == (50, 2)
    for i in range(51, 54):
        s.remember(impulse)
        s.select(i)
    impulse[19] = 1000
    s.remember(impulse)
    assert not s.select(54) and s.index == 2


def test_selection_precedes_the_sample_and_clocks_are_checked(example):
    rec, basis, _ = example
    refs = rec.frames[:48]
    altered = list(refs)
    altered[5] = replace(altered[5], t_ns=altered[5].t_ns + 10_000_000)
    with pytest.raises(ValueError):
        pulse.Readout(rec.settings, rec.geometry, altered, basis, "contrast-check")
    reader = pulse.Readout(rec.settings, rec.geometry, refs, basis, "contrast-check")
    f = rec.frames[48]
    with pytest.raises(ValueError):
        reader.update(rec.frames[49])
    hist = f.hist.copy()
    hist[:, 22:] += np.rint(240 * pulse.pulse_bank()[7, 0]).astype(np.int32)
    reader.update(replace(f, hist=hist))
    assert reader.evidence.selector.index == -1
    reader.update(rec.frames[49])
    assert reader.evidence.selector.first == 49


def test_native_pilot_vs_direct_and_streaming_scores(tmp_path, example):
    if sys.platform not in ("darwin", "linux") or not shutil.which(
        "clang++" if sys.platform == "darwin" else "c++"
    ):
        pytest.skip("optional C++17 optical experiment")
    rec, basis, y = example
    lib, _ = native.build(tmp_path)
    slots = native.measure(
        lib, rec.settings, rec.geometry, rec.frames[:48], rec.frames[48:], basis, "contrast-check"
    )
    assert not slots["agreement"]["discrepancies"]
    assert max(slots["agreement"]["max_abs"]) < 1e-4
    watch = pulse_pilot.traces(rec, basis)["raw-contrast"]
    oracle = list(pulse_pilot.choices(watch, 7, 0))
    np.testing.assert_allclose(slots["selections"], oracle, atol=1e-4, rtol=0)
    assert slots["selections"][-1][1] > 48 + pulse_scene.event(902)["onset"]
    pulse_study.check_readout(slots, y, "contrast-check")
    slots["selections"][-1] = [-1, -1, 0.0]
    with pytest.raises(ValueError, match="reset"):
        pulse_study.check_readout(slots, y, "contrast-check")


def test_rotation_and_matched_denominators():
    assert not set(pulse_study.TEST) & set(pulse_pilot.BLOCKS)
    for i in range(8):
        group = [b for b in pulse_study.TEST if b % 8 == i]
        for method in pulse.OPTIONS:
            assert sorted(
                pulse_study.order(b, "first", "diffuse").index(method) for b in group
            ) == list(range(5))
    for i in pulse_pilot.BLOCKS:
        e = pulse_scene.event(i)
        if e["condition"] in pulse_study.TEST_WINDOW:
            assert 52 <= e["onset"] and e["onset"] + 36 <= 128
        lamp, source = pulse_scene.lighting(e)
        assert bool(lamp.any()) == e["lamp"] and bool(source.any()) == e["pulse"]


def test_radius_at_pilot_probability_boundary(tmp_path):
    """Float32 accumulation previously picked adjacent radius steps in block 899."""
    if sys.platform not in ("darwin", "linux") or not shutil.which(
        "clang++" if sys.platform == "darwin" else "c++"
    ):
        pytest.skip("optional C++17 optical experiment")
    rec = next(rec for c, k, rec, _ in pulse_scene.draws(899) if (c, k) == ("linear", "retrace"))
    basis = family_study.basis_from(json.loads(family_study.FREEZE.read_bytes()))
    lib, _ = native.build(tmp_path)
    run = native.measure(
        lib, rec.settings, rec.geometry, rec.frames[:48], rec.frames[48:183], basis, "fixed"
    )
    assert not run["agreement"]["discrepancies"]
    assert run["agreement"]["max_abs"][2] < 1e-4
    assert run["frames"][-1][0] == 182 and run["frames"][-1][1] == "tracking"
