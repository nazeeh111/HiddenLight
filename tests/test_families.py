"""Causality, resource and evidence checks on development inputs only."""

import json
from dataclasses import replace

import numpy as np
import pytest

from experiments import families as f
from experiments import family_study as study
from experiments import transport as sim
from hiddenlight import Geometry, calibrate


def test_motion_conserves_mass_and_allows_changes_of_path():
    rng = np.random.default_rng(8921)
    for n in (312, 624):
        vector = rng.random(n)
        vector /= vector.sum()
        moved = f.move(vector)
        assert np.all(moved >= 0) and moved.sum() == pytest.approx(1)
        assert np.allclose(f.move(np.ones(n) / n), np.ones(n) / n)
    one = np.zeros(624)
    one[0] = 1
    shifted = f.move(one)
    assert 0 < shifted[312:].sum() < 0.01


def test_supported_position_needs_history_and_current_evidence():
    before = (0.96, 4.0, 0.6, 0.9, 0.06, 1.0, 0.0)
    guard = f.Coherence()
    for _ in range(3):
        assert guard.decide(before)[2:] == (None, None, None)
    assert guard.decide(before)[0] == "tracking"
    assert guard.decide((0.21, *before[1:]))[2:] == (None, None, None)
    assert guard.decide(before)[0] == "tracking"
    assert guard.decide((0.96, 4.0, 0.95, 0.9, 0.06, 1.0, 0.0))[2:] == (None, None, None)


def test_posterior_matches_two_independent_first_frame_likelihoods():
    belief = f.Filter(Geometry(), True)
    scores = np.linspace(-3.0, 4.0, 624)
    result = belief.step(scores)
    likelihood = np.exp(3.5 * scores - 3.5**2 / 2)
    expected = 0.05 * likelihood.mean() / (0.95 + 0.05 * likelihood.mean())
    assert result[0] == pytest.approx(expected)
    assert np.allclose(belief.p, likelihood / likelihood.sum())
    assert result[5] == pytest.approx(belief.p[312:].sum())


def test_basis_is_learned_only_on_prescribed_pilot_records():
    with pytest.raises(ValueError, match="pilot"):
        study.learn([])
    with pytest.raises(ValueError, match="pilot"):
        study.learn([(i, c, None) for i in range(11, 15) for c in sim.CHANNELS])


def test_no_signal_leaks_from_suffix_or_program():
    _, _, a, _ = next(sim.synthesize(188))
    first = a.frames[48]
    refs = a.frames[:48]
    cal = calibrate(refs[:24], refs[24:], a.settings, a.geometry)
    shapes = f.templates(a.geometry, a.settings, cal)
    assert shapes.shape == (2, 312, 16, 26)
    assert np.allclose(shapes.sum(axis=(2, 3)), 1)
    for split in (True, False):
        score = f.Evidence(shapes, cal, None, split).scores(first)
        assert score.shape == ((624,) if split else (312,))
    # Changing unrelated metadata or a later value cannot alter the prefix.
    modified = replace(a.frames[55], hist=a.frames[55].hist + 70)
    b = replace(a, session="counterfactual", frames=(*a.frames[:55], modified, *a.frames[56:]))
    arow = study.measure(a.prefix(55), "common-split", None)
    brow = study.measure(b.prefix(57), "common-split", None)
    assert arow["proposals"] == brow["proposals"][:7]
    assert [x[:-2] for x in arow["frames"]] == [x[:-2] for x in brow["frames"][:7]]
    pipeline = f.Readout(a.settings, a.geometry, refs, None, True)
    with pytest.raises(ValueError, match="consecutive"):
        pipeline.update(a.frames[49])
    with pytest.raises(ValueError, match="consecutive"):
        pipeline.update(replace(first, issue="gap", hist=None, distance_mm=None, ambient=None))


def test_frozen_basis_has_no_silent_mutations():
    pilot = json.loads(study.FREEZE.read_bytes())
    basis = study.basis_from(pilot)
    assert basis.shape == (5, 416)
    pilot["model"]["basis"][0][0] += 0.00001
    with pytest.raises(ValueError, match="frozen"):
        study.basis_from(pilot)
