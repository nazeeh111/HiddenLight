import json

import numpy as np

from experiments import family_study as fit
from experiments import generalization as shift
from experiments import transport as sim


def test_new_basis_contains_previously_trained_span_and_no_occupancy_labels():
    orig = fit.basis_from(json.loads(fit.FREEZE.read_bytes()))
    wide = shift.expand(orig)
    assert wide.shape[1] == 416 and 5 < len(wide) <= 24
    assert np.allclose(wide @ wide.T, np.eye(len(wide)))
    assert np.allclose(orig @ wide.T @ wide, orig)
    assert set(shift.PILOT).isdisjoint(shift.BLOCKS)
    assert len(shift.BLOCKS) == 16
    table = [(*shift.parameters(i), sim.room(i).total) for i in shift.BLOCKS]
    assert len(set(table)) == 8 and all(table.count(k) == 2 for k in table)


def test_only_the_changed_suffix_is_redrawn():
    # A development block outside evaluation, with the same column-local program.
    i = 686
    assert i not in (*shift.PILOT, *shift.BLOCKS)
    a, b = sim.change(sim.room(i), sim.CHANGE)
    delta = shift.shifted_mean(i)
    assert not np.allclose(delta, b) and np.isclose(delta.sum(), b.sum())
    assert len(a) == 16
    cut = 48 + sim.CHANGE
    for channel, case, truth, rec, alt in shift.pairs(i):
        assert rec.settings == alt.settings and rec.geometry == alt.geometry
        assert rec.prefix(cut).dumps() == alt.prefix(cut).dumps()
        assert all(
            u.seq == v.seq and u.t_ns == v.t_ns and not np.array_equal(u.hist, v.hist)
            for u, v in zip(rec.frames[cut:], alt.frames[cut:], strict=True)
        )
        assert (case == "empty") == all(not y[1] for y in truth)
        assert channel in sim.CHANNELS
