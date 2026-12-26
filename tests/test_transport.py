"""Physical consistency and information-flow checks for the second simulator."""

from dataclasses import replace

import numpy as np
import pytest

from experiments import transport as t
from experiments import transport_study as study
from experiments.report import benchmark_hash
from hiddenlight import calibrate
from hiddenlight.model import Bank


def test_visible_tile_integration_and_direct_occlusion():
    r = t.room(189)
    relay = t.Relay(r)
    x, z = r.start
    wall, area, _, _ = relay.tiles(np.array([[x, 0, z], [x, 0, 0.48]]))
    # Check the screen intersection independently of the bound used for quadrature.
    crossing = z * (r.pose.screen_x - wall[0, :, 0]) / (x - wall[0, :, 0])
    assert (crossing[area[0] > 0] < r.pose.screen_z).all()
    assert 0 < area[0].sum() < area[1].sum()
    assert np.allclose(area[1], relay.tiles()[1])
    with pytest.raises(ValueError, match="direct path"):
        relay.target((0.28, 0.24))
    assert np.allclose(relay.direct.sum(axis=1), r.direct[:, 0])
    for endpoint in (r.start, r.end):
        retrace, diffuse = relay.target(endpoint)
        for signal in (retrace, diffuse):
            assert signal.shape == (16, t.BINS) and signal.min() >= 0 and signal.sum() > 0
        assert not np.allclose(retrace / retrace.sum(), diffuse / diffuse.sum())


def test_first_arrival_probability_and_light_order():
    light = np.array([[0, 800, 820, 3400], [0, 800, 0, 3400], [0, 0, 0, 0]], dtype=float)
    probs = t.probabilities(light)
    assert np.isfinite(probs).all() and probs.min() >= 0
    assert (probs[:, 0] == 0).all()
    assert probs[0, 1] == probs[1, 1] and probs[0, -1] < probs[1, -1]
    assert np.allclose(probs.sum(axis=1), -np.expm1(-light.sum(axis=1) / t.CYCLES))
    # Signed ambient subtraction and the no-detection outcome are retained.
    counts, aux = t.readout(
        np.zeros((16, t.BINS)), np.full((16, 1), 15.0), "first", np.random.default_rng(123)
    )
    assert (counts == -aux[:, None]).all() and counts.min() < 0


def test_integrated_clock_and_fractional_splat():
    mass = np.ones((1, 16))
    result = t.pulse_bins(mass * 25.25, mass, np.arange(16), np.array([1.0]))
    assert np.allclose(result.sum(axis=1), 1.0)
    assert (result[:, 25] == 0.75).all() and (result[:, 26] == 0.25).all()


def test_matched_references_and_synthetic_setting_changes():
    rows = list(t.synthesize(189))
    assert len(rows) == 6
    assert len({benchmark_hash(r) for _, _, r, _ in rows}) == 6
    for i in (0, 3):
        _, _, a, absent = rows[i]
        _, _, b, true = rows[i + 1]
        _, _, c, diffuse = rows[i + 2]
        assert true == diffuse and all(not y[1] for y in absent)
        assert [j[0] for j in true] == list(range(48, 48 + t.END))
        assert sum(j[4] == "stationary" for j in true) == t.EXIT - t.HOLD
        assert a.prefix(48).dumps() == replace(b.prefix(48), session=a.session).dumps()
        assert c.profile == b.profile == a.profile
        assert not np.array_equal(b.frames[120].hist, c.frames[120].hist)
    with pytest.raises(ValueError, match="matching recording"):
        rows[0][2].require(rows[3][2].settings)
    rec = rows[0][2]
    cal = calibrate(rec.frames[:24], rec.frames[24:48], rec.settings, rec.geometry)
    bank = Bank(rec.geometry, rec.settings, cal, True)
    a, b = (study.dictionary(bank, rec.geometry, rec.settings, m) for m in (0.0, 0.5))
    assert a.shape == b.shape == bank.templates.shape and not np.allclose(a, b)
    assert np.allclose(np.linalg.norm(b, axis=1), 1)
    assert set(study.PILOT).isdisjoint(study.TEST)
    assert 189 not in study.TEST and 189 not in study.PILOT


def test_ideal_retrace_returns_incident_power_to_the_same_cell():
    # Integrate incident flux on a one-node panel independently. The result in
    # each zone should only be attenuated by the final wall-to-camera factor.
    r = t.room(189)
    relay = t.Relay(r, panel_order=1)
    for x, z in [r.start, r.end]:
        point = np.array([[x, r.height, z]])
        wall, area, tx, rx = relay.tiles(point)
        ray = point[:, None, :] - wall
        d2 = (ray**2).sum(axis=2)
        face = np.maximum(0, ray[0, :, 0] * np.sin(r.yaw) + z * np.cos(r.yaw))
        incident = area * r.pose.wall_m / tx**3 * z * face / d2**2
        expected = np.bincount(relay.zone, (incident * r.pose.wall_m / rx**3).ravel())
        directional, _ = relay.target((x, z))
        np.testing.assert_allclose(
            directional.sum(axis=1) / r.gain[:, 0], expected, rtol=1e-9, atol=1e-13
        )


def test_transmit_zone_bias_does_not_shift_another_receiver():
    centre = np.array([[41.0, 42.0, 39.0]])
    path = np.array([[56.0, 52.0, 50.0]])
    before = study.path_delay(centre, path, 1)
    assert before[0, 0] == 39.0 and before[0, 1] == 42.0
    centre[0, 1] += 0.75
    assert np.allclose(study.path_delay(centre, path, 1) - before, [[0.0, 0.75, 0.0]])


def test_optical_study_pins_aggregation(monkeypatch):
    from pathlib import Path

    tag = study.fingerprint()
    read = Path.read_text

    def change(path, *args, **kw):
        return (
            read(path, *args, **kw).replace("83413", "80122")
            if path.name == "transport_report.py"
            else read(path, *args, **kw)
        )

    monkeypatch.setattr(Path, "read_text", change)
    assert study.fingerprint() != tag


def test_compute_order_rotates_within_each_cell():
    from collections import Counter

    for channel in t.CHANNELS:
        for case in t.PANELS:
            first = [study.ordered(i, channel, case)[0] for i in study.TEST]
            assert set(Counter(first).values()) == {6}
            for offset in range(4):
                assert set(first[offset::4]) == set(study.METHODS)
