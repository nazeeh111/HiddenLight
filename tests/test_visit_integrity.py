"""Adversarial consistency checks using copies of the public decision traces."""

import numpy as np
import pytest

from experiments.paired import report, study, tolerance, tolerance_report
from experiments.paired.scene import acquire, world
from experiments.report import BASE, unpack
from hiddenlight.parallax import _dictionary, plan, shifted


@pytest.mark.parametrize("second", [False, True])
def test_changing_seeded_coordinates_cannot_change_published_hit_count(second):
    name = "tolerance" if second else "paired"
    split = len(tolerance.CAL if second else study.CALIBRATION)
    rows = unpack(BASE / (name + ".jsonl.gz"))
    rows[split]["truth"] = rows[split + 1]["truth"]
    summarize = tolerance_report.summarize if second else report.summarize
    with pytest.raises(ValueError, match="seeded scene"):
        summarize(rows[:split], rows[split:])


def test_inconsistent_station_choice_fails_before_counting():
    rows = unpack(BASE / "paired.jsonl.gz")
    split = len(study.CALIBRATION)
    rows[split]["selected"] *= -1
    with pytest.raises(ValueError, match="selected action"):
        report.summarize(rows[:split], rows[split:])


def test_zero_followup_template_has_no_planning_utility():
    first = acquire(world(810022))
    p = plan(first)
    idx = np.argsort(p.primary)[-9:]
    g = first.geometry
    shapes, norm = _dictionary(shifted(g, -0.16), first.settings, g.grid()[idx] + [0.16, 0])
    assert np.count_nonzero(norm == 0) == 2
    assert not shapes[norm == 0].any()
    assert p.utilities[-0.16] == 0 and p.offset == 0.16
