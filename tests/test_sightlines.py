import json
from pathlib import Path

import numpy as np

from experiments.sightlines import check, segment
from hiddenlight import Geometry

ROOT = Path(__file__).resolve().parents[1]


def test_top_view_hides_points_but_preserves_relay_paths():
    g = Geometry(**json.loads((ROOT / "docs/survey.json").read_text())["geometry"])
    result = check(g, g.grid())
    assert result["points"] == 625
    assert result["no_relay"] == result["direct_clear"] == 0
    assert result["relay_min"] == 4 and result["min_direct_margin_m"] > 0.047
    assert result == json.loads((ROOT / "results/sightlines.json").read_text())["proposed_grid"]
    assert check(g, [[0.84, 0.69], [0.50, 0.87]])["direct_clear"] == 0


def test_screen_crossing_requires_intersection_and_valid_depth():
    g = Geometry()
    assert np.isnan(segment(0, 0.78, 0, 0.9, 0.27))
    assert np.isnan(segment(0, 0.78, 0.20, 0.9, 0.27))
    assert check(g, [[0.2, 0.6], [0.3, 0.2]])["direct_clear"] == 2
    assert np.isclose(segment(0, 0.78, 0.84, 0.69, 0.27), 0.78 - 0.09 * 0.27 / 0.84)
