"""Disjoint second study after sensor-fixed testing failed under partial echoes.

Keep the first study intact. Each rule sees the same 64 samples and 625 spatial
candidates. All three readouts share the same three response maps. No optimizer,
no test-set calibration. The data generator does not enter the decision rule.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from hiddenlight.parallax import _dictionary, _observation, _scores, require_distinct, shifted
from hiddenlight.recording import canonical, digest

from ..report import BASE, save_report
from .scene import acquire, clean_truth, world
from .study import fingerprint, procedure

CAL = range(1_310_000, 1_310_650)
TEST = range(1_650_000, 1_651_600)
DX = 0.16
ALPHA = 0.01
METHODS = ("persistence", "fixed", "composite")
NULLS = ("blank", "device", "half")
ECHO = {"device": 0.0, "half": 0.5, "between": 0.25, "near": 0.85, "object": 1.0}
FROZEN = BASE / "tolerance-gates.json"


def signature():
    return digest([procedure(), Path(__file__).read_text()])


class Maps:
    """Profile three possible responses to the same 16 cm displacement."""

    def __init__(self, first):
        if not first.session.endswith("-a"):
            raise ValueError("expected the first observation")
        self.first = first
        self.grid = first.geometry.grid()
        self.g = first.geometry
        self.t = first.settings
        self.matrices = []
        for delta in (0, DX / 2, DX):
            pose = replace(self.g, screen_x=self.g.screen_x - delta)
            self.matrices.append(_dictionary(pose, self.t, self.grid - [delta, 0])[0])
        require_distinct(first)
        y, self.fit = _observation(first)
        self.primary = _scores(self.matrices[0], y)

    def read(self, second):
        if (
            second.session != self.first.session[:-1] + "b"
            or second.frames[0].t_ns <= self.first.frames[-1].t_ns
        ):
            raise ValueError("use an independent follow-up from the same episode")
        second.require(self.t, shifted(self.g, DX))
        require_distinct(self.first, second)
        y, fit = _observation(second)
        if fit == self.fit:
            raise ValueError("calibrate at both stations")
        s = [_scores(m, y) for m in self.matrices]
        power = np.maximum(0, self.primary) ** 2 + np.maximum(s, 0) ** 2
        i = int(power[2].argmax())
        persist = float(min(self.primary[i], s[2][i]))
        margins = power[2, i] - power[:2].max(axis=1)
        ratios = np.sign(margins) * np.sqrt(np.abs(margins))
        return dict(
            xy=self.grid[i].tolist(),
            persistence=persist,
            fixed=float(min(persist, ratios[0])),
            composite=float(min(persist, ratios.min())),
            view=fingerprint(second),
        )


def experiment(seed, calibration):
    scene = world(seed)
    first = acquire(scene)
    blank = acquire(scene, plain=True)
    p = Maps(first)
    q = Maps(blank)
    data = dict(seed=seed, first=fingerprint(first), empty=fingerprint(blank))
    data["blank"] = q.read(acquire(scene, DX, plain=True))
    for key, rho in ECHO.items():
        if not calibration or key in NULLS:
            data[key] = p.read(acquire(scene, DX, rho=rho))
    if not calibration:
        data["truth"] = clean_truth(scene).tolist()
        # A room-fixed alternative is exactly the same exposure law.
        # No separate Monte Carlo uncertainty should be attributed to its label.
    return data


def gates(calibration):
    if [r["seed"] for r in calibration] != list(CAL):
        raise ValueError("incomplete calibration")
    n = len(CAL)
    rules = {}
    for method in METHODS:
        worst = [max(r[k][method] for k in NULLS) for r in calibration]
        rules[method] = {"threshold": sorted(worst)[-2], "maxima_sha256": digest(worst)}
    risk = (1 - ALPHA) ** n + n * ALPHA * (1 - ALPHA) ** (n - 1)
    return dict(
        procedure=signature(),
        coverage_null=list(NULLS),
        rules=rules,
        calibration_n=n,
        order=n - 1,
        strict=True,
        alpha=ALPHA,
        failure_limit_one=risk,
        failure_limit_simultaneous=risk * len(METHODS),
    )


def read(path, seed, tag):
    data = json.loads(path.read_bytes())
    if (
        data["procedure"] != tag
        or data["row"]["seed"] != seed
        or digest(data["row"]) != data["hash"]
    ):
        raise ValueError("mismatched saved episode")
    return data["row"]


def run(stage, out):
    tag = signature()
    calibrate = stage == "calibrate"
    if not calibrate:
        references = [read(out / "calibrate" / f"{i}.json", i, tag) for i in CAL]
        if gates(references) != json.loads(FROZEN.read_bytes()):
            raise ValueError("frozen cutoffs do not match calibration draws")
    folder = out / stage
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for j, i in enumerate(CAL if calibrate else TEST):
        path = folder / f"{i}.json"
        if not path.exists():
            r = experiment(i, calibrate)
            with path.open("xb") as f:
                f.write(canonical(dict(procedure=tag, row=r, hash=digest(r))))
        rows.append(read(path, i, tag))
        if j % 25 == 0:
            print(j + 1, i, flush=True)
    if calibrate:
        save_report(out / "gates.json", gates(rows))
    print("finished", len(rows), stage)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "test"))
    p.add_argument("--out", type=Path, default=Path("work/tolerance"))
    args = p.parse_args()
    run(args.stage, args.out)
