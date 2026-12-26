"""Independent top-view intersection checks for the proposed survey and simulations.

These tests concern straight rays between the nominal sensor, relay centers and
sampled object points. They do not ray-trace spot area or model sensor optics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hiddenlight import Geometry

from .bench import ROOT
from .design import trials
from .paired import study, tolerance
from .paired.scene import world
from .report import save_report

SCREEN_END = 1.25


def segment(x0, z0, x1, z1, wall):
    """Depth at the screen plane, or NaN if the open segment never crosses it."""
    x0, z0, x1, z1 = np.broadcast_arrays(x0, z0, x1, z1)
    dx = x1 - x0
    f = np.divide(wall - x0, dx, where=dx != 0, out=np.zeros_like(dx, dtype=float))
    return np.where((f > 0) & (f < 1), z0 + f * (z1 - z0), np.nan)


def check(g, points, sensor=0.0):
    x, z = np.array(points).T
    u = g.spots()[:, 0] + sensor
    block = g.screen_x

    def intercepted(crossing):
        return (crossing >= g.screen_z) & (crossing <= SCREEN_END)

    direct = segment(sensor, g.wall_m, x, z, block)
    access = ~intercepted(segment(sensor, g.wall_m, u, 0, block))
    paths = ~intercepted(segment(u, 0, x[:, None], z[:, None], block))
    counts = (access & paths).sum(axis=1)
    margins = np.minimum(direct - g.screen_z, SCREEN_END - direct)
    return dict(
        points=len(x),
        direct_clear=int((~intercepted(direct)).sum()),
        min_direct_margin_m=round(float(margins.min()), 6) if np.isfinite(margins).all() else None,
        relay_min=int(counts.min()),
        relay_max=int(counts.max()),
        no_relay=int((counts == 0).sum()),
        unreachable_wall_spots=int((~access).sum()),
    )


def combine(rows):
    margins = [r["min_direct_margin_m"] for r in rows]
    return dict(
        points=sum(r["points"] for r in rows),
        direct_clear=sum(r["direct_clear"] for r in rows),
        no_relay=sum(r["no_relay"] for r in rows),
        min_direct_margin_m=min(margins) if None not in margins else None,
        relay_min=min(r["relay_min"] for r in rows),
        relay_max=max(r["relay_max"] for r in rows),
        max_unreachable_wall_spots=max(r["unreachable_wall_spots"] for r in rows),
    )


def patch(seed):
    w = world(seed)
    # All nine surface samples share three top-view locations.
    line = np.array([-0.5, 0, 0.5]) * w.size
    return w.geom, np.column_stack((w.x + np.cos(w.tilt) * line, w.z + np.sin(w.tilt) * line))


def run():
    g = Geometry(**json.loads((ROOT / "docs/survey.json").read_bytes())["geometry"])
    bench = check(g, g.grid())
    one = []
    for t in trials("test"):
        if t.case == "stop":
            rec, labels = t.inputs()
            pts = [[v.x, v.z] for v in labels if v.present]
            one.append(check(rec.geometry, pts))
    print("single view checked", flush=True)
    primary = [patch(i) for i in study.TEST]
    second = [patch(i) for i in tolerance.TEST]

    def summarize(group, offsets):
        return {str(dx): combine([check(g, p, dx) for g, p in group]) for dx in offsets}

    return dict(
        scope="nominal top-view geometry, no physical survey",
        assumed_screen_end_m=SCREEN_END,
        proposed_grid=bench,
        one_view_targets=combine(one),
        finite_patch=summarize(primary, (-0.16, 0.0, 0.16)),
        partial_echo_study_targets=summarize(second, (0.0, 0.16)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=Path("work/sightlines.json"), type=Path)
    args = p.parse_args()
    result = run()
    save_report(args.out, result)
    print(result)
