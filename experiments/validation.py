"""Prospective offline check on entirely new parameters after a held-out failure."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from hiddenlight import content_id, reconstruct, simulate

from .design import DRIFTS
from .report import save_report


def run():
    rows = []
    for room in range(61, 69):
        for drift_id, drift in enumerate(DRIFTS):
            for case in ("stop", "empty"):
                seed = 50_000 + room * 10 + drift_id
                rec, ref = simulate(case, seed, room=room, obj=room, drift=drift)
                label = ref[124]
                assert len({(x.present, x.x, x.z) for x in ref[124:173]}) == 1
                item = dict(
                    room=room,
                    seed=seed,
                    drift=drift,
                    case=case,
                    input=content_id(rec),
                    truth=[label.x, label.z] if label.present else None,
                )
                for method in ("projected", "column-min"):
                    r = reconstruct(rec, 124, 172, threshold=6.0, estimator=method)
                    item[method] = r.summary()
                rows.append(item)
        print(room, flush=True)
    summary = {}
    for m in ("projected", "column-min"):
        err = [
            float(np.linalg.norm(np.array(r[m]["estimate_m"]) - r["truth"]))
            for r in rows
            if r["truth"] and r[m]["estimate_m"]
        ]
        summary[m] = dict(
            localized=sum(v <= 0.15 for v in err),
            p90=float(np.quantile(err, 0.9)) if err else None,
            false=sum(1 for r in rows if not r["truth"] and r[m]["estimate_m"]),
        )
    return dict(
        scope="new simulation after offline failure",
        controls=40,
        positive=40,
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        summary=summary,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("work/validation.json"))
    save_report(p.parse_args().out, run())
