"""Offline only. Rank a fixed, independently specified 49-slot interval."""

import argparse
import time
from pathlib import Path

import numpy as np

from hiddenlight import reconstruct

from .bench import frozen
from .design import DRIFTS, trials
from .report import save_report


def run():
    protocol = frozen()["protocol"]
    out = []
    for t in trials("test"):
        rec, truth = t.inputs()
        # The interval is fixed by the public event schedule, never by a prediction.
        a, b = 124, 172
        labels = truth[a : b + 1]
        assert len({(t.present, t.x, t.z) for t in labels}) == 1
        ref = labels[0]
        start = time.perf_counter_ns()
        result = reconstruct(rec, a, b, estimator="projected")
        elapsed = (time.perf_counter_ns() - start) / 1e6
        hit = result.estimate is not None
        err = (
            float(np.linalg.norm(np.array(result.estimate) - [ref.x, ref.z]))
            if hit and ref.present
            else None
        )
        out.append(
            dict(
                key=t.key,
                room=t.room,
                session=t.session,
                drift=t.drift,
                positive=ref.present,
                reference=[ref.x, ref.z] if ref.present else None,
                estimate=result.estimate,
                error_m=err,
                elapsed_ms=elapsed,
                score=result.peak_score,
                used=len(result.used),
                fit=result.calibration,
            )
        )
        print(t.key, flush=True)
    conditions = {}
    for kind in ("all", *DRIFTS):
        select = [r for r in out if r["drift"] == kind or kind == "all"]
        errors = [r["error_m"] for r in select if r["error_m"] is not None]
        conditions[kind] = dict(
            positive=sum(x["positive"] for x in select),
            empty=sum(not x["positive"] for x in select),
            within_15cm=sum(e <= 0.15 for e in errors),
            false=sum(r["estimate"] is not None and not r["positive"] for r in select),
            p90_m=float(np.quantile(errors, 0.9)) if errors else None,
        )
    return dict(
        mode="noncausal simulation",
        threshold=6.0,
        protocol=protocol,
        first=124,
        last=172,
        interval_s=49 / 25,
        conditions=conditions,
        rows=out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("work/intervals.json"))
    save_report(p.parse_args().out, run())
