"""Emulate independently noisy position and presence loggers on the demo trajectory."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hiddenlight import analyze, content_id, demo, evaluate_reference, read_csv, simulate


def build(key, out):
    rec = demo(key)
    fresh, latent = simulate(key)
    if content_id(rec) != content_id(fresh):
        raise ValueError("reference trajectory must match the recorded generator input")
    clocks, encoder, gate = (np.random.default_rng(s) for s in (3732, 3733, 3734))

    # One auxiliary logger clock shared by two sensors, with independent
    # measurement noise. Do not derive either channel from the histogram fit.
    def clock(t):
        return round(t * 1.000072 + 1_300_000_000 + clocks.normal(0, 240_000))

    anchors = [[clock(t), t] for t in (1_700_000_000, 4_000_000_000, 9_000_000_000, 12_000_000_000)]
    out.mkdir(parents=True, exist_ok=True)
    sync = dict(
        source="simulation",
        session=rec.session,
        profile=rec.profile,
        content_sha256=content_id(rec),
        position_source="synthetic stage encoder",
        presence_source="synthetic gate",
        independent=True,
        anchors=anchors,
        scope="control simulation, not evidence from any physical instrument",
    )
    with (out / f"{key}-sync.json").open("x") as f:
        json.dump(sync, f, indent=2)
        f.write("\n")
    csv_file = out / f"{key}-reference.csv"
    with csv_file.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["time_ns", "present", "x_m", "z_m", "sigma_m"])
        for frame, ref in zip(rec.frames, latent, strict=True):
            if ref.present is None:
                continue
            t = clock(frame.t_ns)
            if clocks.random() < 0.015:
                continue
            if gate.random() < 0.025:
                writer.writerow([t, "?", "", "", ""])
            elif not ref.present:
                writer.writerow([t, "0", "", "", ""])
            else:
                x, z = np.round(encoder.normal((ref.x, ref.z), 0.005), 5)
                writer.writerow([t, "1", x, z, 0.005])
    result = evaluate_reference(analyze(rec), read_csv(csv_file), sync)
    result.pop("rows")
    print(key, result)
    with (out / f"{key}-check.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    for name in ("stop", "empty"):
        build(name, args.out)
