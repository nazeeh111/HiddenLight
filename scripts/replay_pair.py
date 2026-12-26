"""Recover one matched minute from the released seeds and replay it in Python.

The source survey, frame bytes, pose program and previous native outputs are
checked before exporting anything. Only fresh Python decisions go into the
tracks. Neither those labels nor the study trace are fed to the readout.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from experiments.fast import episodes
from experiments.report import BASE, benchmark_hash, unpack
from hiddenlight import analyze, loads
from hiddenlight.recording import canonical


def verify(recording, labels, row, method):
    if not (
        recording.source == "simulation"
        and row["inputs"] == benchmark_hash(recording)
        and row["reference"] == benchmark_hash(recording.prefix(48))
        and row["profile"] == recording.profile
    ):
        raise ValueError("regenerated recording differs from the archived inputs")
    run = analyze(recording, method=method)
    idx = episodes.METHODS.index(method)
    emits, present, hits = episodes.decode(row)
    native = [episodes.native.STATES[span[idx]] for span in row["spans"] for _ in range(span[2])]
    positions = {t: (x, z) for t, x, z, _ in row["emissions"]}
    true_hits = empty_errors = 0
    largest = 0.0
    for t, (label, obs) in enumerate(zip(labels[48:], run.observations[48:], strict=True)):
        if label.seq != t + 48 or label.present != present[t] or native[t] != obs.state:
            raise ValueError(f"state or presence mismatch at {t + 48}")
        if label.present:
            reference = row["target"] if t >= 46 else row["entry"][t - 12]
            if math.dist(reference, (label.x, label.z)) > 1e-9:
                raise ValueError("different programmed coordinates")
        if not emits[t, idx]:
            if obs.x_m is not None:
                raise ValueError("coordinate without a reported position")
            continue
        where = (obs.x_m, obs.z_m)
        largest = max(largest, math.dist(where, positions[t]))
        if present[t]:
            ok = math.dist(where, (label.x, label.z)) <= 0.15
            if ok != hits[t]:
                raise ValueError(f"different 15 cm classification at {obs.seq}")
            true_hits += int(t >= 46 and ok)
        else:
            empty_errors += 1
    if largest > 1e-4:
        raise ValueError("position disagreement with native study exceeds 0.1 mm")
    summary = dict(
        content_sha256=run.content_sha256,
        calibration=run.history[0].id,
        stationary_hits=true_hits,
        stationary_frames=int(np.count_nonzero(present[46:])),
        false_positions=empty_errors,
        negative_frames=int(np.count_nonzero(~present)),
        max_position_difference_m=largest,
    )
    return run, summary


def make_pair(block, strength, method):
    if block not in range(301, 331) or strength not in (65, 100) or method not in episodes.METHODS:
        raise ValueError("select a paired study block, strength and recorded method")
    requested = {"empty": "empty", "hold": f"hold-{strength}"}
    rows = {v["case"]: v for v in unpack(BASE / "episodes.jsonl.gz") if v["block"] == block}
    if set(rows) != {"empty", "hold-65", "hold-100"}:
        raise ValueError("incomplete paired block")
    files = {}
    results = {}
    for name, case in requested.items():
        rec, truth = episodes.endurance.sequence(block, case)
        run, results[name] = verify(rec, truth, rows[case], method)
        with ZipFile(io.BytesIO(run.bundle())) as z:
            for item in z.namelist():
                files[f"{name}/{item}"] = z.read(item)
        files[name + "/program.jsonl"] = b"".join(
            canonical(
                dict(seq=f.seq, t_ns=f.t_ns, present=t.present, x_m=t.x, z_m=t.z, event=t.event)
            )
            + b"\n"
            for f, t in zip(rec.frames, truth, strict=True)
        )
        restored = loads(files[name + "/recording.hlz"])
        if benchmark_hash(restored) != rows[case]["inputs"]:
            raise ValueError("archive and source differ")
    if results["empty"]["calibration"] != results["hold"]["calibration"]:
        raise ValueError("the two runs did not use the same reference measurements")
    files["LICENSE"] = (BASE.parent / "LICENSE").read_bytes()
    files[
        "README.txt"
    ] = f"""One matched minute from simulation block {block}, strength {strength}%.

The target stops at frame 94 and remains for 1,500 samples at 25 Hz.
Each take includes 24 wall frames and 24 empty references. The paired
control stays empty. These are simulated histograms under cycling light.
The collection contains no physical measurements.

After extracting, use a HiddenLight installation to repeat the filter.
    hiddenlight replay hold/recording.hlz --method {method}
    hiddenlight replay empty/recording.hlz --method {method}

Each directory includes the source recording with geometry and settings,
calibration history, fresh decisions, a separate simulation program and
an export manifest. Join with seq and t_ns. The program has no occupancy
labels on calibration slots. Use pair.json to check file identities.
The study used a compiled implementation. This Python replay checks the
states, emitted positions and hit classifications against the saved trace.
The local viewer reads recordings with the default motion and column rule.
Use Compare rules to inspect the sequential rule.

https://github.com/nazeeh111/HiddenLight
""".encode()
    receipt = dict(
        source="simulation",
        block=block,
        strength_pct=strength,
        method=method,
        results=results,
        sha256={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    )
    files["pair.json"] = canonical(receipt)
    return files, receipt


def write(path, block, strength, method):
    if path.suffix != ".zip" or path.exists() or path.is_symlink():
        raise ValueError("choose a new .zip path")
    files, receipt = make_pair(block, strength, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "x") as z:
        for name, content in files.items():
            z.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    with ZipFile(path) as z:
        if z.testzip() or any(z.read(k) != v for k, v in files.items()):
            raise ValueError("export did not round-trip")
    print(json.dumps(receipt["results"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--block", type=int, default=301)
    p.add_argument("--strength", choices=(65, 100), type=int, default=100)
    p.add_argument("--method", choices=episodes.METHODS, default="predictive")
    args = p.parse_args()
    write(args.out, args.block, args.strength, args.method)
