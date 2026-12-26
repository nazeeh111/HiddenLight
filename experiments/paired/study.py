"""One-shot second-view study. The plan is fixed before any B exposures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from hiddenlight.parallax import POLICY, contrast, plan
from hiddenlight.recording import canonical, digest

from .scene import N_SCENE, OFFSETS, acquire, clean_truth, world

CALIBRATION = range(810000, 810199)
TEST = range(920000, 920400)
ALPHA = 0.01
METHODS = ("repeat", "left", "right", "adaptive", "confirm-only")
DESIGN = {
    "calibration": [CALIBRATION.start, CALIBRATION.stop],
    "test": [TEST.start, TEST.stop],
    "offsets_m": OFFSETS,
    "alpha": ALPHA,
    "slots_per_visit": 32,
    "wall": 12,
    "empty": 12,
    "signal": N_SCENE,
    "methods": METHODS,
}


def procedure():
    here = Path(__file__).resolve()
    names = [here, here.with_name("scene.py"), POLICY.with_suffix(".py")]
    names += [POLICY.with_name(k + ".py") for k in ("recording", "calibration", "model")]
    return digest([DESIGN, [p.read_text() for p in names]])


def fingerprint(rec):
    h = hashlib.sha256(canonical(rec.header()))
    for f in rec.frames:
        h.update(canonical([f.seq, f.t_ns, f.phase, f.issue]))
        for arr in (f.hist, f.ambient, f.distance_mm):
            h.update(arr.astype("<i4", copy=False).tobytes())
    return h.hexdigest()


def sample(w, first, *, plain=False, rho=1.0, challenge=False, active_only=False):
    # Only the chosen action is passed to the adaptive policy. Other actions
    # are fresh draws for competing strategies with the same per-method cost.
    choices = (first.offset,) if active_only else OFFSETS
    observations = {}
    rates = {}
    hashes = {}
    for dx in choices:
        capture_means = []
        raw = acquire(w, dx, plain=plain, rho=rho, challenge=challenge, expected=capture_means)
        observations[dx] = contrast(first, raw, dx)
        rates[dx] = capture_means[0]
        hashes[dx] = fingerprint(raw)
    if active_only:
        mapping = {"adaptive": first.offset}
    else:
        mapping = {
            "repeat": 0.0,
            "left": -0.16,
            "right": 0.16,
            "adaptive": first.offset,
            "confirm-only": first.offset,
        }
    result = {}
    for method, dx in mapping.items():
        o = observations[dx]
        score = o.persistence if method in ("repeat", "confirm-only") else o.score
        result[method] = {"dx": dx, "score": score, "candidate": o.candidate, "view": hashes[dx]}
    return result, rates


def affinity(mean_p, mean_q):
    """Bhattacharyya coefficient for independent Poisson bins, given the scene."""
    return float(np.exp(-0.5 * N_SCENE * np.sum((np.sqrt(mean_p) - np.sqrt(mean_q)) ** 2)))


def episode(seed, calibrate):
    w = world(seed)
    first = plan(acquire(w))
    blank = plan(acquire(w, plain=True))
    device, device_rates = sample(w, first, rho=0)
    plain, _ = sample(w, blank, plain=True)
    data = dict(
        seed=seed,
        first=fingerprint(first.first),
        blank=fingerprint(blank.first),
        selected=first.offset,
        utilities=first.utilities,
        plain=plain,
        device=device,
    )
    if calibrate:
        return data
    target, rates = sample(w, first)
    if target["repeat"]["view"] != device["repeat"]["view"]:
        raise ValueError("stationary repeats must be observationally identical")
    data.update(
        target=target,
        truth=clean_truth(w).tolist(),
        albedo=w.albedo,
        peak=float(first.primary.max()),
    )
    dx = first.offset
    data["overlap"] = {"0": affinity(rates[dx], device_rates[dx])}
    for rho, name in ((0.5, "partial"), (0.85, "near"), (1.0, "world")):
        item, mus = sample(w, first, rho=rho, active_only=True)
        data[name] = item["adaptive"]
        data["overlap"][str(rho)] = affinity(rates[dx], mus[dx])
    if data["world"] != target["adaptive"]:
        raise ValueError("the world-locked negative control must exactly match the target")
    perturbed, _ = sample(w, first, challenge=True, active_only=True)
    data["pose_error"] = perturbed["adaptive"]
    return data


def freeze(rows):
    if [r["seed"] for r in rows] != list(CALIBRATION):
        raise ValueError("need every independent null calibration block")
    rules = {}
    for method in METHODS:
        nulls = [max(x["device"][method]["score"], x["plain"][method]["score"]) for x in rows]
        order = math.ceil((1 - ALPHA) * (len(rows) + 1))
        rules[method] = dict(
            alpha=ALPHA, order=order, cut=sorted(nulls)[order - 1], null_maxima=nulls
        )
    return dict(design=DESIGN, procedure=procedure(), stage="frozen", rules=rules)


def run(stage, directory):
    calibration = stage == "calibrate"
    if not calibration:
        policy = json.loads(POLICY.read_text())
        if policy["procedure"] != procedure() or policy["stage"] != "frozen":
            raise ValueError("freeze changed or missing")
    folder = directory / stage
    code = procedure()
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for i, seed in enumerate(CALIBRATION if calibration else TEST):
        path = folder / f"{seed}.json"
        if not path.exists():
            sample_row = episode(seed, calibration)
            raw = canonical(sample_row)
            with path.open("xb") as f:
                f.write(
                    canonical(
                        dict(
                            row=sample_row, procedure=code, checksum=hashlib.sha256(raw).hexdigest()
                        )
                    )
                )
        receipt = json.loads(path.read_text())
        row = receipt["row"]
        if (
            receipt["procedure"] != code
            or digest(row) != receipt["checksum"]
            or row["seed"] != seed
        ):
            raise ValueError(f"invalid cached episode {seed}")
        rows.append(row)
        if i % 10 == 0:
            print(stage, i + 1, seed, flush=True)
    if calibration:
        policy = freeze(rows)
        receipt = json.dumps(policy, indent=2, sort_keys=True, allow_nan=False)
        with (directory / "calibrated.json").open("x") as f:
            f.write(receipt + "\n")
        print({k: v["cut"] for k, v in policy["rules"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "test"))
    p.add_argument("--out", type=Path, default=Path("work/pairs"))
    args = p.parse_args()
    run(args.stage, args.out)
