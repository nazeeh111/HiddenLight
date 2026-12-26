"""Compare the released CNN receipt with another training run and its tensors.

Use from a checkout. A claim of exact reproduction is deliberately stronger
than agreement of rounded metrics and may depend on the software and CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.compare import same

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CLOCK = {"cpu_p95_ms", "p95_ms", "timely", "timely_coverage", "meets_all_limits"}


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare_receipts(original, repeated):
    for key in (
        "fit_session",
        "validation_session",
        "seed",
        "protocol",
        "architecture_sha256",
        "training_loss",
        "frames",
        "weights_sha256",
        "threshold",
        "radius_m",
    ):
        same(original[key], repeated[key], key)
    if len(repeated["training_loss"]) != 60 or repeated["training_s"] <= 0:
        raise ValueError("incomplete training")
    for gate, reference in original["validation_scores"].items():
        observed = repeated["validation_scores"][gate]
        if observed.keys() != reference.keys():
            raise ValueError("incomplete validation result")
        for key in reference.keys() - CLOCK:
            same(reference[key], observed[key], f"{gate}.{key}")
    if set(original["validation_scores"]) != set(repeated["validation_scores"]):
        raise ValueError("different validation sweep")


def check(directory=None):
    original = json.loads((RESULTS / "temporal.json").read_bytes())
    weights = RESULTS / "temporal.npz"
    if checksum(ROOT / "experiments/conv.py") != original["architecture_sha256"]:
        raise ValueError("changed model definition")
    if checksum(weights) != original["weights_sha256"]:
        raise ValueError("unexpected released weights")
    if directory is None:
        record = json.loads((RESULTS / "training-replication.json").read_bytes())
        repeated = record["run"]
        if record["equal_tensors"] != 22 or not record["byte_identical"]:
            raise ValueError("incomplete tensor receipt")
    else:
        repeated = json.loads((directory / "temporal.json").read_bytes())
    compare_receipts(original, repeated)
    with np.load(weights, allow_pickle=False) as src:
        if len(src.files) != 22:
            raise ValueError("expected 22 parameter arrays")
        if directory is not None:
            candidate = directory / "temporal.npz"
            with np.load(candidate, allow_pickle=False) as dst:
                if src.files != dst.files or any(
                    src[k].dtype != dst[k].dtype or not np.array_equal(src[k], dst[k])
                    for k in src.files
                ):
                    raise ValueError("different tensors")
            if weights.read_bytes() != candidate.read_bytes():
                raise ValueError("identical arrays but different container bytes")
    return repeated


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", help="fresh output of experiments.conv pilot")
    folder = p.parse_args().directory
    result = check(folder)
    print("60 losses, all non-timing validation results and model identifiers match")
    print("22 tensors and archive bytes equal" if folder else "published receipt checked only")
    print(result["weights_sha256"])
