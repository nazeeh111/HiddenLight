"""Recheck every score against the frozen episode maxima before reporting."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from hiddenlight.parallax import POLICY
from hiddenlight.recording import digest

from ..bench import ROOT
from ..report import pack, save_report, unpack
from .scene import clean_truth, world
from .study import ALPHA, CALIBRATION, METHODS, TEST, freeze, procedure


def _fraction(x, n):
    # Wilson interval conditional on the already chosen calibration sample.
    z = 1.959963984540054
    q = x / n
    mid = (q + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * np.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return dict(
        count=int(x),
        n=n,
        fraction=float(q),
        wilson_95=[max(0.0, float(mid - radius)), min(1.0, float(mid + radius))],
    )


def _joint(draws):
    x = np.asarray(draws, dtype=float)
    rng = np.random.default_rng(12953)
    d = rng.choice(x, size=(5000, len(x)), replace=True).mean(axis=1)
    return dict(difference=float(x.mean()), paired_95=np.quantile(d, [0.025, 0.975]).tolist())


def check_truth(row):
    expected = clean_truth(world(row["seed"]))
    actual = np.asarray(row["truth"], dtype=float)
    if actual.shape != (2,) or not np.allclose(actual, expected, rtol=0, atol=1e-12):
        raise ValueError("visit truth differs from the seeded scene")


def check_action(row):
    utility = {float(dx): u for dx, u in row["utilities"].items()}
    if set(utility) != {-0.16, 0.16} or not all(
        np.isfinite(v) and v >= 0 for v in utility.values()
    ):
        raise ValueError("invalid planning utilities")
    # For equal utility, visit -16 cm was considered first.
    proposed = 0.16 if utility[0.16] > utility[-0.16] else -0.16
    if proposed != row["selected"]:
        raise ValueError("selected action differs from the first-view plan")
    for name in ("plain", "device", "target"):
        if name not in row:
            continue
        v = row[name]
        a = v["adaptive"]
        if (
            v["left"]["dx"] != -0.16
            or v["right"]["dx"] != 0.16
            or v["repeat"]["dx"] != 0
            or a["dx"] not in utility
            or a != v["right" if a["dx"] > 0 else "left"]
            or any(a[k] != v["confirm-only"][k] for k in ("dx", "view", "candidate"))
            or (name != "plain" and a["dx"] != proposed)
        ):
            raise ValueError("different exposure or contradictory selected action")
    if "target" in row and any(
        row[key]["dx"] != proposed for key in ("partial", "near", "world", "pose_error")
    ):
        raise ValueError("stress exposure differs from the proposed action")


def summarize(calibration, rows):
    config = json.loads(POLICY.read_text())
    if config != json.loads(json.dumps(freeze(calibration))):
        raise ValueError("frozen calibration does not reproduce")
    if [r["seed"] for r in rows] != list(TEST) or set(TEST) & set(CALIBRATION):
        raise ValueError("incomplete or contaminated split")
    for r in calibration:
        check_action(r)
    for r in rows:
        check_truth(r)
        check_action(r)
        if (
            r["world"] != r["target"]["adaptive"]
            or r["device"]["repeat"] != r["target"]["repeat"]
            or r["overlap"]["1.0"] != 1.0
        ):
            raise ValueError("indistinguishable controls do not match")

    def supports(data, m="adaptive"):
        rule = config["rules"][m]
        score = data["score"]
        pvalue = (1 + sum(v >= score for v in rule["null_maxima"])) / (len(CALIBRATION) + 1)
        assert (score > rule["cut"]) == (pvalue <= ALPHA)
        return pvalue <= ALPHA

    summary = {}
    outcomes = {}
    n = len(rows)
    for m in METHODS:
        proposed = [r["target"][m] for r in rows]
        emitted = [supports(o, m) for o in proposed]
        errors = [
            float(np.linalg.norm(np.asarray(o["candidate"]) - r["truth"]))
            for r, o, yes in zip(rows, proposed, emitted, strict=True)
            if yes
        ]
        outcomes[m] = [
            int(yes and np.linalg.norm(np.array(o["candidate"]) - r["truth"]) <= 0.15)
            for r, o, yes in zip(rows, proposed, emitted, strict=True)
        ]
        nulls = {h: [supports(r[h][m], m) for r in rows] for h in ("plain", "device")}
        nulls["either"] = [a or b for a, b in zip(nulls["plain"], nulls["device"], strict=True)]
        summary[m] = dict(
            threshold=config["rules"][m]["cut"],
            support=_fraction(sum(emitted), n),
            coverage=_fraction(sum(outcomes[m]), n),
            false={k: _fraction(sum(v), n) for k, v in nulls.items()},
            median_error_m=float(np.median(errors)) if errors else None,
            p90_error_m=float(np.quantile(errors, 0.9)) if errors else None,
        )
    reference = outcomes["adaptive"]
    comparisons = {
        m: _joint(np.subtract(reference, o)) for m, o in outcomes.items() if m != "adaptive"
    }
    stress = {}
    for name, key in [("device", "0"), ("partial", "0.5"), ("near", "0.85"), ("world", "1.0")]:
        sample = [r[name]["adaptive"] if name == "device" else r[name] for r in rows]
        bc = np.array([r["overlap"][key] for r in rows])
        if np.any((bc < 0) | (bc > 1)):
            raise ValueError("invalid Poisson affinity")
        stress[name] = dict(
            emission=_fraction(sum(map(supports, sample)), n),
            affinity_quantiles=np.quantile(bc, [0.1, 0.5, 0.9]).tolist(),
            mean_conditional_tv_bound=float(np.sqrt(1 - bc**2).mean()),
        )
    assert stress["world"]["emission"] == summary["adaptive"]["support"]
    shifted = [r["pose_error"] for r in rows]
    pose = sum(
        int(supports(o) and np.linalg.norm(np.asarray(o["candidate"]) - r["truth"]) <= 0.15)
        for o, r in zip(shifted, rows, strict=True)
    )
    bands = []
    for low, high in [(0, 5), (5, 10), (10, float("inf"))]:
        idx = [i for i, r in enumerate(rows) if low <= r["peak"] < high]
        bands.append(
            dict(
                low=low,
                high=None if not np.isfinite(high) else high,
                n=len(idx),
                in_tolerance=sum(reference[i] for i in idx),
            )
        )
    return dict(
        simulation="finite patch, paired episode",
        alpha=ALPHA,
        calibration=len(calibration),
        selected=dict(Counter(str(r["selected"]) for r in rows)),
        methods=summary,
        coverage_differences=comparisons,
        echo_stress=stress,
        registration_38mm=_fraction(pose, n),
        primary_peak_bands=bands,
    )


def read(folder, stage, indices):
    rows = []
    code = procedure()
    for i in indices:
        data = json.loads((folder / stage / f"{i}.json").read_text())
        if digest(data["row"]) != data["checksum"] or data["procedure"] != code:
            raise ValueError("corrupt or stale second-view trial")
        rows.append(data["row"])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "results")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.trials:
        cal = read(args.trials, "calibrate", CALIBRATION)
        test = read(args.trials, "test", TEST)
        path = args.out / "paired.jsonl.gz"
        if path.exists():
            if unpack(path) != cal + test:
                raise ValueError("new trials require an empty output path")
        else:
            with path.open("xb") as f:
                f.write(pack(cal + test))
    else:
        all_rows = unpack(ROOT / "results/paired.jsonl.gz")
        cal = all_rows[: len(CALIBRATION)]
        test = all_rows[len(CALIBRATION) :]
    summary = summarize(cal, test)
    save_report(args.out / "paired.json", summary)
    for k, v in summary["methods"].items():
        print(k, "localized", v["coverage"]["count"], "false union", v["false"]["either"]["count"])
    print("selected", summary["selected"])


if __name__ == "__main__":
    main()
