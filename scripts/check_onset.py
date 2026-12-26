"""Recheck onset trials by direct multiplication, independently of the native kernel.

Offline verification only. Reference fitting, optical templates, Bayesian
recursion and the coherence rule are shared. This code recomputes the selector,
projects the full template matrix explicitly, and reads the complete archive
only for comparison. Never used to produce online tracks or measured times.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments import families, family_study, generalization, pulse, pulse_scene, pulse_study
from experiments.report import BASE, benchmark_hash, save_report, unpack
from hiddenlight import calibrate
from scripts.compare import same


def unit(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(norm > 0):
        raise ValueError("empty template")
    return x / norm


def centered(x):
    return (x - x.mean(axis=-1, keepdims=True)).reshape(-1, 416)


def direct_choices(values, method):
    """Each row uses a preceding window. Revisions stop after four attempts."""
    views = np.lib.stride_tricks.sliding_window_view(values[:-1], 12, axis=0)
    recent = views[:, :, -4:].mean(axis=2)
    if method == "level-check":
        responses = recent / np.sqrt(1 / 4 + 1 / 24)
    else:
        responses = (recent - views[:, :, :8].mean(axis=2)) / np.sqrt(1 / 4 + 1 / 8)
    first = index = -1
    peak = 0.0
    for t, v in enumerate(responses, 48):
        j = int(v[:51].argmax())
        if (
            (first < 0 or t - first < 4)
            and v[j] >= pulse.THRESHOLD
            and v[j] > peak
            and (method == "contrast" or v[j] >= v[51:].max())
        ):
            index = j
            peak = float(v[j])
            if first < 0:
                first = t
        yield [index, first, peak]


def check_take(row, rec, truth, basis, expanded):
    if benchmark_hash(rec) != row["inputs"] or row["profile"] != rec.profile:
        raise ValueError("different optical input")
    same(list(truth), row["truth"])
    cal = calibrate(rec.frames[:24], rec.frames[24:48], rec.settings, rec.geometry)
    shape = families.templates(rec.geometry, rec.settings, cal)
    templates = centered(shape)
    scale = cal.noise[:, 22:].ravel()
    raw = centered(np.stack([f.hist[:, 22:] - cal.background[:, 22:] for f in rec.frames[36:]]))
    # Direct unprojected scores for both kinds of explanation.
    bank = pulse.pulse_bank()
    local = centered(bank[:, 0] + bank[:, 2] * 0.5)
    responses = (raw / scale) @ unit(np.vstack([local, templates]) / scale).T
    signals = raw[12:]

    def remove(x, b):
        return (x - (x @ b.T) @ b) / scale

    z = remove(signals, basis)
    clipped = z.clip(-8, 8)
    projected = unit(remove(templates, basis))
    basic = clipped @ projected.T
    # Check all 624 pre-projection scores, including nonwinning and clipped entries.
    e = pulse.SelectiveEvidence(shape, cal, basis, rec.frames[:48], "contrast-check")
    recovered = np.stack([e.recover(a, b, c) for a, b, c in zip(signals, z, basic, strict=True)])
    max_panel = float(np.max(np.abs(recovered - responses[12:, 51:])))
    if not np.isfinite(max_panel) or max_panel > 1e-8:
        raise ValueError("panel vector recovery differs")
    counts = Counter(
        takes=1, panel_scores=recovered.size, clipped_components=int((clipped != z).sum())
    )
    largest = 0.0
    # One direct QR and full template projection for each distinct selection in a take.
    reduced = {}
    for m in pulse.OPTIONS:
        saved = row["data"][m]
        if saved["calibration"] != cal.id:
            raise ValueError("different reference fit")
        if m in pulse.OPTIONS[:2]:
            decisions = [[-1, -1, 0.0]] * len(z)
            scores = basic
            if m == "expanded":
                scores = remove(signals, expanded).clip(-8, 8) @ unit(remove(templates, expanded)).T
        else:
            decisions = list(direct_choices(responses, m))
            scores = basic.copy()
            indices = np.array([v[0] for v in decisions])
            for j in np.unique(indices[indices >= 0]):
                if j not in reduced:
                    q, _ = np.linalg.qr(remove(centered(bank[j]), basis).T, mode="reduced")
                    reduced[j] = unit(projected - (projected @ q) @ q.T)
                mask = indices == j
                scores[mask] = clipped[mask] @ reduced[j].T
            counts["adaptive_updates"] += len(decisions)
        filter_ = families.Filter(rec.geometry, True)
        guard = families.Coherence()
        for i, (v, selection, d, ref, y) in enumerate(
            zip(scores, decisions, saved["frames"], saved["selections"], truth, strict=True), 48
        ):
            prop = filter_.step(v)
            result = guard.decide(prop)
            if [i, *result[:2]] != d[:3] or selection[:2] != ref[:2]:
                raise ValueError(f"state, reason or selection differs at {i}, {m}")
            diffs = [abs(selection[2] - ref[2]), abs(prop[0] - d[6]), abs(prop[1] - d[7])]
            if d[1] == "tracking":
                diffs.extend(abs(x - y) for x, y in zip(result[2:], d[3:6], strict=True))
                if y[1]:
                    pos = np.array(y[2:4])
                    if (np.linalg.norm(pos - result[2:4]) <= 0.15) != (
                        np.linalg.norm(pos - d[3:5]) <= 0.15
                    ):
                        raise ValueError("hit classification differs")
            if any(not np.isfinite(a) or a >= 1e-4 for a in diffs):
                raise ValueError(f"numerical difference at {i}, {m}, {diffs}")
            largest = max(largest, *diffs)
            counts["updates"] += 1
    return dict(counts=dict(counts), largest_difference=largest, max_panel=max_panel)


def run(cache):
    cache.mkdir(parents=True, exist_ok=True)
    model = json.loads(family_study.FREEZE.read_bytes())
    basis = family_study.basis_from(model)
    expanded = generalization.expand(basis)
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    tag = pulse_study.protocol()
    output = dict(
        scope="Direct reanalysis of simulated acquisitions with shared template generator and state filter",
        protocol=tag,
        checker=source,
    )
    for pilot, blocks in [(True, pulse_study.PILOT), (False, pulse_study.TEST)]:
        key = "pulse-pilot" if pilot else "pulse"
        archive = BASE / (key + ".jsonl.gz")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        rows = unpack(archive)
        pulse_study.validate(rows, blocks)
        total = Counter()
        peak = panel = 0.0
        for block in blocks:
            path = cache / f"{block}.json"
            expected = dict(block=block, checker=source, protocol=tag, digest=digest)
            if not path.exists():
                print(key, block, flush=True)
                takes = []
                for r, (c, k, rec, y) in zip(
                    [row for row in rows if row["block"] == block],
                    pulse_scene.draws(block),
                    strict=True,
                ):
                    if [c, k] != [r["channel"], r["case"]]:
                        raise ValueError("schedule mismatch")
                    takes.append(check_take(r, rec, y, basis, expanded))
                save_report(path, dict(**expected, takes=takes))
            receipt = json.loads(path.read_bytes())
            checks = receipt.pop("takes")
            same(receipt, expected)
            if len(checks) != 6:
                raise ValueError("partial block")
            for result in checks:
                total.update(result["counts"])
                peak = max(peak, result["largest_difference"])
                panel = max(panel, result["max_panel"])
        n = len(blocks) * 6
        if (
            total["takes"] != n
            or total["updates"] != n * 5 * 152
            or total["adaptive_updates"] != n * 3 * 152
            or total["panel_scores"] != n * 152 * 624
        ):
            raise ValueError("incomplete check")
        output[key] = dict(archive_sha256=digest, **total, largest_difference=peak, max_panel=panel)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    result = run(a.directory)
    save_report(a.directory / "onset-replay.json", result)
    print(result, flush=True)
