"""Compare processed histogram representations without assigning scene labels.

These scale-free diagnostics do not estimate a transfer function. The published
recording lacks raw support, a known exposure window and independent truth.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np

from hiddenlight import calibrate, content_id, demo, published

from .report import save_report
from .upstream import COMMIT, check


def transform(root):
    tree = ast.parse((root / "track.py").read_text())
    (fn,) = [t for t in tree.body if isinstance(t, ast.FunctionDef) and t.name == "preprocess_hist"]
    scope = {"np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "track.py", "exec"), scope)
    (cfg,) = [
        t
        for t in ast.parse((root / "config.py").read_text()).body
        if isinstance(t, ast.ClassDef) and t.name == "Config"
    ]
    params = {
        line.target.id: ast.literal_eval(line.value)
        for line in cfg.body
        if isinstance(line, ast.AnnAssign)
        and line.target.id
        in ("pulse_half_width", "zero_first_k_bins", "num_lct_bins", "start_bin_track")
    }
    return scope["preprocess_hist"], params


def process(rec, fn, cfg):
    s = rec.settings
    ref = calibrate(rec.frames[:24], rec.frames[24:48], s, rec.geometry)
    bins = np.rint(ref.wall_bins).astype(int) + s.start - 1
    mask = np.ones_like(ref.background)
    for j, k in enumerate(bins):
        mask[j, : k + cfg["pulse_half_width"] - s.start - 1] = 0
    return np.stack(
        [
            fn(
                {"histogram": f.hist},
                ref.background,
                mask,
                bins,
                s.start,
                cfg["num_lct_bins"],
                cfg["zero_first_k_bins"],
            )
            for f in rec.frames[48:]
        ]
    )


def summary(array):
    x = np.asarray(array, dtype=float)
    if x.shape[1:] != (16, 128) or not np.isfinite(x).all():
        raise ValueError("expected a finite 16 by 128 representation")
    # No attempt to recover padding or to align clocks. Include zero bins in
    # this diagnostic, conditional on positive total mass for L1 normalization.
    mass = np.abs(x).sum(axis=(1, 2))
    active = mass > 0
    norm = x / np.maximum(mass[:, None, None], 1e-15)
    diff = np.abs(np.diff(norm, axis=0)).sum(axis=(1, 2))
    valid = active[1:] & active[:-1]
    bins = np.flatnonzero(np.any(x != 0, axis=(0, 1)))
    if not len(bins) or not np.any(valid):
        raise ValueError("no comparable samples")
    return dict(
        frames=len(x),
        all_zero_frames=int((~active).sum()),
        nonzero_delay_indices=int(len(bins)),
        extrema=[int(bins.min()), int(bins.max())],
        negative_fraction=round(float((x < 0).mean()), 7),
        nonzero_fraction=round(float((x != 0).mean()), 7),
        median_largest_zone_fraction=round(float(np.median(abs(norm[active]).sum(2).max(1))), 7),
        consecutive_nonzero_pairs=int(valid.sum()),
        median_l1_change=round(float(np.median(diff[valid])), 7),
    )


def compare(path):
    root = check(path)
    fn, cfg = transform(root)
    run = published(root)
    real = summary([f.hist for f in run.recording.frames])
    sim = {}
    for example in ("empty", "stop"):
        rec = demo(example)
        sim[example] = dict(
            inputs=content_id(rec),
            scene_start=rec.settings.start,
            processed=summary(process(rec, fn, cfg)),
        )
    return dict(
        upstream=COMMIT,
        reference_config=cfg,
        published_input=run.content_sha256,
        published_processed=real,
        simulated_then_processed=sim,
        scope="Representation audit only. Recorded settings, amplitudes, motion and time bases are not matched.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("--out", type=Path, default=Path("work/domain.json"))
    a = p.parse_args()
    save_report(a.out, compare(a.upstream))
