"""Invoke pinned consumer-nlos outside the distributable package."""

from __future__ import annotations

import ast
import hashlib
import importlib
import sys
import time
from pathlib import Path

import numpy as np

from hiddenlight.calibration import calibrate, quality
from hiddenlight.tracker import Observation

COMMIT = "15314de422a765a2d1b72ea7037dfafb2f908d7c"
FILES = {
    "config.py": "dcd1921ac4cef74a370c37fa1cc1d895624ca3ade7cf75f91727c337ab4d988d",
    "particle_filter.py": "9bf8cbbb5e93528f5f29ab1ee5c2d231a843a4ea8e35d2fb8ed4bcdae799b437",
    "track.py": "7748579ab3501ac9b0b3a09edb49f1b989427400766bf1aa0dbc4477a1b57cfe",
    "canons/point.npy": "9fffeef8450686340f307d9f7e51056036dd332ba0f7fa0d76aa58fe8bc5c2e4",
    "spad_driver.py": "fe1e34e59b20637d776d7db0f5b3ff7148065a2c6f42617d8cb7aa47d704cca9",
}


def check(root):
    root = Path(root).resolve()
    for name, expected in FILES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expected consumer-nlos {COMMIT}, check {name}")
    return root


class Upstream:
    """Headless original root PF, with the same plane, sample and hypothesis budgets.

    Share only the scene-independent voxel table and resampling operator. Reset
    every particle and both random streams at the start of each take.
    """

    def __init__(self, root):
        import torch

        torch.set_num_threads(1)
        self.torch = torch
        root = check(root)
        sys.path.insert(0, str(root))
        try:
            mod = importlib.import_module("particle_filter")
            config = importlib.import_module("config")
            if any(Path(m.__file__).resolve().parent != root for m in (mod, config)):
                raise ValueError("upstream module collision, start a clean interpreter")
            self.cfg = config.Config(num_particles=625)
            self.pf = mod.ParticleFilter(self.cfg, 250e-12)
        finally:
            sys.path.pop(0)
        # Execute the exact, hash-checked preprocessing function in isolation so
        # importing the live dashboard and opening a Qt display are unnecessary.
        source = (root / "track.py").read_text()
        (fn,) = [
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef) and node.name == "preprocess_hist"
        ]
        scope = {"np": np}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "track.py", "exec"), scope)
        self.preprocessing = scope["preprocess_hist"]

    def run(self, rec, seed=42):
        wall, empty = [], []
        cfg, pf = self.cfg, self.pf
        g, s = rec.geometry, rec.settings
        if (s.bins, s.bin_ps, s.subsample) != (48, 250, 1):
            raise ValueError("incompatible acquisition")
        cfg.x_range, cfg.y_range, cfg.z_range = (g.x_min, g.x_max), (0.0, 0.0), (g.z_min, g.z_max)
        np.random.seed(seed)
        self.torch.manual_seed(seed)
        pf.particles = pf._init_particles()
        pf.velocity = pf._init_velocity()
        cal = None
        for f in rec.frames:
            if f.phase != "track":
                (wall if f.phase == "wall" else empty).append(f)
                continue
            if cal is None:
                cal = calibrate(wall, empty, s, g)
                bins = np.rint(cal.wall_bins).astype(int) + s.start - 1
                mask = np.ones_like(cal.background)
                for i, b in enumerate(bins):
                    if b + cfg.pulse_half_width > s.start - 1:
                        mask[i, : b + cfg.pulse_half_width - s.start - 1] = 0
            t0, cpu = time.perf_counter_ns(), time.process_time_ns()
            obs = Observation(f.seq, f.t_ns, 1, cal.id, "insufficient", "invalid", "")
            if quality(f, s) is None:
                data = self.preprocessing(
                    {"histogram": f.hist},
                    cal.background,
                    mask,
                    bins,
                    s.start,
                    cfg.num_lct_bins,
                    cfg.zero_first_k_bins,
                )
                pf.particles[:, 1] = g.height_m
                try:
                    particles = pf.update(cal.spots, data)
                except (ValueError, IndexError, RuntimeError) as exc:
                    # Count failures and restart from the same search region.
                    obs = Observation(f.seq, f.t_ns, 1, cal.id, "lost", type(exc).__name__, "")
                    pf.particles = pf._init_particles()
                    pf.velocity = pf._init_velocity()
                else:
                    samples = particles[:, [0, 2]]
                    x, z = samples.mean(axis=0)
                    r = float(np.quantile(np.linalg.norm(samples - [x, z], axis=1), 0.9))
                    # An optional rejection baseline, distinct from the original
                    # always-localize output. Spread is not existence probability.
                    obs = Observation(
                        f.seq,
                        f.t_ns,
                        1,
                        cal.id,
                        "tracking",
                        "upstream",
                        "",
                        float(x),
                        float(z),
                        r,
                        float(np.exp(-r / 0.20)),
                    )
            yield obs, (time.perf_counter_ns() - t0) / 1e6, (time.process_time_ns() - cpu) / 1e6
