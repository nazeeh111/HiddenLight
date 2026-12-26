"""One-thread native implementation of the optical experiment. No sensor I/O."""

from __future__ import annotations

import ctypes as c
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .. import pulse
from .run import FLAGS, _wire_array

SOURCE = Path(__file__).with_suffix(".cpp")


def build(folder):
    if sys.platform not in ("linux", "darwin"):
        raise ValueError("the native timing experiment needs C++17 on macOS or Linux")
    folder.mkdir(parents=True, exist_ok=True)
    box = Path(tempfile.mkdtemp(dir=folder)).resolve()
    output = box / "pulse.so"
    shared, compiler = (
        ("-dynamiclib", "clang++") if sys.platform == "darwin" else ("-shared", "c++")
    )
    env = dict(os.environ)
    env.setdefault("CLANG_MODULE_CACHE_PATH", str(box / "compiler"))
    subprocess.run([compiler, *FLAGS, shared, str(SOURCE), "-o", str(output)], env=env, check=True)
    lib = c.CDLL(str(output))
    lib.pulse_init.argtypes = [c.c_void_p] * 13 + [c.c_int, c.c_double]
    lib.pulse_init.restype = c.c_void_p
    lib.pulse_update.argtypes = [c.c_void_p] * 3
    lib.pulse_update.restype = None
    lib.pulse_free.argtypes = [c.c_void_p]
    lib.pulse_free.restype = None
    return lib, subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]


def checked(array, shape, dtype=np.float64):
    a = np.require(array, dtype=dtype, requirements=["C", "A"])
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("unexpected coefficient layout")
    return a


class Kernel:
    def __init__(self, lib, reader):
        self.last = reader.last
        self.settings = reader.settings
        e = reader.evidence
        if (
            self.last.seq != 47
            or e.method not in pulse.OPTIONS
            or self.settings.sensor != "simulated"
        ):
            raise ValueError("a new optical simulation with 48 references is required")
        self.lib = lib
        self.out = np.empty(9)
        arrays = [
            checked(reader.filter.grid, (312, 2)),
            checked(e.background, (16, 26)),
            checked(e.scale, (16, 26)),
            checked(e.basis, (24 if e.method == "expanded" else 5, 416)),
            checked(e.templates, (624, 416)),
        ]
        if e.selected:
            arrays.extend(
                [
                    checked(e.pulses, (51, 416)),
                    checked(e.ratio, (624,)),
                    checked(e.left, (624, 5)),
                    checked(e.right, (624, 5)),
                    checked(e.q, (51, 4, 416)),
                    checked(e.overlap, (51, 624, 4)),
                    checked(e.gain, (51, 624)),
                    checked(e.initial, (12, 675)),
                ]
            )
        self.assets = arrays
        ptrs = [a.ctypes.data for a in arrays] + [None] * (13 - len(arrays))
        self.state = lib.pulse_init(*ptrs, pulse.OPTIONS.index(e.method), pulse.THRESHOLD)
        if not self.state:
            raise MemoryError("could not allocate native optical filter")

    def update(self, frame):
        if (
            not self.state
            or frame.seq != self.last.seq + 1
            or frame.t_ns != self.last.t_ns + self.settings.dt_ns
            or frame.phase != "track"
            or frame.issue
        ):
            raise ValueError("only intact consecutive simulation inputs are supported")
        raw = _wire_array(frame.hist, (16, 48))
        self.lib.pulse_update(self.state, raw.ctypes.data, self.out.ctypes.data)
        self.last = frame
        code, q, score, x, z, r, index, first, peak = self.out.tolist()
        if code not in (0, 1, 2) or not 0 <= q <= 1:
            raise ValueError("invalid native result")
        state = "tracking" if code == 2 else "insufficient"
        position = [x, z, r] if code == 2 else [None] * 3
        row = [
            frame.seq,
            state,
            ("weak", "confirmation", "supported")[int(code)],
            *position,
            q,
            score,
        ]
        return row, [int(index), int(first), peak]

    def close(self):
        if self.state:
            self.lib.pulse_free(self.state)
            self.state = None


def measure(lib, settings, geometry, refs, scene, basis, method):
    """Time setup once per arm and then dispatch each exposure separately."""
    start = time.perf_counter()
    reader = pulse.Readout(settings, geometry, refs, basis, method)
    engine = Kernel(lib, reader)
    setup = time.perf_counter() - start
    frames, choices = [], []
    try:
        for f in scene:
            w, t = time.perf_counter_ns(), time.process_time_ns()
            row, diagnostics = engine.update(f)
            wall, cpu = (time.perf_counter_ns() - w) / 1e6, (time.process_time_ns() - t) / 1e6
            frames.append(row + [wall, cpu])
            choices.append(diagnostics)
    finally:
        engine.close()
    agreement = parity(reader, scene, frames, choices)
    return dict(
        calibration=reader.cal.id,
        issue=None,
        setup_s=setup,
        frames=frames,
        selections=choices,
        agreement=agreement,
    )


def parity(reader, scene, frames, choices):
    """Check the entire Python path from the same initial arrays after timing."""
    peak = np.zeros(6)
    disagreements = []
    shared = 0
    for frame, row, choice in zip(scene, frames, choices, strict=True):
        decision, candidate = reader.update(frame)
        s = getattr(reader.evidence, "selector", None)
        expected = [s.index, s.first, s.peak] if s else [-1, -1, 0.0]
        if row[:3] != [frame.seq, *decision[:2]] or choice[:2] != expected[:2]:
            disagreements.append([frame.seq, *decision, *expected])
        common = row[1] == decision[0] == "tracking"
        shared += int(common)
        position = (
            [abs(a - b) for a, b in zip(row[3:6], decision[2:], strict=True)]
            if common
            else [0.0] * 3
        )
        err = [
            *position,
            abs(row[6] - candidate[0]),
            abs(row[7] - candidate[1]),
            abs(choice[2] - expected[2]),
        ]
        peak = np.maximum(peak, err)
    return dict(
        decisions=len(frames), shared=shared, discrepancies=disagreements, max_abs=peak.tolist()
    )
