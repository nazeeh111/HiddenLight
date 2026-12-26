"""Compile a single-threaded C++ grid step and time it on matched streams.

One science exposure per call. The implementation accepts only intact 25 Hz
simulations after 24 wall and 24 empty frames. This is not a sensor driver.
"""

import argparse
import ctypes as c
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from hiddenlight import calibrate
from hiddenlight.consensus import RULE
from hiddenlight.model import Bank
from hiddenlight.recording import digest

from ..bench import read_result, write_result
from ..consensus import code_id
from ..design import trials
from ..report import benchmark_hash

HERE = Path(__file__).resolve().parent
READOUTS = ("consensus", "grid-check")
FLAGS = ["-std=c++17", "-O3", "-ffp-contract=off", "-fPIC"]


def protocol():
    return digest(
        [code_id(), RULE.read_text(), (HERE / "grid.cpp").read_text(), Path(__file__).read_text()]
    )


def build(out):
    if sys.platform not in ("darwin", "linux"):
        raise ValueError("native audit supports macOS or Linux with a C++17 compiler")
    out.mkdir(exist_ok=True, parents=True)
    # Build in a fresh directory. Never load a pre-existing shared object.
    folder = Path(tempfile.mkdtemp(dir=out)).resolve()
    lib = folder / "kernel.so"
    option = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    executable = "clang++" if sys.platform == "darwin" else "c++"
    compiler = subprocess.check_output([executable, "--version"], text=True).splitlines()[0]
    env = dict(os.environ)
    env.setdefault("CLANG_MODULE_CACHE_PATH", str(folder / "module-cache"))
    subprocess.run(
        [executable, *FLAGS, option, str(HERE / "grid.cpp"), "-o", str(lib)], env=env, check=True
    )
    return setup(lib), compiler


def setup(lib):
    so = c.CDLL(str(lib))
    p = c.c_void_p
    so.construct.argtypes = [p] * 6 + [c.c_int] * 3 + [c.c_double]
    so.construct.restype = p
    so.advance.argtypes = [p] * 4
    so.advance.restype = c.c_int
    so.destroy.argtypes = [p]
    so.destroy.restype = None
    return so


STATES = ("insufficient", "tracking", "absent", "lost")


def _wire_array(a, shape):
    if type(a) is not np.ndarray or a.shape != shape or a.dtype.kind not in "iu":
        raise ValueError("unexpected layout")
    if a.dtype == np.int32 and a.flags.c_contiguous and a.flags.aligned:
        return a
    # Decoded archives can have wider integer storage than generated arrays.
    # Check range before narrowing. No clipping or wrapping is permitted.
    if int(a.min()) < -(2**31) or int(a.max()) >= 2**31:
        raise ValueError("invalid signed wire value")
    return np.require(a, dtype=np.int32, requirements=["C", "A"])


class Kernel:
    def __init__(self, lib, rec, method):
        self.lib = lib
        self.cfg = rec.settings
        if (
            rec.source != "simulation"
            or self.cfg.hz != 25
            or self.cfg.bins != 48
            or method not in READOUTS
            or self.cfg.firmware != "poisson-v1"
        ):
            raise ValueError("requires the single-view simulation design")
        cal = calibrate(rec.frames[:24], rec.frames[24:48], rec.settings, rec.geometry)
        bank = Bank(rec.geometry, rec.settings, cal, True)
        self.assets = tuple(
            np.ascontiguousarray(a, dtype=np.float64)
            for a in (bank.grid, cal.background, cal.noise, cal.wall_bins, cal.ranges_mm)
        ) + (np.ascontiguousarray(bank.templates, dtype=np.float32),)
        if [a.shape for a in self.assets] != [
            (625, 2),
            (16, 48),
            (16, 48),
            (16,),
            (16,),
            (625, 16 * (48 - bank.gate)),
        ]:
            raise ValueError("invalid calibration shape")
        cfg = json.loads(RULE.read_bytes())
        if cfg["code"] != code_id() or cfg["proposal_threshold"] != 0.5:
            raise ValueError("reference policy changed")
        support = cfg["support"][method]
        self.state = lib.construct(
            *(a.ctypes.data for a in self.assets),
            bank.gate,
            self.cfg.clip,
            int(method == "consensus"),
            support,
        )
        if not self.state:
            raise RuntimeError("cannot allocate filter")
        self.out = (c.c_double * 5)()
        self.last = rec.frames[47]

    def update(self, f):
        # int32 guarantees finite, in-range samples without temporary arrays.
        if (
            f.issue
            or f.phase != "track"
            or f.spots_m is not None
            or type(f.t_ns) is not int
            or type(f.seq) is not int
        ):
            raise ValueError("use the full implementation on incomplete data")
        hist = _wire_array(f.hist, (16, 48))
        distance = _wire_array(f.distance_mm, (16,))
        _wire_array(f.ambient, (16,))
        if (
            self.state is None
            or f.seq != self.last.seq + 1
            or f.t_ns - self.last.t_ns != self.cfg.dt_ns
        ):
            raise ValueError("timing gap")
        code = self.lib.advance(self.state, hist.ctypes.data, distance.ctypes.data, self.out)
        if code < 0:
            raise ValueError("unsupported exposure")
        self.last = f
        return [
            f.seq,
            STATES[code],
            *([self.out[0], self.out[1], self.out[2]] if code == 1 else [None] * 3),
            self.out[3],
            self.out[4],
        ]

    def close(self):
        self.lib.destroy(self.state)
        self.state = None


def measure(lib, rec, method):
    init = time.perf_counter_ns()
    kernel = Kernel(lib, rec, method)
    setup_s = (time.perf_counter_ns() - init) / 1e9
    rows = []
    try:
        for f in rec.frames[48:]:
            w, cpu = time.perf_counter_ns(), time.process_time_ns()
            row = kernel.update(f)
            wall, elapsed = (time.perf_counter_ns() - w) / 1e6, (time.process_time_ns() - cpu) / 1e6
            rows.append(row + [round(wall, 6), round(elapsed, 6)])
    finally:
        kernel.close()
    return setup_s, rows


def run(out):
    tag = protocol()
    lib, compiler = build(out / "build")
    for j, t in enumerate(trials("test")):
        path = out / (t.key + ".gz")
        if not path.exists():
            rec, _ = t.inputs()
            order = READOUTS if (j // 2 + j % 2) % 2 == 0 else READOUTS[::-1]
            data = {}
            for m in order:
                initialization, frames = measure(lib, rec, m)
                data[m] = dict(setup_s=initialization, frames=frames)
            write_result(
                path,
                dict(
                    protocol=tag,
                    inputs=benchmark_hash(rec),
                    trial=asdict(t),
                    order=order,
                    data=data,
                    compiler=compiler,
                    platform=[platform.system(), platform.machine()],
                ),
            )
        row = read_result(path)
        if row["protocol"] != tag or row["trial"] != asdict(t) or row["compiler"] != compiler:
            raise ValueError("stale implementation or trial")
        print(j + 1, t.key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("work/fast"))
    run(parser.parse_args().out)
