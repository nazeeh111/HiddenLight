"""Cross-check host wire conventions against the pinned upstream Python driver."""

import argparse
import hashlib
import importlib.util
from io import BytesIO
from pathlib import Path

import numpy as np

from hiddenlight import Settings, demo
from hiddenlight.sensor import packet, read_wire

from .report import save_report
from .upstream import COMMIT, check


def verify(root):
    path = check(root) / "spad_driver.py"
    spec = importlib.util.spec_from_file_location("pinned_spad", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    s = Settings()
    packets = {}
    for phase in ("wall", "empty", "track"):
        native = driver._pack_config(
            height=4,
            width=4,
            ranging_mode=driver.RangingMode.CONTINUOUS,
            ranging_frequency_hz=s.hz,
            integration_time_ms=s.integration_ms,
            start_bin=s.wall_start if phase == "wall" else s.start,
            num_bins=48,
            subsample=1,
            agg_start_x=0,
            agg_start_y=0,
            agg_merge_x=1,
            agg_merge_y=1,
        )
        actual = packet(s, phase)
        if actual != native:
            raise ValueError("configuration bytes differ")
        packets[phase] = actual.hex()
    packet_stream = BytesIO()
    rec = demo("stop")
    selected = [0, 24, 48, 80, 124, 150, 213, 250]
    for seq in selected:
        f = rec.frames[seq]
        h = f.hist.copy()
        h[12, 17] = -37
        packet_stream.write(b"D\n")
        accumulator = driver._FrameAccumulator(4, 4, 48, False)
        for i in range(16):
            raw = [str(int(n)) for n in [i, f.ambient[i], f.distance_mm[i], *h[i]]]
            if not accumulator.process_row(raw):
                raise ValueError("driver rejected synthesized row")
            packet_stream.write((" ".join(raw) + "\n").encode())
        packet_stream.seek(0)
        hist, mm, ambient = read_wire(packet_stream)
        if not (
            np.array_equal(hist, h)
            and np.array_equal(mm, f.distance_mm)
            and np.array_equal(ambient, f.ambient)
            and accumulator.is_done
            and np.array_equal(mm, accumulator.distance().ravel())
            and np.array_equal(np.maximum(0, hist), accumulator.histogram().reshape(16, 48))
        ):
            raise ValueError("wire compatibility failure")
        packet_stream = BytesIO()
    return dict(
        source="synthetic UART rows only",
        revision=COMMIT,
        physical_access="unverified",
        driver_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        settings_bytes=packets,
        frame_indices=selected,
        rows=16 * len(selected),
        zones=16,
        bins=48,
        signed_sentinel=-37,
        upstream_clips_to=0,
        wire_sentinel_preserved=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("work/wire.json"))
    args = p.parse_args()
    save_report(args.out, verify(args.root))
