"""Exercise pySerial over a fresh POSIX terminal pair using signed fixtures.

The virtual terminal does not model a UART bit clock. This script never opens
a USB port, sends a command to hardware or labels the bytes as measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import select
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from hiddenlight import Recording, Settings, demo, inspect_probe, sensor
from hiddenlight.recording import loads

from .report import save_report


def encode(frame):
    lines = ["D"]
    for j in range(16):
        row = [j, frame.ambient[j], frame.distance_mm[j], *frame.hist[j]]
        lines.append(" ".join(map(str, row)))
    return ("\n".join(lines) + "\n").encode("ascii")


def emulate(master, command, data, failures):
    try:
        received = b""
        while len(received) < len(command):
            if not select.select([master], [], [], 10)[0]:
                raise TimeoutError("host did not send the profile")
            chunk = os.read(master, len(command) - len(received))
            if not chunk:
                raise EOFError("host closed the test stream")
            received += chunk
        if received != command:
            raise ValueError("wrong request bytes")
        # The firmware can acknowledge its boot profile first. Include a row
        # resembling a frame boundary to catch a host that accepts that ACK.
        ack = b"Sensor configuration applied and ranging started.\n"
        header = b"Applying sensor configuration...\nResolution: "
        stream = header + b"64\n" + ack + b"D\n0 0 0\n" + header + b"16\n" + ack + data
        while stream:
            if not select.select([], [master], [], 10)[1]:
                raise TimeoutError("host stopped reading")
            stream = stream[os.write(master, stream[:353]) :]
    except Exception as exc:
        failures.append(exc)


def burst(rec, phase, first):
    import pty
    import tty

    import serial

    source = list(rec.frames[first : first + 8])
    signed = source[0].hist.copy()
    signed[0, 0] = -37
    source[0] = replace(source[0], hist=signed)
    data = b"".join(encode(f) for f in source)
    settings = Settings()
    start = 1 if phase == "wall" else 12
    expected = (
        bytes.fromhex("1000010019000a00")
        + bytes((start, 0))
        + bytes.fromhex("30000100000000000100010004000400")
    )
    master, slave = pty.openpty()
    failures = []
    frames = []
    worker = threading.Thread(target=emulate, args=(master, expected, data, failures), daemon=True)
    try:
        tty.setraw(slave)
        # macOS pseudoterminals reject custom USB baud ioctls. This standard
        # value selects a POSIX mode with no physical transmission rate.
        with serial.Serial(os.ttyname(slave), 115200, timeout=0.25, write_timeout=1) as conn:
            port = sensor.BufferedLines(conn)
            worker.start()
            sensor.configure(port, settings, phase)
            for j, original in enumerate(source):
                decoded = sensor.read_wire(port)
                received = time.monotonic_ns()
                expected_row = (original.hist, original.distance_mm, original.ambient)
                if decoded is None or any(
                    not np.array_equal(a, b) for a, b in zip(decoded, expected_row, strict=True)
                ):
                    raise ValueError("a signed frame differed from the serial fixture")
                frames.append(
                    replace(
                        original,
                        seq=j,
                        t_ns=received,
                        hist=decoded[0],
                        distance_mm=decoded[1],
                        ambient=decoded[2],
                    )
                )
            worker.join(12)
            if worker.is_alive():
                raise TimeoutError("fixture failed to terminate")
    finally:
        os.close(slave)
        os.close(master)
    if failures:
        raise failures[0]
    if phase == "wall":
        diagnostic = Recording(
            "virtual",
            "serial-fixture",
            settings,
            rec.geometry,
            tuple(frames),
            "host-monotonic",
            "Virtual POSIX terminal only",
        )
        report = inspect_probe(loads(diagnostic.dumps()))
        if report["complete"] != 8 or report["negative_bins"] < 1:
            raise ValueError("diagnostic burst did not round-trip")
    return dict(
        phase=phase,
        frames=len(frames),
        first_bin=int(frames[0].hist[0, 0]),
        payload_bytes=len(data),
        payload_sha256=hashlib.sha256(data).hexdigest(),
        command_hex=expected.hex(),
    )


def check():
    if os.name != "posix":
        raise ValueError("optional serial fixture requires a POSIX terminal pair")
    stop = demo()
    return dict(
        source="simulated histograms over a POSIX pseudoterminal",
        recorded_hardware=False,
        physical_baud_verified=False,
        boot_ack_skipped=True,
        trials=[
            burst(rec, phase, start)
            for rec, phase, start in (
                (stop, "wall", 0),
                (stop, "empty", 24),
                (stop, "track", 124),
                (demo("empty"), "track", 124),
            )
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("work/virtual-uart.json"))
    args = p.parse_args()
    result = check()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_report(args.out, result)
    print("verified", sum(t["frames"] for t in result["trials"]), "virtual frames", args.out)
