"""Run the three pinned consumer-nlos paper entry points and check their outputs.

Only run on a clean, trusted copy of the upstream code. The original AMS script
reads pickled NumPy data. Never point it at other captures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

from .upstream import COMMIT, check

TASKS = {
    "tracking": ("st_spad_person_tracking", 475, 14.0),
    "cam_localization": ("st_spad_cam_localization", 358, 12.8),
    "reconstruction": ("ams_U_reconstruction", 36, None),
}


def hash_array(x):
    a = np.ascontiguousarray(x)
    if not np.isfinite(a).all():
        raise ValueError("non-finite output")
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
    }


def read_particles(path):
    import torch
    from numpy._core.multiarray import _reconstruct

    allowed = [
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        _reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype(np.float32)),
        type(np.dtype(np.float64)),
    ]
    with torch.serialization.safe_globals(allowed):
        obj = torch.load(path, map_location="cpu", weights_only=True)
    return np.asarray(obj["particles"]), np.asarray(obj["scores"])


def render(particles, file, fps, camera):
    """Independent display fallback when the platform H.264 codec is unavailable."""
    import cv2

    writer = cv2.VideoWriter(
        str(file), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), fps, (560, 480)
    )
    if not writer.isOpened():
        raise RuntimeError("MJPEG writer unavailable")

    def pixel(x, z):
        return (np.rint(390 + 175 * x).astype(int), np.rint(65 + 175 * z).astype(int))

    try:
        for i, p in enumerate(particles):
            img = np.full((480, 560, 3), 245, np.uint8)
            for x in np.arange(-2, 1, 0.5):
                cv2.line(img, pixel(x, 0), pixel(x, 2), (215, 215, 215))
            for z in np.arange(0, 2.1, 0.5):
                cv2.line(img, pixel(-2, z), pixel(0.82, z), (215, 215, 215))
                cv2.putText(
                    img, f"{z:.1f}", (4, pixel(0, z)[1] + 4), 0, 0.4, (80, 80, 80), 1, cv2.LINE_AA
                )
            cx, cy = pixel(p[:, 0], p[:, 2])
            mask = (cx >= 40) & (cx < 535) & (cy >= 65) & (cy < 416)
            img[cy[mask], cx[mask]] = (182, 129, 67)
            mean = p.mean(0)
            cv2.drawMarker(img, pixel(mean[0], mean[2]), (20, 20, 160), cv2.MARKER_CROSS, 17, 2)
            label = "Camera" if camera else "Object"
            cv2.putText(
                img,
                f"{label} particles   /   frame {i + 1}   /   no ground truth",
                (36, 32),
                0,
                0.57,
                (55, 55, 55),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                f"X {mean[0]:+.2f} m     Z {mean[2]:.2f} m",
                (40, 450),
                0,
                0.55,
                (55, 55, 55),
                1,
                cv2.LINE_AA,
            )
            writer.write(img)
    finally:
        writer.release()


def video_count(path):
    import cv2

    if not path.exists() or path.stat().st_size == 0:
        return 0
    reader = cv2.VideoCapture(
        str(path), cv2.CAP_OPENCV_MJPEG if path.suffix == ".avi" else cv2.CAP_ANY
    )
    count = 0
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            if frame is None or frame.max() == frame.min():
                raise ValueError("flat video frame")
            count += 1
    finally:
        reader.release()
    return count


def verify_root(root):
    root = check(root)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain", "--", "paper", "canons"):
        raise ValueError("use a clean pinned consumer-nlos checkout")
    for task, (name, _, _) in TASKS.items():
        folder = root / "paper/captured_data" / name
        expected = set(git("ls-files", "--", str(folder)).splitlines())
        actual = {str(x.relative_to(root)) for x in folder.iterdir() if x.is_file()}
        if actual != expected:
            raise ValueError(f"input file set changed for {task}")
    return root


def collect(root, task):
    name, n, fps = TASKS[task]
    src = root / "paper/captured_data" / name
    dst = root / "paper/results" / name
    meta = dict(
        input_files=len(list(src.glob("*.np*"))),
        independent_truth=False,
        data_tree=subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD:paper/captured_data/" + name], text=True
        ).strip(),
    )
    if task == "reconstruction":
        with np.load(dst / "volume.npz", allow_pickle=False) as z:
            a = z["vol"]
        if (
            a.shape != (40, 40, 20)
            or np.ptp(a) == 0
            or not (dst / "backprojection.png").stat().st_size
        ):
            raise ValueError("invalid reconstruction")
        meta.update(
            volume=hash_array(a),
            used=n,
            peak_index=list(map(int, np.unravel_index(a.argmax(), a.shape))),
            sensor="AMS",
            mode="offline",
            ignored="iter_0.npy",
        )
    else:
        particles, scores = read_particles(dst / "particles.pth")
        if particles.shape != (n, 1000, 3) or scores.shape != (n, 1000):
            raise ValueError("unexpected upstream output shape")
        means = particles.mean(1, dtype="float64")
        original = video_count(dst / "out.mp4")
        displayed = original
        if original != n:
            fallback = dst / "particle-preview.avi"
            if not fallback.exists():
                render(particles, fallback, fps, task == "cam_localization")
            displayed = video_count(fallback)
            if displayed != n:
                raise ValueError("incomplete replacement video")
        meta.update(
            mode="processed replay",
            sensor="ST",
            particles=hash_array(particles),
            scores=hash_array(scores),
            first_mean_m=means[0].round(6).tolist(),
            last_mean_m=means[-1].round(6).tolist(),
            original_decoded_frames=original,
            preview="original" if original == n else "independent MJPEG fallback",
            checked_video_frames=displayed,
        )
    return meta


def run_script(root, task):
    import torch

    dst = root / "paper/results" / TASKS[task][0]
    if dst.exists():
        raise FileExistsError(f"{dst.name} exists. Inspect with --collect before another run.")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    here = Path.cwd()
    os.chdir(root / "paper")
    sys.path.insert(0, str(root / "paper"))
    try:
        runpy.run_path(task + ".py", run_name="__main__")
    except RuntimeError as exc:
        if "Failed to open video writer" not in str(exc):
            raise
        print("AVC writer unavailable. Checking the particle export.", file=sys.stderr)
    finally:
        os.chdir(here)
        sys.path.pop(0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--collect", action="store_true", help="only inspect existing results")
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--out", type=Path, default=Path("work/upstream.json"))
    args = p.parse_args()
    root = verify_root(args.root)
    import cv2
    import matplotlib
    import scipy
    import torch
    import tqdm
    import yaml

    result = dict(
        upstream=COMMIT,
        seed=42,
        threads=1,
        python=platform.python_version(),
        versions={
            m.__name__: m.__version__ for m in [np, torch, scipy, cv2, matplotlib, yaml, tqdm]
        },
        results={},
    )
    for task in [args.task] if args.task else TASKS:
        if not args.collect:
            run_script(root, task)
        result["results"][task] = collect(root, task)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(args.out)


if __name__ == "__main__":
    main()
