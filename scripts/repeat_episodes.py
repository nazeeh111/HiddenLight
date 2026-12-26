"""Recompute the long empty-control campaign on a local C++17 toolchain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.fast import episodes


def repeat(folder):
    if folder.resolve() == episodes.BASE.resolve():
        raise ValueError("use a separate working directory")
    folder.mkdir(parents=True, exist_ok=True)
    trials = folder / "trials"
    receipt = folder / episodes.RECEIPT.name
    if not receipt.exists():
        episodes.run("check", trials, folder)
    episodes.verify_cross(json.loads(receipt.read_bytes()))
    original = episodes.RECEIPT
    try:
        episodes.RECEIPT = receipt
        episodes.run("test", trials, folder)
        episodes.run("report", trials, folder)
    finally:
        episodes.RECEIPT = original


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    repeat(p.parse_args().folder)
