"""Bundled simulation streams. Programmed truth is a separate display sidecar."""

from __future__ import annotations

import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from .recording import demo as original
from .recording import load

ASSETS = Path(__file__).with_name("examples")
DEMOS = {
    "stop": "Stop and return",
    "empty": "Empty scene",
    "post-exit": "False track after exit",
    "column-empty": "Local interference, empty",
    "faults": "Dropouts and remount",
    "ambiguous": "Static onset",
}


def demo(name="stop"):
    if name in ("post-exit", "column-empty"):
        return load(ASSETS / (name + ".hlz"))
    return original(name)


@lru_cache(maxsize=1)
def _programs():
    return json.loads((ASSETS / "programs.json").read_bytes())


def program(source, identity, count):
    """Never match a program by a caller-supplied name or mutable path."""
    if source != "simulation":
        return None
    labels = _programs().get(identity)
    if labels is None:
        return None
    if len(labels["slots"]) != count or labels["content_sha256"] != identity:
        raise ValueError("simulation reference and recording disagree")
    return deepcopy(labels)
