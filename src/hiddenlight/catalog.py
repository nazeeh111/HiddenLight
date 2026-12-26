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
    "panel-211": "Diffuse panel · 211",
    "control-211": "Empty optics · 211",
    "panel-212": "Diffuse panel · 212",
    "control-212": "Empty optics · 212",
}


def demo(name="stop"):
    if name in DEMOS and name not in ("stop", "empty", "faults", "ambiguous"):
        return load(ASSETS / (name + ".hlz"))
    return original(name)


@lru_cache(maxsize=1)
def _programs():
    return json.loads((ASSETS / "programs.json").read_bytes())


@lru_cache(maxsize=1)
def _optical():
    return json.loads((ASSETS / "optical.json").read_bytes())


def archived(source, identity):
    """Recorded predictions for a separate filter, joined only after replay."""
    if source == "simulation":
        return deepcopy(_optical().get(identity, {}).get("readout"))
    return None


def program(source, identity, count):
    """Never match a program by a caller-supplied name or mutable path."""
    if source != "simulation":
        return None
    labels = _programs().get(identity)
    if labels is None:
        labels = _optical().get(identity, {}).get("reference")
    if labels is None:
        return None
    if len(labels["slots"]) != count or labels["content_sha256"] != identity:
        raise ValueError("simulation reference and recording disagree")
    return deepcopy(labels)


def studies():
    """The same compact simulation report in both instrument interfaces."""
    return json.loads((ASSETS / "studies.json").read_bytes())
