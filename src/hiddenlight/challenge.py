"""Paired sensor-free demonstration with a real acquisition boundary."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .parallax import WINDOW, _observation, confirm, contrast, plan
from .recording import load

ROOT = Path(__file__).with_name("examples") / "registered"


def view_pair(case):
    """Use a second captured stream. 'twin' intentionally shares all target bytes."""
    if case not in ("repeat", "echo", "target", "twin"):
        raise ValueError("choose repeat, echo, target or twin")
    first = load(ROOT / "first.hlz")
    p = plan(first)
    name = "target" if case == "twin" else case
    second = load(ROOT / (name + ".hlz"))
    return p, second


def example(case="target"):
    p, second = view_pair(case)
    if case == "repeat":
        result = contrast(p, second, 0.0)
        decision = dict(
            state="insufficient",
            dx_m=0.0,
            p_value=None,
            score=result.score,
            position_m=None,
            warning="Repeated geometry. This return cannot separate the two hypotheses.",
        )
    else:
        decision = confirm(p, second)
    return dict(
        case=case,
        plan=p.summary(),
        decision=decision,
        example="simulation",
        frames=len(p.first.frames) + len(second.frames),
    )


@lru_cache(maxsize=1)
def exhibit():
    """Return plots only for the bundled simulations, never for a device session."""
    result = dict(bins=WINDOW.tolist(), cases={})
    for case in ("repeat", "target", "echo", "twin"):
        p, second = view_pair(case)
        if case == "repeat":
            result["first"] = np.round(_observation(p.first)[0].reshape(16, -1), 3).tolist()
        result["cases"][case] = dict(
            **example(case), image=np.round(_observation(second)[0].reshape(16, -1), 3).tolist()
        )
    return result
