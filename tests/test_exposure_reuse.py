from dataclasses import replace

import numpy as np
import pytest

from experiments.paired.scene import acquire, world
from experiments.paired.tolerance import DX, Maps
from hiddenlight.parallax import contrast, plan


def test_fresh_pose_cannot_relabel_a_previous_burst():
    scene = world(10)
    a = acquire(scene)
    b = acquire(scene, DX)
    proposal = plan(a)
    alternative = Maps(a)
    assert np.isfinite(contrast(proposal, b, DX).score)
    assert np.isfinite(alternative.read(b)["fixed"])
    # Preserve every second-view field except the histogram values, so this
    # also covers the more subtle case where sensors report updated ranges.
    for copied in (range(len(a.frames)), [2], [13], [30]):
        frames = list(b.frames)
        for idx in copied:
            frames[idx] = replace(frames[idx], hist=a.frames[idx].hist.astype(np.int64))
        stale = replace(b, frames=tuple(frames))
        with pytest.raises(ValueError, match="reused histogram"):
            contrast(proposal, stale, DX)
        with pytest.raises(ValueError, match="reused histogram"):
            alternative.read(stale)
    repeated = replace(a.frames[-1], hist=a.frames[1].hist.astype(np.int16))
    stale = replace(a, frames=(*a.frames[:-1], repeated))
    with pytest.raises(ValueError, match="reused histogram"):
        plan(stale)
    with pytest.raises(ValueError, match="reused histogram"):
        Maps(stale)
