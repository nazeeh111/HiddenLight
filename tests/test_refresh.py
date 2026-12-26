from copy import deepcopy

import numpy as np
import pytest

from experiments import refresh
from experiments.generalization import BLOCKS
from experiments.report import benchmark_hash


def test_separate_illumination_references_same_measurements():
    assert len(refresh.TEST) == 16 and set(refresh.TEST).isdisjoint((*BLOCKS, *refresh.PILOT))
    for c, k, y, a, b in refresh.draws(786):
        assert a.settings.firmware.endswith(c) and (k == "empty") == all(not t[1] for t in y)
        assert len(y) == 152 and a.settings == b.settings and a.geometry == b.geometry
        assert benchmark_hash(a.prefix(24)) == benchmark_hash(b.prefix(24))
        assert benchmark_hash(a.prefix(48)) != benchmark_hash(b.prefix(48))
        for i, (old, new) in enumerate(zip(a.frames, b.frames, strict=True)):
            if 24 <= i < 48:
                assert not np.array_equal(old.hist, new.hist)
                assert new.phase == "empty"
            else:
                assert old.payload() == new.payload()


def test_missing_arm_or_mismatched_scene_rejected():
    from experiments.transport import CHANNELS, PANELS, program, room

    tag = refresh.protocol()
    rows = []
    for c in CHANNELS:
        for k in PANELS:
            truth = list(program(room(790), k))
            data = {}
            for key in refresh.ARMS:
                data[key] = dict(
                    inputs=c + k + key,
                    wall=c + "wall",
                    reference=c + key,
                    standardized=c + k + "stale",
                    frames=[
                        [y[0], "insufficient", "weak", None, None, None, 0, 0, 1, 1] for y in truth
                    ],
                )
            rows.append(
                dict(
                    block=790,
                    case=k,
                    channel=c,
                    protocol=tag,
                    unit="simulation",
                    source="simulation",
                    truth=truth,
                    references=[24, 24],
                    hz=25,
                    fields=refresh.FIELDS,
                    order=refresh.ARMS,
                    data=data,
                )
            )
    refresh.validate(rows, [790])
    with pytest.raises(ValueError, match="groups"):
        refresh.validate(rows[:-1], [790])
    bad = deepcopy(rows)
    bad[2]["data"]["renewed"]["standardized"] = "bad"
    with pytest.raises(ValueError, match="mismatched"):
        refresh.validate(bad, [790])
    bad = deepcopy(rows)
    bad[2]["data"]["renewed"]["reference"] = bad[2]["data"]["stale"]["reference"]
    with pytest.raises(ValueError, match="copied"):
        refresh.validate(bad, [790])
