"""Derive the viewer's diagnostic pairs from the fixed whole-take experiment."""

from __future__ import annotations

import numpy as np

from experiments.fast.episodes import METHODS, decode


def seconds(signal):
    if signal.shape != (1500,):
        raise ValueError("one full simulated minute required")
    return signal.reshape(60, 25).sum(axis=1).tolist()


def build(rows, report):
    selected = {}
    for r in rows:
        if r["block"] > 330:
            continue
        emit, _, hit = decode(r)
        slot = selected.setdefault(r["block"], {"reference": r["reference"]})
        if r["reference"] != slot["reference"] or r["case"] in slot:
            raise ValueError("different reference or repeated take")
        if r["case"] == "empty":
            slot["empty"] = [dict(total=int(e.sum()), seconds=seconds(e[46:])) for e in emit.T]
        else:
            slot[r["case"]] = [
                dict(hits=seconds(e[46:] & hit[46:]), far=seconds(e[46:] & ~hit[46:]))
                for e in emit.T
            ]
    if sorted(selected) != list(range(301, 331)):
        raise ValueError("incomplete paired subset")
    pairs = [dict(block=i, **selected[i]) for i in sorted(selected)]
    summary = []
    for j, name in enumerate(METHODS):
        d = report["methods"][name]
        for k, m in d["positive_by_level"].items():
            n = np.array([sum(v[k][j]["hits"]) for v in pairs])
            clear = np.array([v["empty"][j]["total"] == 0 for v in pairs])
            if (
                m["retained"] != n.sum()
                or m["unbroken"] != (n == 1500).sum()
                or m["jointly_successful"] != ((n >= 1350) & clear).sum()
            ):
                raise ValueError("paired view differs from episode summary")
        summary.append(
            dict(
                affected=d["empty_takes_with_emission"],
                n=d["empty_takes"],
                upper=d["upper_95"],
                false=d["empty_false"],
            )
        )
    return dict(
        title="One-minute pairs",
        scope="300 empty takes · 30 paired target runs per strength · cycling illumination",
        controls=summary,
        pairs=pairs,
    )
