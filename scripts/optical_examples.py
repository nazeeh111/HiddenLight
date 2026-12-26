"""Package first two linear, diffuse/empty transfer pairs and archived research outputs.

Only an exact match to the recorded content can display the sidecar. Neither
the truth nor the research output is part of an input to the instrument.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments import family_study as family
from experiments import transport as sim
from experiments.report import BASE, benchmark_hash, unpack
from hiddenlight import analyze, content_id
from hiddenlight.recording import canonical
from scripts.build_examples import save

BLOCKS = (211, 212)
PANELS = ("diffuse", "empty")


def build(folder):
    table = {}
    pilot = json.loads(family.FREEZE.read_bytes())
    tag = family.protocol()
    basis = family.basis_from(pilot)
    archived = {
        (r["block"], r["case"]): r
        for r in unpack(BASE / "families.jsonl.gz")
        if r["block"] in BLOCKS and r["case"] in PANELS and r["channel"] == "linear"
    }
    main = {
        (r["block"], r["case"]): r
        for r in unpack(BASE / "transport.jsonl.gz")
        if r["block"] in BLOCKS and r["case"] in PANELS and r["channel"] == "linear"
    }
    for i in BLOCKS:
        for channel, case, rec, truth in sim.synthesize(i):
            if channel != "linear" or case not in PANELS:
                continue
            name = f"{'panel' if case == 'diffuse' else 'control'}-{i}"
            row = archived[(i, case)]
            family.checked(row, tag, pilot["basis_sha256"])
            expected = main[(i, case)]
            if not (
                expected["inputs"] == row["inputs"] == benchmark_hash(rec)
                and expected["truth"] == row["truth"] == truth
            ):
                raise ValueError("unmatched optical studies")
            run = analyze(rec)
            split = row["data"]["trained-split"]
            replay = family.measure(rec, "trained-split", basis)
            if not split["calibration"] == replay["calibration"] == run.history[0].id:
                raise ValueError("different reference")
            slots = []
            for k, (f, o) in enumerate(zip(rec.frames, run.observations, strict=True)):
                if k < 48:
                    slots.append(
                        dict(
                            seq=f.seq,
                            t_ns=str(f.t_ns),
                            state="calibrating",
                            x_m=None,
                            z_m=None,
                            radius_m=None,
                            calibration=None,
                        )
                    )
                    continue
                j = k - 48
                standard = expected["data"]["consensus"]["frames"][j]
                s = split["frames"][j]
                verify = replay["frames"][j]
                if not (
                    (o.seq, o.state, o.x_m, o.z_m)
                    == (standard[0], standard[1], standard[3], standard[4])
                    and f.seq == s[0]
                    and s[:-2] == verify[:-2]
                ):
                    raise ValueError(f"different decision at {k}")
                slots.append(
                    dict(
                        seq=k,
                        t_ns=str(f.t_ns),
                        state=s[1],
                        x_m=s[3],
                        z_m=s[4],
                        radius_m=s[5],
                        calibration=split["calibration"],
                    )
                )
            identity = content_id(rec)
            labels = dict(
                name=name,
                source="simulated reference",
                content_sha256=identity,
                selection=f"Archived linear optical test, block {i}, {case}",
                fields=["event", "present", "x_m", "z_m"],
                slots=[None] * 48 + [[v[4], v[1], v[2], v[3]] for v in truth],
            )
            table[identity] = dict(
                reference=labels,
                readout=dict(
                    method="trained-split",
                    scope="archived causal simulation only",
                    protocol=tag,
                    basis_sha256=pilot["basis_sha256"],
                    block=i,
                    content_sha256=identity,
                    frames=slots,
                ),
            )
            save(rec, folder / (name + ".hlz"))
    if len(table) != 4:
        raise ValueError("incomplete optical examples")
    path = folder / "optical.json"
    payload = canonical(table) + b"\n"
    if not path.exists():
        with path.open("xb") as out:
            out.write(payload)
    if path.read_bytes() != payload:
        raise ValueError("existing sidecar differs from the verified replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    build(p.parse_args().folder)
