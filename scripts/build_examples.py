"""Regenerate public recordings from simulation. Refuse to replace other data."""

import argparse
import json
from pathlib import Path

from experiments.paired.scene import acquire, world
from hiddenlight import content_id, load, simulate
from hiddenlight.parallax import plan


def save(rec, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        rec.save(path)
    check = load(path)
    if check.dumps() != rec.dumps() or check.source != "simulation":
        raise ValueError(f"mismatch at {path}, retain original and compare in another directory")
    print(path, rec.session, len(rec.frames))


def main(root):
    programs = {}
    for name in ("stop", "empty", "faults", "ambiguous", "post-exit", "column-empty"):
        selected = name in ("post-exit", "column-empty")
        if selected:
            rec, truth = simulate(
                "stop" if name == "post-exit" else "empty", 201104, room=11, obj=11, drift="local"
            )
        else:
            rec, truth = simulate(name)
        save(rec, root / (name + ".hlz"))
        identity = content_id(rec)
        programs[identity] = dict(
            name=name,
            source="simulated reference",
            content_sha256=identity,
            selection="selected test example, session 2011"
            if selected
            else "demonstration outside evaluation",
            fields=["event", "present", "x_m", "z_m"],
            slots=[
                [r.event, r.present, r.x, r.z] if r.present is not None else None for r in truth
            ],
        )
    data = json.dumps(programs, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    output = root / "programs.json"
    if output.exists() and output.read_text() != data:
        raise ValueError("programs differ, select a fresh directory")
    if not output.exists():
        with output.open("x") as f:
            f.write(data)
    w = world(10)
    a = acquire(w)
    dx = plan(a).offset
    for name, rec in [
        ("first", a),
        ("repeat", acquire(w, 0)),
        ("target", acquire(w, dx)),
        ("echo", acquire(w, dx, rho=0)),
    ]:
        save(rec, root / "registered" / (name + ".hlz"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
