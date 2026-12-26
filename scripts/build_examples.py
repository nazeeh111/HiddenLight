"""Regenerate public recordings from simulation. Refuse to replace other data."""

import argparse
from pathlib import Path

from experiments.paired.scene import acquire, world
from hiddenlight import load, simulate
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
    for name in ("stop", "empty", "faults", "ambiguous"):
        rec, _ = simulate(name)
        save(rec, root / (name + ".hlz"))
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
