"""Validate every embedded download and decision in a standalone demonstration.

Run with python -m scripts.check_demo path/to/HiddenLight.html from a checkout.
No browser, sensor, local server or optional libraries are needed.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from hiddenlight import analyze, content_id, demo, loads, reconstruct, replay, simulate
from hiddenlight.app import DEMOS
from hiddenlight.catalog import studies
from hiddenlight.challenge import exhibit


def optical_scores(frames, labels):
    hits = emitted = false = 0
    for row, label in zip(frames, labels, strict=True):
        if row["x_m"] is None:
            continue
        assert label is not None
        if not label[1]:
            false += 1
        if label[0] == "stationary":
            emitted += 1
            hits += math.dist([row["x_m"], row["z_m"]], label[2:]) <= 0.15
    return hits, emitted, false


def check_run(name, item):
    files = {key: base64.b64decode(raw, validate=True) for key, raw in item["downloads"].items()}
    d = item["run"]
    assert d["source"] == "simulation" and d["method"] == "consensus"
    assert set(files) == {"zip", "csv", "hlz"}
    rec = loads(files["hlz"])
    assert content_id(rec) == content_id(demo(name)) == d["content_sha256"]
    with zipfile.ZipFile(io.BytesIO(files["zip"])) as z:
        assert z.testzip() is None
        manifest = json.loads(z.read("manifest.json"))
        assert manifest == {k: d[k] for k in manifest if k != "sha256"} | {
            "sha256": manifest["sha256"]
        }
        assert set(z.namelist()) == set(manifest["sha256"]) | {"manifest.json"}
        for key, digest in manifest["sha256"].items():
            assert hashlib.sha256(z.read(key)).hexdigest() == digest
        reference = json.loads(z.read("simulated-reference.json"))
        assert reference == d["simulated_reference"] and reference["content_sha256"] == content_id(
            rec
        )
        assert len(reference["slots"]) == len(rec.frames)
        expected = {
            "panel-211": ((4, 58, 2), (76, 76, 0)),
            "panel-212": ((0, 31, 0), (5, 74, 0)),
            "control-211": ((0, 0, 5), (0, 0, 0)),
            "control-212": ((0, 0, 0), (0, 0, 4)),
        }
        if name in expected:
            archived = json.loads(z.read("optical-readout.json"))
            assert archived == d["optical_readout"]
            assert archived["content_sha256"] == content_id(rec)
            assert archived["method"] == "trained-split"
            for a, b in zip(archived["frames"], d["frames"], strict=True):
                assert all(a[k] == b[k] for k in ("seq", "t_ns", "calibration"))
            assert (
                tuple(optical_scores(item["frames"], reference["slots"]) for item in (d, archived))
                == expected[name]
            )
        else:
            assert "optical_readout" not in d and "optical-readout.json" not in z.namelist()
        assert z.read("recording.hlz") == files["hlz"] and z.read("tracks.csv") == files["csv"]
        raw = [json.loads(line) for line in z.read("tracks.jsonl").splitlines()]
        for k, background in d["backgrounds"].items():
            fit = json.loads(z.read(f"calibration/{k}.json"))
            assert fit["background"] == background and len(fit["noise"]) == 16
    comparison = item["confirmation"]
    strict = analyze(rec, method="predictive")
    assert comparison["method"] == "predictive" and comparison["policy"] == strict.policy
    assert comparison["content_sha256"] == content_id(rec)
    assert comparison["base_policy"] == d["policy"]["id"]
    decisions = replay(rec)
    assert comparison["withheld"] == [
        o.seq
        for o, q in zip(decisions, strict.observations, strict=True)
        if o.state == "tracking" and q.state != "tracking"
    ]
    for a, b in zip(comparison["frames"], strict.observations, strict=True):
        for k, v in a.items():
            if isinstance(v, float):
                assert math.isclose(getattr(b, k), v, abs_tol=1e-5, rel_tol=1e-5)
            else:
                assert (str(b.t_ns) if k == "t_ns" else getattr(b, k)) == v
    table = list(csv.DictReader(io.StringIO(files["csv"].decode())))
    assert len(rec.frames) == d["slots"]
    for i, (f, o, t, row, s) in enumerate(
        zip(rec.frames, decisions, table, raw, d["frames"], strict=True)
    ):
        assert i == f.seq == o.seq == s["seq"] == int(t["seq"]) == row["seq"]
        assert f.t_ns == o.t_ns == int(t["t_ns"]) == row["t_ns"] == int(s["t_ns"])
        assert s["hist"] == (None if f.hist is None else f.hist.tolist())
        assert s["distance_mm"] == (None if f.distance_mm is None else f.distance_mm.tolist())
        assert s["ambient"] == (None if f.ambient is None else f.ambient.tolist())
        assert s["state"] == t["state"] == o.state
        for k, v in o.row().items():
            if isinstance(v, float):
                assert math.isclose(row[k], v, rel_tol=1e-5, abs_tol=1e-5)
            else:
                assert row[k] == v
            if k != "t_ns":
                assert s[k] == row[k]
        assert all(
            (row[k] is not None) == (o.state == "tracking") for k in ("x_m", "z_m", "radius_m")
        )
    for mode, field in (("projected", "projected"), ("column-min", "offline")):
        value = reconstruct(rec, 124, 172, estimator=mode)
        assert value.estimator == item[field]["estimator"]
        assert np.allclose(item[field]["image"], value.image, rtol=1e-5, atol=1e-5)
        assert np.allclose(item[field]["grid_m"], value.grid)
    print(
        name,
        len(decisions),
        "synchronized decisions and both offline estimators verified",
        flush=True,
    )
    return decisions


def check(path):
    if not __debug__:
        raise ValueError("run with assertions enabled")
    html = path.read_text()
    assert "LOCAL_TOKEN" not in html and "<script src=" not in html
    assert "data:font/woff2;base64," in html
    start = '<script type="application/json" id="embedded">'
    assert html.count(start) == 1
    data = json.loads(html.split(start)[1].split("</script>")[0])
    assert data["names"] == DEMOS and set(data["runs"]) == set(DEMOS)
    assert data["studies"] == studies()
    results = {k: check_run(k, v) for k, v in data["runs"].items()}
    a, b = results["stop"], results["empty"]
    _, truth = simulate("stop")
    hold = [(v, t) for v, t in zip(a, truth, strict=True) if t.event == "stationary"]
    assert len(hold) == 104
    assert all(
        o.state == "tracking" and math.dist([o.x_m, o.z_m], [t.x, t.z]) <= 0.15 for o, t in hold
    )
    assert all(o.x_m is None for o in b)
    assert all(
        (x.seq, x.t_ns, x.calibration) == (y.seq, y.t_ns, y.calibration)
        for x, y in zip(a, b, strict=True)
    )
    for i in [218, 229]:
        assert (
            results["post-exit"][i].state == "tracking" and results["column-empty"][i].x_m is None
        )
        for k in ("post-exit", "column-empty"):
            assert data["runs"][k]["run"]["simulated_reference"]["slots"][i][1] is False
    visits = exhibit()
    for k, s in data["challenge"]["cases"].items():
        assert visits["cases"][k]["decision"]["state"] == s["decision"]["state"]
        assert np.allclose(s["image"], visits["cases"][k]["image"], atol=0.0011)
    assert set(data["challenge"]["cases"]) == {"repeat", "target", "twin", "echo"}
    print("104/104 stationary hits, 0/242 empty emissions. Paired visits checked.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("html", type=Path)
    check(p.parse_args().html)
