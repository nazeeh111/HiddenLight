"""Retrospective diagnostic on unchanged streams after observing post-exit errors.

Apply the independently frozen sequential readout, without optimizing its
parameters. Keep this separate from the 24-block prospective replication.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .bench import evaluate, read_result, write_result
from .design import Trial, trials
from .predictive import FREEZE, INDEX, measure, protocol
from .report import BASE, benchmark_hash, pack, save_report, unpack

COMPARED = ("consensus", "grid-check", "particle-check", "cnn")


def diagnose(takes):
    errors = []
    post = 0
    for row in takes:
        truth = row["truth"]
        if row["trial"]["case"] == "empty":
            continue
        assert truth[163][1] and truth[164][4] == "exit"
        last = truth[163][2:4]
        for j in range(164, 193):
            assert not truth[j][1]
            post += 1
            f = row["frames"][j]
            if f[1] == "tracking":
                errors.append(
                    dict(
                        trial=Trial(**row["trial"]).key,
                        drift=row["trial"]["drift"],
                        seq=f[0],
                        elapsed_slots=j - 164,
                        distance_from_last_m=math.dist(last, f[3:5]),
                    )
                )
    return dict(
        post_exit_slots=post,
        emissions=len(errors),
        beyond_15cm=sum(r["distance_from_last_m"] > 0.15 for r in errors),
        at_least_200ms_after_exit=sum(r["elapsed_slots"] >= 5 for r in errors),
        takes_affected=len({r["trial"] for r in errors}),
        by_change=dict(Counter(r["drift"] for r in errors)),
        events=errors,
    )


def paired_refs(folder=None):
    if folder:
        return {
            m: [read_result(folder / (t.key + "-" + m + ".json.gz")) for t in trials("test")]
            for m in COMPARED
        }
    rows = unpack(BASE / "online.jsonl.gz")
    return {m: [r for r in rows if r["method"] == m] for m in COMPARED}


def summarize(rows, base):
    tag = protocol()
    if json.loads(FREEZE.read_text())["protocol"] != tag:
        raise ValueError("different sequential readout")
    eligible = []
    for t, r, parent in zip(trials("test"), rows, base["consensus"], strict=True):
        if (
            r["trial"] != asdict(t)
            or parent["trial"] != r["trial"]
            or r["protocol"] != tag
            or r["inputs"] != parent["inputs"]
            or r["fields"] != list(INDEX)
        ):
            raise ValueError("unsynchronized trials")
        converted = []
        for y, f in zip(r["data"], parent["frames"], strict=True):
            if y[0] == "tracking" and (f[1] != "tracking" or math.dist(y[2:4], f[3:5]) > 1e-6):
                raise ValueError("sequential readout changed a proposal")
            converted.append([f[0], *y[:5], None, None, *y[-2:]])
        eligible.append(dict(trial=r["trial"], truth=parent["truth"], frames=converted))
    by_method = {k: diagnose(v) for k, v in base.items()}
    by_method["predictive"] = diagnose(eligible)
    return dict(
        scope="retrospective, same primary simulations",
        post_exit=by_method,
        secondary=evaluate(eligible),
        reference_s=len(rows) * 1.92,
        empty_reference_frames=len(rows) * 24,
    )


def run(out):
    tag = protocol()
    if json.loads(FREEZE.read_text())["protocol"] != tag:
        raise ValueError("bad freeze")
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for t in trials("test"):
        path = out / (t.key + ".gz")
        if not path.exists():
            rec, _ = t.inputs()
            item = dict(
                trial=asdict(t),
                protocol=tag,
                inputs=benchmark_hash(rec),
                fields=INDEX,
                data=measure(rec, "predictive"),
            )
            write_result(path, item)
        rows.append(read_result(path))
        print(t.key, flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path)
    p.add_argument("--references", type=Path)
    p.add_argument("--out", type=Path, default=BASE)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    name = "withdrawal.jsonl.gz"
    rows = run(args.run) if args.run else unpack(BASE / name)
    report = summarize(rows, paired_refs(args.references))
    if args.run:
        path = args.out / name
        if path.exists():
            if rows != unpack(path):
                raise ValueError("existing run differs")
        else:
            with path.open("xb") as f:
                f.write(pack(rows))
    save_report(args.out / "withdrawal.json", report)
    print({k: v["emissions"] for k, v in report["post_exit"].items()})
