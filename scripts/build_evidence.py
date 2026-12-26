"""Reduce checked simulation reports to the local app's read-only comparison tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from experiments.report import unpack
from hiddenlight.recording import canonical
from scripts import hold_view

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src/hiddenlight/examples/studies.json"
LABELS = {
    "consensus": "Motion + columns",
    "predictive": "Sequential confirmation",
    "guarded": "Motion only, projected",
    "grid-check": "Grid + columns",
    "particle-check": "Particles + columns",
    "particle": "Bernoulli particles",
    "grid": "Bernoulli grid",
    "ema": "Updating mean",
    "gated-ema": "Gated mean",
    "fixed": "Zone timing, fixed",
    "nominal": "Global timing, projected",
    "nominal-fixed": "Global timing, fixed",
    "cnn": "Temporal CNN",
    "upstream": "Upstream particle filter",
    "upstream-reject": "Upstream + rejection",
    "mixed": "Fixed mixture",
    "diagonal": "Diagonal",
    "common-average": "Common, average",
    "common-split": "Common, split",
    "trained-average": "Trained, average",
    "trained-split": "Trained, split",
    "original-fixed": "Original, fixed",
    "original-expanded": "Original, expanded",
    "displaced-fixed": "Displaced, fixed",
    "displaced-expanded": "Displaced, expanded",
    "pulse-fixed": "Five directions",
    "pulse-expanded": "Expanded",
    "pulse-contrast": "Contrast",
    "pulse-level-check": "Level + panel check",
    "pulse-contrast-check": "Contrast + panel check",
    "stale": "Stale reference",
    "renewed": "New empty reference",
}


def row(name, v):
    def value(key, other):
        return v[key] if key in v else v[other]

    present = value("present", "presence")
    hits = value("localizations", "hits")
    timely = value("timely", "timely_hits")
    error = v["p90_error_m"]
    ms = value("p95_ms", "wall_p95_ms")
    failures = []
    if v["false"] > 0.01 * v["empty"]:
        failures.append("false positions")
    if error is None:
        failures.append("error undefined")
    elif error > 0.15:
        failures.append("position error")
    if ms > 40:
        failures.append("latency")
    if (not failures) != value("meets_all_limits", "qualifies"):
        raise ValueError("table disagrees with recorded limits")
    if not (
        0 <= v["retained"] <= v["stationary"] <= present
        and 0 <= timely <= hits <= present
        and 0 <= v["false"] <= v["empty"]
    ):
        raise ValueError("invalid count")
    return dict(
        name=LABELS[name],
        present=present,
        hits=hits,
        timely=timely,
        stationary=v["stationary"],
        retained=v["retained"],
        empty=v["empty"],
        false=v["false"],
        p90_m=error,
        p95_ms=ms,
        failed=failures,
    )


def group(title, scope, description, observations, methods):
    values = [row(k, observations[k]) for k in methods]
    if len({(v["present"], v["stationary"], v["empty"]) for v in values}) != 1:
        raise ValueError("unpaired comparison")
    return dict(title=title, scope=scope, description=description, rows=values)


def add_queue(section, clocks):
    """A second timing definition on the same decisions and errors."""
    for m, q in zip(section["rows"], clocks, strict=True):
        if not 0 <= q["fifo_timely"] <= m["timely"] or q["fifo_p95_ms"] + 1e-7 < m["p95_ms"]:
            raise ValueError("queue cannot shorten service time")
        missed = [reason for reason in m["failed"] if reason != "latency"]
        if q["fifo_p95_ms"] > 40:
            missed.append("latency")
        m["queue"] = dict(timely=q["fifo_timely"], p95_ms=q["fifo_p95_ms"], failed=missed)


def pair_options(group, source, prefix="", optical=False):
    """Match methods by key. Never infer the table order from a serialized mapping."""
    methods = {
        LABELS["pulse-" + k] if optical else LABELS[k.removeprefix(prefix)]: v
        for k, v in source.items()
        if k.startswith(prefix) and (prefix or not k.startswith("native-"))
    }
    chosen = [methods[row["name"]] for row in group["rows"]]
    options = []

    def add(title, path, blocks=False):
        rows = []
        for record in chosen:
            d = record
            for k in path:
                d = d[k]
            if not (
                0
                <= d["queued"]
                <= d["timely"]
                <= d["joint"]
                <= d["clear_control"]
                <= d["held"]
                <= d["n"]
                and 0 <= d["unbroken"] <= d["joint"]
                and d["n"]
            ):
                raise ValueError("inconsistent paired counts")
            rows.append(d)
        if len({v["n"] for v in rows}) != 1:
            raise ValueError("unmatched paired scope")
        options.append(dict(title=title, rows=rows, blocks=blocks))

    add("All pairs", ["all"])
    if optical:
        for k, label in [
            ("lamp", "Lamp only"),
            ("early", "Early source"),
            ("unlit", "During stop"),
            ("both", "Source and lamp"),
        ]:
            add(label, ["by_condition", k])
        add("All blocks", ["blocks"], True)
        for k, label in [
            ("lamp", "Lamp"),
            ("early", "Early"),
            ("unlit", "During stop"),
            ("both", "Both"),
        ]:
            for v in [600, 1200]:
                add(f"{label} · {v} · blocks", ["by_cell", f"{k}-{v}"], True)
    else:
        for key, label in [
            ("quiet", "Quiet"),
            ("ramp", "Ramp"),
            ("step", "Step"),
            ("sweep", "Sweep"),
            ("local", "Local interference"),
        ]:
            add(label, ["by_drift", key])
    group["joint"] = options


def evidence():
    files = {}

    def read(key):
        filename = key + ".json"
        raw = (ROOT / "results" / filename).read_bytes()
        files[filename] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    main = read("online")
    seq = read("predictive")
    fast = read("fast")
    first = group(
        "Short stops",
        "80 takes · 40 stops · 40 empty controls · 4 simulated rooms",
        "Stationary counts the first 4.16 s stop. On the 23-frame return holds the motion and column rule localized 873 of 920 frames. All 19 false positions occurred after exit. The 40 wholly empty controls had none. The upstream row runs the pinned algorithm on these simulations.",
        main["profiles"],
        [
            "consensus",
            "grid-check",
            "particle-check",
            "cnn",
            "upstream",
            "upstream-reject",
            "grid",
            "particle",
            "ema",
            "gated-ema",
            "guarded",
            "fixed",
            "nominal",
            "nominal-fixed",
        ],
    )
    long = group(
        "Longer holds",
        "96 takes · 24 new blocks · changing light and localized interference",
        "Sequential confirmation checks the previous location against each new sample. The stricter rule cleared all 24 empty takes here, while missing additional positives. The study includes two 60-second holds and one short stop per block.",
        {k: m["pooled"] for k, m in seq["methods"].items()},
        ["consensus", "predictive"],
    )
    clock = group(
        "Compiled timing",
        "80 reused takes · one thread · common 625-position search",
        "This timing run repeated the same short recordings in C++. Both readouts passed the pooled limits. With an illustrative queue at 25 Hz, delays rose above budget. These times exclude sensor transfer and display.",
        fast["methods"],
        ["consensus", "grid-check"],
    )
    groups = [first, long, clock]
    surface = read("transport")
    paths = read("families")
    interference = read("generalization")["profiles"]
    renewal = read("refresh")["profiles"]["all"]
    four = {
        f"{case}-{method}": interference[case][method]
        for case in ("original", "displaced")
        for method in ("fixed", "expanded")
    }
    groups.extend(
        [
            group(
                "Finite panels",
                "144 takes · 24 blocks · directional and diffuse surfaces",
                "This second renderer integrates many possible light paths. The two synthetic detectors draw separate samples. Error is measured against the panel centre.",
                surface["profiles"]["all"],
                ["consensus", "predictive", "diagonal", "mixed"],
            ),
            group(
                "Two path models",
                "Same 144 finite-panel takes · separate timing run",
                "Split filters keep two possible return paths per position. Trained variants remove five patterns learned from eight pilot empty takes. Each cell uses the same confirmation rule.",
                paths["profiles"]["all"],
                ["common-average", "common-split", "trained-average", "trained-split"],
            ),
            group(
                "Moved interference",
                "96 matched pairs · 16 blocks · shared prefixes",
                "The interfering source moves one column and 2.75 bins in the displaced condition. Expanded filters remove translated pilot patterns. Stationary totals include 24 frames before the change and 52 after.",
                four,
                list(four),
            ),
            group(
                "New empty reference",
                "96 matched pairs · 16 new blocks · one cleared room per calibration",
                "Both filters see the same wall and scene. Only their earlier empty frames differ. A new reference measures the persistent interference after the room is cleared. This starts a new session.",
                renewal,
                ["stale", "renewed"],
            ),
        ]
    )
    archive = ROOT / "results/episodes.jsonl.gz"
    files[archive.name] = hashlib.sha256(archive.read_bytes()).hexdigest()
    groups.append(hold_view.build(unpack(archive), read("episodes")))
    extra = read("operating")["studies"]

    def attach(j, study, keys):
        if [LABELS[k] for k in keys] != [v["name"] for v in groups[j]["rows"]]:
            raise ValueError("queue row order differs")
        add_queue(groups[j], [extra[study][k] for k in keys])

    add_queue(clock, [fast["methods"][k]["queue_model"] for k in ("consensus", "grid-check")])
    attach(3, "transport", ["consensus", "predictive", "diagonal", "mixed"])
    attach(4, "families", ["common-average", "common-split", "trained-average", "trained-split"])
    add_queue(
        groups[5], [extra["generalization-" + key.split("-")[0]][key.split("-")[1]] for key in four]
    )
    attach(6, "refresh", ["stale", "renewed"])
    experiment = read("pulse")
    profiles = experiment["profiles"]
    arms = experiment["arms"]
    result = profiles["contrast-check"]
    period = result["change"]
    description = (
        "The panel check tests whether an entering reflector explains a change better than a new interference source. "
        "The main window starts the instant the source appears during a stop. "
        f"Checked contrast localized {period['hits']:,} of {period['slots']:,} frames in those windows, including any selection delay. "
        f"It produced a position in {result['false_empty_takes']} of 80 entirely empty takes. "
        "The table also counts all other frames in the study."
    )
    fresh = group(
        "Unannounced source",
        "240 takes · 40 new blocks · common 624 states · one thread",
        description,
        {"pulse-" + k: profiles[k] for k in arms},
        ["pulse-" + k for k in arms],
    )
    add_queue(fresh, [profiles[k]["queue"] for k in arms])
    aligned = read("onset")["test"]["profiles"]
    fresh["aligned"] = [aligned[k]["aligned"] for k in arms]
    groups.append(fresh)
    paired = read("joint")
    pair_options(first, paired["short"])
    pair_options(clock, paired["short"], prefix="native-")
    pair_options(fresh, paired["pulse"], optical=True)
    return dict(source="simulation", studies=groups, reports=files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    data = canonical(evidence()) + b"\n"
    if not a.out.exists():
        with a.out.open("xb") as stream:
            stream.write(data)
    if a.out.read_bytes() != data:
        raise ValueError("report changed. Inspect the comparison and select a new path.")
    print(hashlib.sha256(data).hexdigest(), a.out)
