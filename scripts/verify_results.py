"""Recompute released study summaries from the traces, without PyTorch or USB.

Use --samples to regenerate selected exposures and verify their signal digests.
Elapsed times are observed data. This verifier never overwrites study results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments import (
    endurance_report,
    family_study,
    generalization,
    predictive_report,
    refresh,
    report,
    route_report,
    transport_report,
    validation,
    windows,
    withdrawal,
)
from experiments.bench import frozen
from experiments.design import DRIFTS, Trial, trials
from experiments.fast import episodes
from experiments.fast import report as fast
from experiments.paired import report as views
from experiments.paired import study, tolerance, tolerance_report
from hiddenlight import analyze, content_id, demo, replay
from hiddenlight.analysis import PUBLISHED_COMMIT, PUBLISHED_DATA
from hiddenlight.recording import canonical
from scripts import audit_pilots, check_training, joint, onset, operating, secondary
from scripts.compare import same

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def get(name):
    return json.loads((RESULTS / f"{name}.json").read_bytes())


def read(name):
    return report.unpack(RESULTS / f"{name}.jsonl.gz")


def offline():
    d = get("intervals")
    if (d["first"], d["last"], d["threshold"], d["protocol"]) != (
        124,
        172,
        6.0,
        frozen()["protocol"],
    ):
        raise ValueError("unexpected offline interval")
    rows = d["rows"]
    same([r["key"] for r in rows], [t.key for t in trials("test")])
    for v in rows:
        assert v["used"] == 49 and (v["score"] >= 6) == (v["estimate"] is not None)
        assert v["positive"] == (v["reference"] is not None)
        error = (
            math.dist(v["estimate"], v["reference"]) if v["positive"] and v["estimate"] else None
        )
        same(error, v["error_m"])
    for drift in ("all", *DRIFTS):
        block = [r for r in rows if drift == "all" or r["drift"] == drift]
        err = [r["error_m"] for r in block if r["error_m"] is not None]
        same(
            dict(
                positive=sum(r["positive"] for r in block),
                empty=sum(not r["positive"] for r in block),
                within_15cm=sum(e <= 0.15 for e in err),
                false=sum(not r["positive"] and r["estimate"] is not None for r in block),
                p90_m=float(np.quantile(err, 0.9)) if err else None,
            ),
            d["conditions"][drift],
        )
    second = get("validation")
    assert hashlib.sha256(Path(validation.__file__).read_bytes()).hexdigest() == second["sha256"]
    rows = second["rows"]
    same(
        [(r["room"], r["drift"], r["case"]) for r in rows],
        [(i, k, c) for i in range(61, 69) for k in DRIFTS for c in ("stop", "empty")],
    )
    assert len({r["input"] for r in rows}) == 80
    for m in ("projected", "column-min"):
        for r in rows:
            assert bool(r["truth"]) == (r["case"] == "stop")
            assert (r[m]["first"], r[m]["last"], r[m]["used"]) == (124, 172, 49)
            assert (r[m]["peak_score"] >= 6) == (r[m]["estimate_m"] is not None)
        err = [
            math.dist(r[m]["estimate_m"], r["truth"])
            for r in rows
            if r["truth"] and r[m]["estimate_m"]
        ]
        same(
            dict(
                localized=sum(e <= 0.15 for e in err),
                p90=float(np.quantile(err, 0.9)),
                false=sum(not r["truth"] and r[m]["estimate_m"] is not None for r in rows),
            ),
            second["summary"][m],
        )


def samples(rows):
    # First disjoint test block. Verify data and default outputs, excluding clocks.
    for t in trials("test"):
        if t.session != 2011 or t.drift != "step":
            continue
        selected = [
            r
            for r in rows
            if r["trial"]["session"] == 2011
            and r["trial"]["drift"] == "step"
            and r["trial"]["case"] == t.case
        ]
        rec, truth = t.inputs()
        assert {r["inputs"] for r in selected} == {report.benchmark_hash(rec)}
        (d,) = [r for r in selected if r["method"] == "consensus"]
        for x, y, frame, label in zip(
            replay(rec)[48:], truth[48:], d["frames"], d["truth"], strict=True
        ):
            same([x.seq, x.state, x.reason], [*frame[:3]])
            same([y.seq, y.present, y.event], [label[0], label[1], label[4]])
            if y.present:
                assert math.dist((y.x, y.z), label[2:4]) < 1e-6
            if x.state == "tracking":
                assert math.dist((x.x_m, x.z_m), frame[3:5]) < 1e-5
        print("checked fresh simulation", t.key, flush=True)


def paired_cases(samples_requested):
    import gzip

    receipt = get("exposure-check")["studies"]
    for name in ("paired", "tolerance"):
        raw = gzip.decompress((RESULTS / (name + ".jsonl.gz")).read_bytes())
        assert len(raw.splitlines()) == receipt[name]["rows"]
        assert hashlib.sha256(raw).hexdigest() == receipt[name]["identical_decompressed_sha256"]
    assert receipt["paired"]["rechecked_procedure"] == study.procedure()
    assert receipt["tolerance"]["rechecked_procedure"] == tolerance.signature()
    blocks = read("paired")
    n = len(study.CALIBRATION)
    same(views.summarize(blocks[:n], blocks[n:]), get("paired"))
    if samples_requested:
        same(json.loads(canonical(study.episode(study.TEST.start, False))), blocks[n])
    blocks = read("tolerance")
    n = len(tolerance.CAL)
    same(tolerance_report.summarize(blocks[:n], blocks[n:]), get("tolerance"))
    if samples_requested:
        same(tolerance.experiment(tolerance.TEST.start, False), blocks[n])


def primary(samples_requested):
    rows = read("online")
    a = report.summarize(rows)
    same(a, get("online"))
    paired = read("predictive")
    same(secondary.summarize(rows, paired), get("secondary"))
    secondary.verify_initialization(rows, get("initialization"))
    audit_pilots.check_decisions(paired)
    del paired
    comparable = {key: [r for r in rows if r["method"] == key] for key in withdrawal.COMPARED}
    same(withdrawal.summarize(read("withdrawal"), comparable), get("withdrawal"))
    for name, case in [("post-exit", "stop"), ("column-empty", "empty")]:
        (selected,) = [
            r
            for r in comparable["consensus"]
            if r["trial"]["session"] == 2011
            and r["trial"]["drift"] == "local"
            and r["trial"]["case"] == case
        ]
        assert report.benchmark_hash(demo(name)) == selected["inputs"]
        labels = analyze(demo(name)).simulated_reference["slots"]
        assert labels[:48] == [None] * 48
        for actual, (_, present, x, z, event) in zip(labels[48:], selected["truth"], strict=True):
            same(actual[:2], [event, present])
            if present:
                assert math.dist(actual[2:], (x, z)) < 1e-6
            else:
                assert actual[2:] == [None, None]
    references = {
        (Trial(**r["trial"]).key, r["method"]): r for r in rows if r["method"] in fast.READOUTS
    }
    compiled = read("fast")
    same(fast.compare(compiled, references), get("fast"))
    same(joint.short(rows, compiled), get("joint")["short"])
    for k, m in a["profiles"].items():
        assert (m["present"], m["empty"], m["stationary"]) == (8040, 11320, 4160)
        assert m["timely"] <= m["localizations"] <= m["present"]
        assert m["false"] == m["states"]["empty"].get("tracking", 0)
        assert m["tracks"] == m["false"] + m["states"]["present"].get("tracking", 0)
        assert m["counts"]["empty_takes"] == 40
        assert m["false"] == sum(
            m["counts"][name]
            for name in ("post_exit_false", "early_false", "false_empty_control_slots")
        )
        assert sum(a["backgrounds"][d][k]["retained"] for d in DRIFTS) == m["retained"]
    if samples_requested:
        samples(rows)


def check_pulse_suite(samples_requested):
    from experiments import pulse_pilot, pulse_scene, pulse_study

    # This checks the archived receipt. Run scripts.check_onset in a new
    # directory to repeat the full calculation with directly projected matrices.
    receipt = get("onset-replay")
    assert receipt["protocol"] == pulse_study.protocol()
    checker = ROOT / "scripts/check_onset.py"
    assert receipt["checker"] == hashlib.sha256(checker.read_bytes()).hexdigest()
    groups = []
    for is_pilot in (True, False):
        name = "pulse-pilot" if is_pilot else "pulse"
        verification = receipt[name]
        assert (
            verification["archive_sha256"]
            == hashlib.sha256((RESULTS / (name + ".jsonl.gz")).read_bytes()).hexdigest()
        )
        n = 48 if is_pilot else 240
        assert verification["takes"] == n
        assert verification["updates"] == 152 * 5 * n
        assert verification["adaptive_updates"] == 152 * 3 * n
        assert verification["panel_scores"] == 152 * 624 * n
        assert verification["clipped_components"] == (0 if is_pilot else 7)
        assert 0 <= verification["largest_difference"] < 1e-4
        assert 0 <= verification["max_panel"] <= 1e-8
        rows = pulse_study.audit(RESULTS, is_pilot)
        tag = "pilot" if is_pilot else "test"
        same(onset.summarize(rows, get("pulse-pilot" if is_pilot else "pulse")), get("onset")[tag])
        groups.append({r["inputs"] for r in rows})
        if not samples_requested:
            continue
        basis = family_study.basis_from(get("families-pilot"))
        indices = (
            [pulse_study.PILOT[-1]] if is_pilot else [pulse_study.TEST[n] for n in (0, 3, 4, 7)]
        )
        for i in indices:
            selected = [r for r in rows if r["block"] == i]
            for (c, k, rec, truth), row in zip(pulse_scene.draws(i), selected, strict=True):
                assert (c, k, rec.profile, report.benchmark_hash(rec)) == (
                    row["channel"],
                    row["case"],
                    row["profile"],
                    row["inputs"],
                )
                same(truth, row["truth"])
                if is_pilot:
                    same(pulse_pilot.traces(rec, basis), row["pilot"])
    assert groups[0].isdisjoint(groups[1])
    same(joint.panels(rows, pulse_study.TEST), get("joint")["pulse"])
    print("unannounced optical onsets, pilot sweep and native comparison checked", flush=True)


def check_repeated_episodes(rows):
    """Recover the prior trace exactly from the new evidence-bearing records."""
    comparison = get("episodes-recheck")
    original = hashlib.sha256()
    updated = hashlib.sha256()
    common = hashlib.sha256()
    assert comparison["unchanged_observations_decisions_and_totals"]
    assert comparison["takes"] == len(rows) == 360
    assert comparison["frames"] == sum(sum(k[2] for k in r["spans"]) for r in rows)
    assert comparison["witnesses"] == sum(len(r["evidence"]) for r in rows)
    for r in rows:
        assert r["protocol"] == comparison["rechecked_protocol"]
        subset = {k: v for k, v in r.items() if k not in ("protocol", "evidence")}
        common.update(canonical(subset) + b"\n")
        updated.update(canonical(r) + b"\n")
        original.update(canonical(dict(subset, protocol=comparison["original_protocol"])) + b"\n")
    assert common.hexdigest() == comparison["common_fields_sha256"]
    assert updated.hexdigest() == comparison["rechecked_trace_sha256"]
    assert original.hexdigest() == comparison["original_trace_sha256"]


def run(samples_requested):
    if not __debug__:
        raise ValueError("enable Python assertions for the study checks")
    assert (
        get("upstream")["upstream"]
        == get("wire")["revision"]
        == get("domain")["upstream"]
        == PUBLISHED_COMMIT
    )
    assert get("domain")["published_input"] == PUBLISHED_DATA
    for k in ("empty", "stop"):
        assert content_id(demo(k)) == get("domain")["simulated_then_processed"][k]["inputs"]
    from hiddenlight.catalog import studies
    from scripts.build_evidence import evidence

    check_training.check()
    same(studies(), evidence())
    same(operating.calculate(), get("operating"))
    uart = get("virtual-uart")
    assert not uart["recorded_hardware"] and not uart["physical_baud_verified"]
    assert sum(t["frames"] for t in uart["trials"]) == 32
    for t in uart["trials"]:
        assert t["command_hex"] == get("wire")["settings_bytes"][t["phase"]]
        assert t["first_bin"] == get("wire")["signed_sentinel"]
    print("display tables, replay and wire provenance checked", flush=True)
    audit_pilots.check(read("pilot"), read("predictive-pilot"))
    print("pilot threshold trials and sequential gates checked", flush=True)
    offline()
    same(windows.summarize(get("windows")["blocks"]), get("windows"))
    same(endurance_report.summarize(read("endurance")), get("endurance"))
    print("offline, timing windows and long controls checked", flush=True)
    same(route_report.summarize(read("routes")), get("routes"))
    print("held-out transfer trajectories and matched rotations checked", flush=True)
    surface = read("transport")
    same(transport_report.summarize(surface), get("transport"))
    if samples_requested:
        transport_report.regenerate(surface)
    print("optical models and readout controls checked", flush=True)
    same(family_study.check_pilot(read("families-pilot")), get("families-pilot")["metrics"])
    if samples_requested:
        family_study.check_model()
    same(family_study.summarize(read("families"), surface), get("families"))
    print("paired optical family filters, training controls and interaction checked", flush=True)
    displaced = read("generalization")
    assert generalization.tag() == get("generalization-pilot")["protocol"]
    same(generalization.summarize(displaced), get("generalization"))
    if samples_requested:
        first = generalization.BLOCKS[0]
        for (_, _, _, a, b), r in zip(generalization.pairs(first), displaced[:6], strict=True):
            assert all(
                report.benchmark_hash(rec) == r["views"][key]["inputs"]
                for key, rec in zip(generalization.LEVELS, (a, b), strict=True)
            )
    print("displaced interference and matched prefixes checked", flush=True)
    renewed = read("refresh")
    assert refresh.protocol() == get("refresh-pilot")["protocol"]
    same(refresh.summarize(renewed), get("refresh"))
    if samples_requested:
        for (_, _, _, a, b), row in zip(refresh.draws(refresh.TEST[0]), renewed[:6], strict=True):
            for arm, rec in zip(refresh.ARMS, (a, b), strict=True):
                assert report.benchmark_hash(rec) == row["data"][arm]["inputs"]
    print("paired stale and renewed empty measurements checked", flush=True)
    check_pulse_suite(samples_requested)
    paired_cases(samples_requested)
    print("two-view and partial-echo studies checked", flush=True)
    same(predictive_report.summarize(read("predictive")), get("predictive"))
    print("predictable-location follow-up checked", flush=True)
    campaign = read("episodes")
    check_repeated_episodes(campaign)
    receipt = get("episodes-check")
    same(json.loads(canonical(episodes.summarize(campaign, receipt))), get("episodes"))
    if samples_requested:
        for row in campaign[:3]:
            rec, truth = episodes.endurance.sequence(row["block"], row["case"])
            assert report.benchmark_hash(rec) == row["inputs"]
            assert report.benchmark_hash(rec.prefix(48)) == row["reference"]
            if row["case"] != "empty":
                assert math.dist(row["target"], [truth[94].x, truth[94].z]) < 1e-6
    print("whole-take risk and paired held targets checked", flush=True)
    primary(samples_requested)
    print("matched online traces, thresholds, outcomes and denominators checked", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--samples", action="store_true", help="also regenerate selected simulation inputs"
    )
    run(p.parse_args().samples)
