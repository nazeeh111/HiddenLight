"""Derive typeset tables and numerical sentences from checked experiment reports.

Call from a checkout after rechecking all trace summaries. Numbers are rounded
only for the printed article. No raw captures or extra LaTeX packages required.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.report import unpack

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NAMES = {
    "upstream": "Upstream PF",
    "upstream-reject": "PF with rejection",
    "particle": "Bernoulli particles",
    "grid": "Bernoulli grid",
    "ema": "Adaptive mean",
    "gated-ema": "Gated mean",
    "cnn": "Temporal CNN",
    "grid-check": "Grid + columns",
    "particle-check": "Particles + columns",
    "consensus": r"\textbf{Motion + columns}",
    "guarded": "Zone + projection",
    "nominal": "Global + projection",
    "fixed": "Zone + fixed",
    "nominal-fixed": "Global + fixed",
}
NUISANCE = {
    "quiet": "Unchanged",
    "ramp": "Ramp",
    "step": "Steps",
    "sweep": "Moving peak",
    "local": "Single column",
}


def get(name):
    return json.loads((RESULTS / (name + ".json")).read_bytes())


def number(x, scale=1, places=1):
    if x is None:
        return "---"
    return f"{x * scale:.{places}f}"


def fraction(x):
    return number(x, 100) + r"\%"


def interval(v):
    return f"[{v[0] * 100:.1f}, {v[1] * 100:.1f}]"


def cells(*items):
    return " & ".join(map(str, items)) + r" \\"


def rooms(rows):
    out = {k: 0 for k in NUISANCE}
    from math import dist

    for r in rows:
        if r["method"] != "consensus" or r["trial"]["case"] != "stop":
            continue
        hold = zip(r["frames"][46:150], r["truth"][46:150], strict=True)
        out[r["trial"]["drift"]] += int(
            all(o[1] == "tracking" and dist(o[3:5], t[2:4]) <= 0.15 for o, t in hold)
        )
    return out


def online():
    report = get("online")
    data = report["profiles"]
    assert set(data) == set(NAMES)
    d = data["consensus"]
    assert (d["present"], d["empty"], d["stationary"]) == (8040, 11320, 4160)
    lines = []
    for k, label in NAMES.items():
        m = data[k]
        if k in {"grid-check", "guarded"}:
            lines.append(r"\midrule")
        lines.append(
            cells(
                label,
                number(m["coverage"], 100),
                number(m["timely_coverage"], 100),
                number(m["retention"], 100),
                number(m["false_fraction"], 100, 2),
                number(m["p90_error_m"], 100),
                number(m["within_radius"], 100),
                number(m["p95_ms"]),
                number(m["cpu_p95_ms"], 1, 2),
            )
        )
    unbroken = rooms(unpack(RESULTS / "online.jsonl.gz"))
    drift = []
    for key, label in NUISANCE.items():
        v = report["backgrounds"][key]["consensus"]
        assert (v["present"], v["empty"], v["stationary"]) == (1608, 2264, 832)
        drift.append(
            cells(
                label,
                v["localizations"],
                v["retained"],
                v["false"],
                number(v["p90_error_m"], 100),
                unbroken[key],
            )
        )
    counts = d["counts"]
    err = d["room_bootstrap_95"]
    assert counts["empty_takes_with_emission"] == 0 and counts["post_exit_false"] == d["false"]
    cnn = get("temporal")
    qualified = [NAMES[k] for k in NAMES if data[k]["meets_all_limits"]]
    decision = (
        "No method met all three limits in the initial timing run."
        if not qualified
        else "The following met all three limits on this host. " + ", ".join(qualified) + "."
    )
    ss = d["states"]["present"]
    abstain = sum(n for k, n in ss.items() if k != "tracking")
    abstract = (
        rf"It localized {fraction(d['retention'])} of slots within 15\,cm during the 40 first stops of 4.16\,s each. "
        rf"It emitted in {d['false']:,} of 11,320 known-empty slots. {decision}"
    )
    setup = (
        rf"Training took {cnn['training_s'] / 60:.1f} minutes of host wall time. "
        rf"The chosen weight threshold was {cnn['threshold']} and the fixed radius was {cnn['radius_m'] * 100:.1f}\,cm."
    )
    main = (
        rf"{decision} The default localized {d['localizations']:,} positive slots, with {d['timely']:,} inside the deadline. "
        rf"The room bootstrap intervals in percentage points were {interval(err['coverage'])} for spatial coverage "
        rf"and {interval(err['retention'])} for stop retention. "
        rf"There were {abstain:,} positive slots without a position. "
        rf"None of the 40 entirely empty takes produced a position. All {counts['post_exit_false']} false positions "
        rf"occurred in the 1,160 post-exit slots ({fraction(counts['post_exit_false'] / 1160)}). "
        rf"The observed inclusion of {fraction(d['within_radius'])} should be compared with the nominal 90\%."
    )

    def change(first, other):
        return f"{100 * (data[first]['coverage'] - data[other]['coverage']):+.1f}"

    ablation = (
        rf"For the motion gate, the change in coverage from individual timing versus one global delay was "
        rf"{change('guarded', 'nominal')} percentage points with projection and {change('fixed', 'nominal-fixed')} with fixed subtraction. "
        rf"Projection changed coverage by {change('guarded', 'fixed')} points with individual timing "
        rf"and {change('nominal', 'nominal-fixed')} with global timing. These contrasts keep the motion threshold fixed."
    )
    response = d["response"]

    def duration(x):
        return "undefined" if x is None else rf"{x:.2f}\,s"

    desc = []
    for k, explain in [("entry", "entry"), ("exit", "absence after exit"), ("return", "return")]:
        a = response[k]
        desc.append(f"{explain} {duration(a['median_s'])} ({a['resolved']}/40)")
    action = (
        r"Median delays among resolved episodes were " + ", ".join(desc) + ". "
        rf"Of {counts['arrived']} takes localized at least once in the five slots before the stop, "
        rf"{counts['unbroken']} retained every slot. Conditional retention was {fraction(d['conditional_retention'])}. "
        rf"The longest interruption across all stops was {d['max_break_s']:.2f}\,s."
    )
    hold = get("secondary")["primary"]["consensus"]
    rest, combined = hold["restop"], hold["both"]
    secondary = (
        rf"The primary endpoint ends before departure. In a secondary tally of the 23-slot stops "
        rf"after re-entry, the default localized {rest['hits']} of {rest['slots']} slots and "
        rf"missed {rest['missed_entirely']} entire holds. Pooling both intervals gives "
        rf"{combined['hits']:,}/{combined['slots']:,} hits."
    )
    return dict(
        ReturnResult=secondary,
        AbstractResult=abstract,
        MethodsRows="\n".join(lines),
        BackgroundsRows="\n".join(drift),
        NeuralSetup=setup,
        MainResult=main,
        AblationResult=ablation,
        ResponseResult=action,
    )


def fast():
    d = get("fast")["methods"]
    lines = []
    for name, k in [("Motion + columns", "consensus"), ("Grid + columns", "grid-check")]:
        m = d[k]
        assert m["within_tolerance"] and m["meets_all_limits"]
        lines.append(
            cells(
                name,
                number(m["timely_coverage"], 100),
                number(m["queue_model"]["no_backlog_timely_stationary"] / m["stationary"], 100),
                m["false"],
                number(m["p50_ms"], 1, 2),
                number(m["p95_ms"]),
                number(m["p99_ms"]),
                m["takes_meeting_p95"],
            )
        )
    return dict(FastRows="\n".join(lines))


def transfer():
    d = get("routes")["methods"]
    lines = []
    for k, label in [
        ("consensus", "Motion + columns"),
        ("grid-check", "Grid + columns"),
        ("particle-check", "Particles + columns"),
        ("cnn", "Temporal CNN"),
    ]:
        a = d[k]["anchor"]
        b = d[k]["rotated"]
        assert a["stationary"] == b["stationary"] == 2400
        lines.append(
            cells(
                label,
                a["retained"],
                b["retained"],
                b["still_emitted"],
                b["within_center_15cm"],
                d[k]["pooled"]["false"],
            )
        )
    denom = d["consensus"]["pooled"]["empty"]
    deltas = [d[m]["rotation_minus_anchor"] for m in ("consensus", "cnn")]
    motion, cnn = [
        rf"{q['estimate'] * 100:+.1f} (95\% interval {interval(q['paired_95'])})" for q in deltas
    ]
    text = (
        rf"Each estimator paid for 1,440 wall and 1,440 empty reference slots. "
        rf"There were {denom:,} negative scene slots. "
        rf"The paired change from the original to the rotated stop, in percentage points, was {motion} for motion with column confirmation "
        rf"and {cnn} for the learned estimator. We resampled entire room--object blocks 10,000 times. "
        rf"The learned estimator localized {fraction(d['cnn']['increasing_bearing']['retention'])} at increasing bearings "
        rf"and {fraction(d['cnn']['decreasing_bearing']['retention'])} at decreasing bearings."
    )
    return dict(RouteRows="\n".join(lines), RouteResult=text)


def endurance():
    report = get("endurance")
    d = report["methods"]["consensus"]
    holds = list(d["holds"][k] for k in ("hold-35", "hold-65", "hold-100"))
    e = d["empty"]
    ret = ", ".join(fraction(v["fraction"]) for v in holds)
    prefix = ", ".join(f"{v['mean_unbroken_prefix_s']:.2f}" for v in holds)
    assert all(v["perfect_holds"] == 0 for v in holds)
    longest = ", ".join(f"{v['worst_break_s']:.2f}" for v in holds)
    result = (
        rf"The default retained {ret} of the 9,000 stationary slots at each strength in ascending order. "
        rf"No hold was uninterrupted at any of the three strengths. "
        rf"Average time from the stop to the first miss, restricted to 60\,s, was {prefix}\,s. "
        rf"Longest single interruptions were {longest}\,s. "
        rf"On empty runs, {e['emitted']} of {e['slots']:,} slots received a position across {e['takes_with_emission']} of 6 takes. "
        rf"The longest false run lasted {e['worst_continuous_s']:.2f}\,s. Counting only the fraction of slots can hide frequent short false episodes."
    )
    a = d["faults"]

    def start(name):
        r = a["recovery"][name]
        if r["conditional_median_s"] is None:
            return "no recoveries"
        return rf"{r['conditional_median_s']:.2f}\,s ({r['resolved']}/6)"

    faults = (
        rf"Across six runs, the numbers of positions during gaps, clipping and mount displacement were "
        rf"{a['emits_in_gaps']}, {a['emits_in_clip']} and {a['emits_on_moved_mount']}. "
        rf"Median resolved times were {start('first_gap')} after the first gap, {start('clip')} after clipping, "
        rf"{start('second_gap')} after the second gap and {start('return')} at return."
    )
    static = d["twins"]["static"]
    replacement = d["twins"]["replacement"]
    twins = (
        rf"The default emitted in {static['emitted']} of {static['slots']:,} static-onset slots "
        rf"and {replacement['emitted']} of {replacement['slots']:,} post-replacement slots under each labeling. "
        rf"In the latter group {replacement['localized']} positions were accurate if the object stayed. "
        rf"Every emission was false under the matched empty interpretation."
    )
    return dict(LongResult=result, RecoveryResult=faults, TwinResult=twins)


def prediction():
    original = get("online")["profiles"]["consensus"]
    check = get("withdrawal")
    secondary = check["secondary"]
    exit_data = check["post_exit"]["consensus"]
    late = exit_data["at_least_200ms_after_exit"]
    assert min(event["distance_from_last_m"] for event in exit_data["events"]) > 0.4
    report = get("predictive")
    a, b = (report["methods"][m]["pooled"] for m in ("consensus", "predictive"))
    diff = report["predictive_minus_consensus"]
    limits = diff["paired_95"]
    intervals = [interval([x[j] for x in limits]) for j in range(2)]
    assert a["empty"] == b["empty"] and a["presence"] == b["presence"]
    return dict(
        ExitResult=(
            rf"All {exit_data['emissions']} post-exit errors of the default rule were over 40\,cm from the last "
            rf"true position and {late} occurred at least 200\,ms after disappearance. "
            rf"The sequential check left {secondary['false']} false reports in {secondary['empty']:,} negatives, "
            rf"at a cost of {original['retained'] - secondary['retained']} stationary hits and "
            rf"{original['localizations'] - secondary['localizations']} localized slots overall."
        ),
        PredictiveResult=(
            rf"The original and additional checks respectively localized {fraction(a['coverage'])} and {fraction(b['coverage'])} of "
            rf"{a['presence']:,} positive slots. The paired change was {diff['point'][0] * 100:+.1f} percentage points "
            rf"(95\% bootstrap interval {intervals[0]}). "
            rf"False reports changed from {a['false']} to {b['false']} in {b['empty']:,} negative slots "
            rf"({intervals[1]} percentage points for the difference). "
            rf"Of 24 wholly empty takes, {a['empty_takes_with_emission']} and {b['empty_takes_with_emission']} had at least one emission. "
            rf"Conditional 90th percentile errors were {number(a['p90_error_m'], 100)} and {number(b['p90_error_m'], 100)}\,cm. "
            rf"Wall times at the 95th percentile were {a['wall_p95_ms']:.1f} and {b['wall_p95_ms']:.1f}\,ms. "
            rf"Timely coverage was {fraction(a['timely_coverage'])} and {fraction(b['timely_coverage'])}."
        ),
    )


def paired():
    d = get("paired")["methods"]
    table = []
    for m, label in [
        ("repeat", "Repeat, same pose"),
        ("left", r"Move $-16$\,cm"),
        ("right", r"Move $+16$\,cm"),
        ("adaptive", "Choose from A"),
        ("confirm-only", "Persistence after moving"),
    ]:
        v = d[m]
        table.append(
            cells(
                label,
                v["support"]["count"],
                v["coverage"]["count"],
                v["false"]["either"]["count"],
                number(v["p90_error_m"], 100, 2),
            )
        )
    return dict(PairedRows="\n".join(table))


def tolerance():
    report = get("tolerance")
    table = []
    for k, label in [
        ("persistence", "Persistence"),
        ("fixed", "Device alternative"),
        ("composite", "Both alternatives"),
    ]:
        d = report["methods"][k]
        table.append(
            cells(
                label,
                d["coverage"]["count"],
                number(d["p90_error_m"], 100),
                *(
                    d["false"][h]["count"]
                    for h in ("any_calibrated", "half", "between", "near", "world")
                ),
            )
        )
    v = report["methods"]["composite"]
    diff = report["composite_minus"]["fixed"]["coverage"]
    hit = v["coverage"]
    false = v["false"]["any_calibrated"]
    text = (
        rf"The composite score localized {100 * hit['count'] / hit['n']:.2f}\% of targets "
        rf"(95\% Wilson interval {interval(hit['wilson_95'])} in percent) and emitted in "
        rf"{false['count']} of 1,600 null blocks (interval {interval(false['wilson_95'])} in percent). "
        rf"The difference in spatial coverage relative to the device-only alternative with the same expanded calibration family "
        rf"was {diff['difference'] * 100:+.1f} percentage points (paired 95\% interval {interval(diff['paired_95'])}). "
        rf"All {v['emission']['count']} object emissions would also have appeared on the full-shift negative. "
        rf"The benefit of imposing a stronger null can only be evaluated together with its cost in missed localizations."
    )
    return dict(ToleranceRows="\n".join(table), ToleranceResult=text)


def transport():
    report = get("transport")
    data = report["profiles"]
    pilot = get("transport-pilot")
    comparisons = pilot["comparison"]
    mass = max(abs(r[m]["relative_mass"]) for m in ("diffuse", "retrace") for r in comparisons)
    tv = max(r[m]["tv"] for m in ("diffuse", "retrace") for r in comparisons)
    bins = max(abs(r[m]["delta_bins"]) for m in ("diffuse", "retrace") for r in comparisons)
    lines = []
    for key, name in [
        ("consensus", "Motion + columns"),
        ("predictive", "Predictive"),
        ("diagonal", "Diagonal"),
        ("mixed", "Fixed mixture"),
    ]:
        m = data["all"][key]
        assert (m["present"], m["empty"], m["stationary"]) == (10752, 11136, 7296)
        sub = [data[a + "/" + b][key] for a in ("linear", "first") for b in ("retrace", "diffuse")]
        assert {r["stationary"] for r in sub} == {1824}
        assert sum(r["retained"] for r in sub) == m["retained"]
        lines.append(
            cells(
                name,
                *(f"{r['retained']:,}" for r in sub),
                m["false"],
                number(m["p90_error_m"], 100),
                number(m["timely_coverage"], 100),
            )
        )
    d = data["all"]["consensus"]
    drop = report["contrasts"]["consensus/diffuse-retrace"]
    change = report["contrasts"]["diffuse/mixed-diagonal"]
    return dict(
        TransportRows="\n".join(lines),
        QuadratureResult=(
            rf"At entry and stop in four pilots, increasing these orders to $4\times4$ and "
            rf"$5\times5$ changed integrated mass by at most {100 * mass:.3f}\%, the mean delay "
            rf"by at most {bins:.4f} bins and normalized profiles by {tv:.4f} in total variation."
        ),
        TransportResult=(
            rf"For the default, the paired retention difference (diffuse minus retracing) was "
            rf"{drop['difference'] * 100:+.1f} percentage points, with 95\% bootstrap interval "
            rf"{interval(drop['room_bootstrap_95'])}. Adding nonconfocal paths at a fixed weight "
            rf"changed diffuse retention by {change['difference'] * 100:+.1f} points "
            rf"({interval(change['room_bootstrap_95'])}) relative to the diagonal model. "
            rf"We resampled whole blocks 10,000 times. Of the default rule's {d['stationary'] - d['retained']:,} "
            rf"stationary misses, {d['missed_stops'].get('mislocalized', 0):,} had reported positions "
            rf"outside tolerance. It emitted on {d['false_empty_takes']} of 48 wholly empty takes."
        ),
    )


def families():
    result = get("families")
    report = result["profiles"]
    methods = report["all"]
    rows = []
    for k, name in [
        ("common-average", "Common, average"),
        ("common-split", "Common, split"),
        ("trained-average", "Trained, average"),
        ("trained-split", "Trained, split"),
    ]:
        m = methods[k]
        assert (m["present"], m["empty"], m["stationary"]) == (10752, 11136, 7296)
        if k == "trained-average":
            rows.append(r"\midrule")
        rows.append(
            cells(
                name,
                number(m["coverage"], 100),
                number(m["timely_coverage"], 100),
                number(m["retention"], 100),
                m["false"],
                number(m["within_radius"], 100),
                number(m["p90_error_m"], 100),
                number(m["p95_ms"]),
            )
        )
    parts = []
    winner = methods["trained-split"]
    for a, detector in [("linear", "Linear"), ("first", "First arrival")]:
        for b, shape in [("retrace", "Retrace"), ("diffuse", "Diffuse")]:
            detail = report[a + "/" + b]["trained-split"]
            assert (detail["before_total"], detail["after_total"], detail["target_takes"]) == (
                576,
                1248,
                24,
            )
            parts.append(
                cells(
                    detector,
                    shape,
                    detail["before_hits"],
                    f"{detail['after_hits']:,}",
                    detail["unbroken"],
                    number(detail["p90_error_m"], 100),
                )
            )

    def diff(k):
        item = result["paired_effects"][k]["retention"]
        return f"{item['difference'] * 100:+.1f} points ({interval(item['paired_95'])})"

    rates = ", ".join(
        fraction(report[str(level)]["trained-split"]["retention"]) for level in (600, 1200)
    )
    comparison = (
        rf"The estimated changes in retention for splitting were {diff('optical_given_common')} "
        rf"under the common projection and {diff('optical_given_trained')} with training. "
        rf"The interaction was {diff('interaction')}. Parentheses give descriptive 95\% intervals."
    )
    w = winner
    return dict(
        FamilyRows="\n".join(rows),
        FamilyParts="\n".join(parts),
        FamilyContrast=comparison,
        FamilyResult=(
            rf"The trained split filter retained {w['retained']:,} of {w['stationary']:,} stationary slots "
            rf"and localized {w['localizations']:,} of {w['present']:,} positives. "
            rf"It emitted {w['control_false']} positions in wholly empty takes, "
            rf"{w['early_false']} before entry and {w['post_exit_false']} after exit. "
            rf"Of 48 wholly empty takes, {w['false_empty_takes']} had a false position. "
            rf"Mean setup took {w['setup_s'] / 144:.2f}\,s per take in addition to reference sampling."
        ),
        FamilyDetails=(
            rf"Retention with the trained split filter at 600 and 1,200 expected counts, respectively, "
            rf"was {rates}. Its reported radius included the true centre on {fraction(w['within_radius'])} "
            rf"of positive emissions. A low error among emitted positions cannot compensate for missed detections."
        ),
    )


def episodes():
    receipt = get("episodes-check")
    assert 2 * sum(r["slots"] for r in receipt["rows"]) == 29280
    assert all(r["states"] == r["hit_changes"] == 0 for r in receipt["rows"])
    assert max(max(r["maxima"][:2]) for r in receipt["rows"]) < 6e-7
    report = get("episodes")
    rows = []
    phrases = []
    for key, label in [("consensus", "Motion + columns"), ("predictive", "Sequential")]:
        m = report["methods"][key]
        assert m["empty_takes"] == 300 and m["empty_slots"] == 463800
        d = m["positive_by_level"]
        for level in ["65", "100"]:
            v = d["hold-" + level]
            assert v["episodes"] == 30 and v["stationary"] == 45000
            rows.append(
                cells(
                    label,
                    level + r"\%",
                    f"{v['retained']:,}",
                    v["unbroken"],
                    v["jointly_successful"],
                    number(v["median_longest_loss_s"], 1, 2),
                )
            )
        phrases.append((m["empty_takes_with_emission"], m["empty_false"], 100 * m["upper_95"]))
    a, b = phrases
    return dict(
        EpisodeRows="\n".join(rows),
        EpisodeResult=(
            rf"The ordinary and sequential rules affected {a[0]} and {b[0]} of 300 empty takes, respectively "
            rf"({a[1]:,} and {b[1]:,} false positions in 463,800 slots). The corresponding "
            rf"upper risk endpoints were {a[2]:.3f}\% and {b[2]:.3f}\%."
        ),
    )


def interference():
    data = get("generalization")
    rows = []
    effects = data["effects"]
    for where, name in [("original", "Original"), ("displaced", "Displaced")]:
        for model, label in [("fixed", "Five directions"), ("expanded", "Expanded")]:
            x = data["profiles"][where][model]
            assert (x["after_total"], x["empty"], x["empty_takes"]) == (3328, 7424, 32)
            rows.append(
                cells(
                    name,
                    label,
                    f"{x['after_hits']:,}",
                    x["false"],
                    x["false_empty_takes"],
                    number(x["p90_error_m"], 100),
                    number(x["p95_ms"]),
                )
            )

    def diff(key, j=0):
        effect = effects[key]
        span = interval([v[j] for v in effect["paired_95"]])
        return f"{effect['point'][j] * 100:+.1f} points ({span})"

    text = (
        rf"The change in post-step retention under displacement was {diff('fixed_transfer')} with the "
        rf"five-direction basis and {diff('expanded_transfer')} with the expanded one. "
        rf"For the displaced source, expanding the space changed retention by {diff('expanded_under_shift')} "
        rf"and the fraction of false positions by {diff('expanded_under_shift', 1)}. "
        rf"All differences use percentage points and parentheses give 95\% intervals."
    )
    return dict(ShiftRows="\n".join(rows), ShiftResult=text)


def renewal():
    summary = get("refresh")
    profiles = summary["profiles"]
    rows = []
    for source, detector in [("linear", "Linear"), ("first", "First arrival")]:
        for arm, name in [("stale", "Stale"), ("renewed", "Renewed")]:
            r = profiles[source][arm]
            assert (r["present"], r["stationary"], r["empty"]) == (3584, 2432, 3712)
            rows.append(
                cells(
                    detector,
                    name,
                    f"{r['localizations']:,}",
                    f"{r['retained']:,}",
                    f"{r['false']:,}",
                    number(r["p90_error_m"], 100),
                    number(r["p95_ms"]),
                )
            )
    a, b = profiles["all"]["stale"], profiles["all"]["renewed"]
    delta = summary["renewed_minus_stale"]

    def effect(j):
        q = delta["point"][j]
        span = interval([item[j] for item in delta["paired_95"]])
        return f"{100 * q:+.1f} percentage points ({span})"

    words = (
        rf"Across both detectors, stationary coverage changed from {fraction(a['retention'])} "
        rf"to {fraction(b['retention'])}. The paired difference was {effect(0)}. "
        rf"False reports changed from {a['false']:,} to {b['false']:,} in 7,424 negative slots, "
        rf"a difference of {effect(1)}. The number of affected empty takes changed "
        rf"from {a['false_empty_takes']} to {b['false_empty_takes']} of 32. "
        rf"Parentheses give 95\% intervals from 10,000 draws of whole blocks. "
        rf"The two conditions had {a['rejected']} and {b['rejected']} failed calibrations."
    )
    return dict(RenewRows="\n".join(rows), RenewResult=words)


def pulses():
    d = get("pulse")
    methods = {
        "fixed": "Fixed",
        "expanded": "Expanded",
        "contrast": "Contrast",
        "level-check": "Level, checked",
        "contrast-check": "Contrast, checked",
    }
    assert d["arms"] == list(methods) and d["test"] == list(range(3216, 3256))
    m = d["profiles"]
    rows = []
    matches = mismatches = 0
    peak = 0.0
    for key, label in methods.items():
        v = m[key]
        w = v["change"]
        assert (v["present"], v["empty"], v["stationary"], w["slots"]) == (
            17920,
            18560,
            12160,
            2880,
        )
        test = v["comparison"]
        matches += test["decisions"]
        mismatches += test["mismatches"]
        peak = max(peak, *test["max_abs"][:3])
        rows.append(
            cells(
                label,
                f"{w['hits']:,}",
                f"{v['retained']:,}",
                f"{v['false']:,}",
                number(v["p90_error_m"], 100),
                number(v["p95_ms"]),
                f"{v['timely']:,}",
                f"{v['queue']['fifo_timely']:,}",
            )
        )
    assert matches == 182400
    v = m["contrast-check"]
    e = v["change"]["detector"]
    assert sum(e[k] for k in ("correct", "missed", "wrong", "early")) == 180
    q = v["queue"]
    qualifies = [label for k, label in methods.items() if m[k]["meets_all_limits"]]
    wait = get("onset")["test"]["profiles"]["contrast-check"]["all"]["wait_p95_ms"]
    assert not qualifies
    receipt = (
        rf"All {matches:,} states, reasons and selected directions agreed."
        if not mismatches
        else rf"States, reasons or direction choices differed on {mismatches:,} of {matches:,} updates."
    )
    receipt += (
        rf" Maximum absolute coordinate or radius difference on shared outputs was {1000 * peak:.4f}\,mm."
        if peak >= 1e-7
        else r" Maximum absolute coordinate or radius difference on shared outputs was below $10^{-7}$\,m."
    )
    result = (
        rf"Checked contrast identified the pair and delay (within 1.5 bins) on {e['correct']} of 180 source takes. "
        rf"It switched prematurely on {e['early']} and never switched on {e['missed']}. "
        rf"It activated on {e['lamp_activations']} of 60 lamp-only takes. "
        rf"It emitted a position in {v['false_empty_takes']} of 80 wholly empty controls. "
        rf"Setup averaged {v['setup_s'] / 240:.2f}\,s. Modeled latency p95 was {q['fifo_p95_ms']:.1f}\,ms, including a wait with p95 {wait:.1f}\,ms. "
        r"No readout met all three pooled per-update limits."
    )

    def effect(other):
        diff = d["contrast_check_minus"][other]
        assert d["difference_fields"][4] == "change_coverage"
        change = diff["point"][4]
        if abs(change - (v["change"]["hits"] - m[other]["change"]["hits"]) / 2880) > 1e-10:
            raise ValueError("post-onset denominator differs")
        return f"{change * 100:+.1f} points {interval([a[4] for a in diff['paired_95']])}"

    effects = (
        rf"On W, checked contrast changed coverage by {effect('fixed')} relative to fixed, "
        rf"{effect('expanded')} relative to expanded, {effect('contrast')} relative to contrast alone "
        rf"and {effect('level-check')} relative to the checked level."
    )
    return dict(
        PulseRows="\n".join(rows), PulseParity=receipt, PulseResult=result, PulseEffects=effects
    )


def onset():
    d = get("onset")["test"]["profiles"]
    contrast, level = [d[k] for k in ("contrast-check", "level-check")]
    a, b = contrast["aligned"], level["aligned"]
    v = contrast["all"]
    assert v["reclassified"] == 1852
    assert a["present"] == b["present"] == 80 and a["empty"] == b["empty"] == 40

    def total(curve, name):
        return sum(curve[name][8:])

    u, w = [m["during_stop"]["selection"] for m in (contrast, level)]
    assert (u["occupied_source"], w["occupied_source"]) == (80, 80)
    assert (a["identified"][-1], b["identified"][-1]) == (u["by_window_end"], w["by_window_end"])
    result = (
        rf"At $u=3$, checked contrast identified the source in {a['identified'][11]} of 80 occupied takes and checked level in {b['identified'][11]}. "
        rf"At $u=35$ the counts were {u['by_window_end']} and {w['by_window_end']}. "
        rf"By the end of the recording they were {u['occupied_final']} and {w['occupied_final']}. "
        rf"Of those final successes, the first activation followed departure in {w['final_first_after_exit']} cases for checked level and {u['final_first_after_exit']} for checked contrast."
    )
    trade = (
        rf"During $0\le u\le35$, checked contrast emitted {total(a, 'false')} false positions in 1,440 empty slots, compared with {total(b, 'false')} for checked level. "
        rf"With the queue, the corresponding on-time target hits were {total(a, 'queued'):,} and {total(b, 'queued'):,} of 2,880."
    )
    split = rf"Checked contrast localized {v['before_hits']:,} of {v['before_slots']:,} slots before and {v['after_hits']:,} of {v['after_slots']:,} slots from onset onward."
    return dict(OnsetResult=result, OnsetTradeoff=trade, OnsetSplit=split)


def joint():
    d = get("joint")
    basic = d["short"]
    native = {"native-" + k: NAMES[k] for k in ("consensus", "grid-check")}
    assert set(basic) == set(NAMES) | set(native)
    assert [basic["native-consensus"]["by_drift"][k]["joint"] for k in NUISANCE] == [8, 8, 8, 7, 1]
    panel = d["pulse"]
    labels = dict(
        zip(
            get("pulse")["arms"],
            ["Fixed", "Expanded", "Contrast", "Level, checked", "Contrast, checked"],
            strict=True,
        )
    )

    def table(data, methods, n):
        rows = []
        for k, label in methods.items():
            result = data[k]
            v = result["all"]
            assert v["n"] == n
            out = [
                v[field]
                for field in ("held", "clear_control", "joint", "unbroken", "timely", "queued")
            ]
            if n == 160:
                assert result["blocks"]["n"] == 40
                out.append(result["blocks"]["joint"])
            else:
                out.append("---")
            rows.append(cells(label, *out))
        return "\n".join(rows)

    checked = panel["contrast-check"]["by_cell"]
    by_energy = [
        sum(v["joint"] for k, v in checked.items() if k.endswith("-" + w)) for w in ("600", "1200")
    ]
    assert sum(by_energy) == panel["contrast-check"]["blocks"]["joint"]
    return dict(
        JointPython=table(basic, NAMES, 40),
        JointNative=table(basic, native, 40),
        JointPanel=table(panel, labels, 160),
        JointBlocks=f"Checked contrast met the four-way criterion in {by_energy[0]} of 20 dim blocks and {by_energy[1]} of 20 bright blocks.",
    )


def operating():
    d = get("operating")["studies"]
    base = d["transport"]["consensus"]
    alt = d["families"]["trained-split"]
    return dict(
        OperatingResult=(
            rf"Across all positive slots it gave no position in {base['positive_no_position']:,} "
            rf"cases, including {base['positive_states']['absent']} mistaken absences."
        ),
        QueueResult=(
            rf"At 25\,Hz the single-worker queue model reduced timely hits "
            rf"from {base['timely_hits']:,} to {base['fifo_timely']:,} for the default "
            rf"and from {alt['timely_hits']:,} to {alt['fifo_timely']:,} for trained split."
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "work/numbers.tex")
    args = p.parse_args()
    pieces = {}
    for f in [
        online,
        fast,
        transfer,
        endurance,
        prediction,
        episodes,
        transport,
        families,
        interference,
        renewal,
        operating,
        pulses,
        onset,
        joint,
        paired,
        tolerance,
    ]:
        pieces.update(f())
    source = "% Generated from the checked study summaries.\n"
    for k, v in pieces.items():
        source += "\\newcommand{\\" + k + "}{%\n" + v + "%\n}\n"
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.out.exists():
        if args.out.read_text() != source:
            raise ValueError("output differs, select a new path")
    else:
        with args.out.open("x") as f:
            f.write(source)


if __name__ == "__main__":
    main()
