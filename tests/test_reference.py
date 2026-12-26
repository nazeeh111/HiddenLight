from dataclasses import replace

import pytest

from hiddenlight import analyze, demo, evaluate_reference, read_csv


def test_sync_join_and_unknowns(tmp_path):
    # Test-only host clock metadata. This is never written as a measurement.
    source = demo().prefix(100)
    rec = replace(source, source="device", clock="host-monotonic", origin="test fixture")
    run = analyze(rec)
    frames = rec.frames[48:]
    t0 = 500_000_000
    sync = dict(
        session=rec.session,
        profile=rec.profile,
        independent=True,
        position_source="encoder",
        presence_source="gate",
        anchors=[[f.t_ns + t0, f.t_ns] for f in (frames[0], frames[25], frames[-1])],
    )
    path = tmp_path / "survey.csv"
    text = "time_ns,present,x_m,z_m,sigma_m\n"
    for i, f in enumerate(frames):
        if i == 3:
            continue
        text += (
            f"{f.t_ns + t0},"
            + ("?,,," if i == 2 else "0,,," if i < 12 else "1,0.8,0.7,0.01")
            + "\n"
        )
    path.write_text(text)
    refs = read_csv(path)
    score = evaluate_reference(run, refs, sync)
    assert score["unknown"] == 2 and score["present"] == 40 and score["empty"] == 10
    assert score["matched"] == 51 and score["sync_residual_ns"] < 1
    assert score["abstentions"] > 0 and score["false_tracks"] == 0
    for bad in [
        dict(session="other"),
        dict(anchors=sync["anchors"][:2]),
        dict(independent=False),
        dict(presence_source="Encoder"),
        dict(profile="wrong"),
        dict(anchors=[sync["anchors"][0], [3_000_000_000, 2_380_000_000], sync["anchors"][-1]]),
    ]:
        with pytest.raises(ValueError):
            evaluate_reference(run, refs, {**sync, **bad})
    with pytest.raises(ValueError):
        evaluate_reference(analyze(source), refs, sync)
    with pytest.raises(ValueError):
        evaluate_reference(run, refs, sync, tolerance_ms=30)
    with pytest.raises(ValueError):
        evaluate_reference(run, [refs[0], refs[0]], sync)


def test_reject_presence_position_contradiction(tmp_path):
    path = tmp_path / "bad.csv"
    for bad in ("1,0,.1,.2,.01", "1,1,,,.01", "1,1,1,1,-1", "1,?,nan,,"):
        path.write_text("time_ns,present,x_m,z_m,sigma_m\n" + bad)
        with pytest.raises(ValueError):
            read_csv(path)
