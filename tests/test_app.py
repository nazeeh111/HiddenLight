"""Exercise real HTTP framing, JSON and exports on a connected pair (no open test port)."""

from __future__ import annotations

import io
import json
import socket
import threading
import zipfile
from http.client import HTTPConnection
from types import SimpleNamespace

import pytest

from hiddenlight import demo, loads
from hiddenlight.app import Handler, Workspace


@pytest.fixture(scope="module")
def workspace():
    return Workspace()


def client(ws, path, data=None, token=True, host="127.0.0.1:8765", origin=None):
    srv = SimpleNamespace(server_port=8765, workspace=ws)
    left, right = socket.socketpair()

    def one():
        with left:
            Handler(left, ("127.0.0.1", 8765), srv)

    thread = threading.Thread(target=one)
    thread.start()
    headers = {"Host": host}
    if token:
        headers["X-HiddenLight"] = ws.token
    if origin:
        headers["Origin"] = origin
    with right:
        con = HTTPConnection("127.0.0.1", 8765)
        con.sock = right
        if isinstance(data, dict):
            data = json.dumps(data)
        con.request("POST" if data is not None else "GET", path, body=data, headers=headers)
        r = con.getresponse()
        result = r.read()
        assert int(r.headers["Content-Length"]) == len(result)
        assert r.headers["Cache-Control"] == "no-store"
        con.close()
    thread.join()
    if r.headers["Content-Type"] == "application/json":
        result = json.loads(result)
    return r.status, result


def test_interface_and_access_controls(workspace):
    code, html = client(workspace, "/")
    assert code == 200 and workspace.token.encode() in html
    for path in ["app.css", "plots.js", "app.js", "mark.svg", "PublicSans-Regular.woff2"]:
        assert client(workspace, "/" + path)[0] == 200
    assert client(workspace, "/../LICENSE")[0] == 404
    assert client(workspace, "/api/status", host="untrusted.example")[0] == 403
    assert client(workspace, "/api/run", origin="https://untrusted.example")[0] == 403
    assert client(workspace, "/api/capture", {}, token=False)[0] == 403
    assert client(workspace, "/api/open", b"invalid")[0] == 400
    assert client(workspace, "/api/run?key=unknown")[0] == 400
    assert client(workspace, "/api/capture", dict(stage="track", slots=10))[0] == 400


def test_app_replay_and_export(workspace):
    ws = workspace
    code, s = client(ws, "/api/status")
    assert code == 200 and s["mode"] == "rehearsal"
    for key in ("stop", "empty", "faults", "ambiguous"):
        code, data = client(ws, "/api/run?key=" + key)
        assert code == 200 and data["source"] == "simulation"
        assert len(data["frames"]) == data["slots"] == sum(data["counts"].values())
        frame = data["frames"][148]
        assert frame["seq"] == 148 and len(frame["hist"]) == 16
        assert len(frame["hist"][0]) == 48
        if key == "stop":
            assert frame["x_m"] is not None
        if key in ("empty", "ambiguous"):
            assert not data["counts"].get("tracking")
    code, bundle = client(ws, "/api/export?format=zip&key=faults")
    assert code == 200
    with zipfile.ZipFile(io.BytesIO(bundle)) as z:
        meta = json.loads(z.read("manifest.json"))
        assert len(meta["history"]) == 2
        assert z.testzip() is None
        assert len(loads(z.read("recording.hlz")).frames) == 338
    assert client(ws, "/api/export?format=csv&key=stop")[1].count(b"\n") == 291
    assert client(ws, "/api/export?format=hlz&key=empty")[1] == demo("empty").dumps()
    assert client(ws, "/api/open", demo("empty").dumps()) == (200, {"key": "local"})
    assert client(ws, "/api/run?key=local")[1]["counts"]["absent"] > 0
    code, r = client(ws, "/api/offline?key=stop", {"first": 124, "last": 172})
    assert code == 200 and r["mode"] == "offline interval" and r["estimate_m"]
    code, r = client(ws, "/api/offline?key=faults", {"first": 170, "last": 225})
    assert code == 400


def test_staged_rehearsal():
    ws = Workspace()
    for stage in ("wall", "empty", "track"):
        assert client(ws, "/api/capture", dict(stage=stage, slots=24))[0] == 202
        assert ws.jobs.acquire(timeout=180)
        ws.jobs.release()
        job = client(ws, "/api/status")[1]["job"]
        assert job["stage"] == stage and "error" not in job
    assert ws.get(job["source"]).recording.source == "simulation"
    assert ws.get(job["source"]).observations == ws.get("stop").observations


def test_snapshot_selection_survives_another_upload(workspace):
    from hiddenlight import analyze

    ws = Workspace()
    a = ws.put("local", "First", analyze(demo("stop").prefix(50)))
    b = ws.put("local", "Second", analyze(demo("empty").prefix(51)))
    assert a != b
    assert len(loads(client(ws, "/api/export?format=hlz&key=" + a)[1]).frames) == 50
    assert len(loads(client(ws, "/api/export?format=hlz&key=" + b)[1]).frames) == 51
    for _ in range(6):
        assert ws.put("local", "Test", ws.get("stop")) != a
    assert client(ws, "/api/export?format=hlz&key=" + a)[0] == 400


def test_resume_enables_next_stage(tmp_path):
    from dataclasses import replace

    from hiddenlight import Instrument, Settings

    prior = replace(
        demo().prefix(48),
        source="device",
        clock="host-monotonic",
        settings=Settings(),
        session="fixture",
        origin="transport fixture",
    )
    ws = Workspace(
        Instrument("test-board", "fixture", tmp_path, geometry=prior.geometry, previous=prior)
    )
    status = ws.status()
    assert status["job"]["stage"] == "empty"
    assert status["job"]["source"] == status["initial"]
    assert len(ws.get(status["initial"]).history) == 1


def test_first_response_failure_preserves_verified_stage(monkeypatch, tmp_path):
    from dataclasses import replace

    from hiddenlight import Instrument, Settings

    prior = replace(
        demo().prefix(24),
        source="device",
        clock="host-monotonic",
        settings=Settings(),
        session="fixture",
        origin="transport fixture",
    )
    inst = Instrument("fixture", "fixture", tmp_path, geometry=prior.geometry, previous=prior)
    ws = Workspace(inst)
    checked = ws.status()["job"]
    calls = []

    def fail(stage, slots, callback):
        calls.append((stage, slots))
        raise TimeoutError("No response to configuration")

    monkeypatch.setattr(inst, "take", fail)
    ws.start("empty", 24)
    assert ws.jobs.acquire(timeout=30)
    ws.jobs.release()
    job = ws.status()["job"]
    assert not job["busy"] and "No response" in job["error"]
    assert job["stage"] == checked["stage"] == "wall"
    assert job["done"] == checked["done"] == 24 and job["source"] == checked["source"]
    assert calls == [("empty", 24)] and inst.previous is prior


def test_interrupted_stage_does_not_restore_retry_controls(monkeypatch, tmp_path):
    from dataclasses import replace

    from hiddenlight import Instrument, Settings

    rec = demo()
    prior = replace(
        rec.prefix(24),
        source="device",
        clock="host-monotonic",
        settings=Settings(),
        session="fixture",
        origin="transport fixture",
    )
    inst = Instrument("fixture", "fixture", tmp_path, geometry=prior.geometry, previous=prior)
    ws = Workspace(inst)

    def interrupt(stage, slots, callback):
        callback(rec.frames[24], ws.get(ws.initial).observations[-1])
        raise RuntimeError("Inspect partial acquisition")

    monkeypatch.setattr(inst, "take", interrupt)
    ws.start("empty", 24)
    assert ws.jobs.acquire(timeout=30)
    ws.jobs.release()
    job = ws.status()["job"]
    assert job["stage"] is None and job["done"] == 1 and "partial" in job["error"]


def test_sequential_comparison_requires_identical_input(workspace):
    ws = workspace
    run = ws.get("post-exit")
    route = "/api/confirmation?key=post-exit"
    assert client(ws, route, {}, token=False)[0] == 403
    code, confirmation = client(ws, route, {})
    assert code == 200 and confirmation["content_sha256"] == run.content_sha256
    assert confirmation["base_policy"] == run.policy["id"]
    assert confirmation["method"] == "predictive"
    assert confirmation["withheld"] == [218, 229, 242, 243, 244, 245]
    for s, obs in zip(confirmation["frames"], run.observations, strict=True):
        assert s["seq"] == obs.seq and s["t_ns"] == str(obs.t_ns)
        assert s["calibration"] == obs.calibration
        assert (s["state"] != "tracking") or obs.state == "tracking"
        assert "hist" not in s
    assert run.observations[218].state == ws.get("post-exit").observations[218].state == "tracking"
    assert client(ws, "/api/confirmation?key=missing", {})[0] == 400
