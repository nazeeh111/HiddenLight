"""Small loopback-only instrument. No remote assets or network telemetry."""

from __future__ import annotations

import json
import mimetypes
import secrets
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .analysis import analyze, published
from .catalog import DEMOS, demo, studies
from .offline import reconstruct
from .recording import MAX_BYTES, canonical, load, loads

WEB = Path(__file__).with_name("web")


def payload(run):
    result = run.manifest()
    rows = []
    for f, row in zip(run.recording.frames, run.rows(), strict=True):
        # JS numbers cannot represent arbitrary absolute nanoseconds. Supply a
        # separate elapsed clock and preserve absolute time as a decimal string.
        if not run.indexed:
            row["time_s"] = (f.t_ns - run.recording.frames[0].t_ns) / 1e9
            row["t_ns"] = str(f.t_ns)
        raw = f.payload()
        for k in ("hist", "ambient", "distance_mm", "spots_m"):
            row[k] = raw.get(k)
        rows.append(row)
    result["frames"] = rows
    labels = run.simulated_reference
    if labels is not None:
        result["simulated_reference"] = labels
    alternative = run.optical_readout
    if alternative is not None:
        result["optical_readout"] = alternative
    result["backgrounds"] = {c.id: c.background.tolist() for c in run.history}
    return result


def confirmation(run):
    """Compare two causal decisions on exactly the same recorded measurements."""
    run.verify()
    if run.indexed or run.method != "consensus":
        raise ValueError("use an original raw recording for rule comparison")
    strict = analyze(run.recording, method="predictive")
    withheld = []
    frames = []
    for a, b in zip(run.observations, strict.observations, strict=True):
        if a.calibration != b.calibration or (
            b.state == "tracking" and (a.state != "tracking" or (a.x_m, a.z_m) != (b.x_m, b.z_m))
        ):
            raise ValueError("the sequential rule changed a proposal")
        if a.state == "tracking" and b.state != "tracking":
            withheld.append(a.seq)
        frames.append(
            dict(
                seq=b.seq,
                t_ns=str(b.t_ns),
                calibration=b.calibration,
                state=b.state,
                reason=b.reason,
                accumulated=b.accumulated,
                probe_support=b.probe_support,
            )
        )
    return dict(
        content_sha256=strict.content_sha256,
        base_policy=run.policy["id"],
        method=strict.method,
        policy=strict.policy,
        withheld=withheld,
        frames=frames,
    )


class Workspace:
    def __init__(self, instrument=None, file=None, upstream=None):
        self.instrument = instrument
        self.token = secrets.token_urlsafe(32)
        self.names = DEMOS.copy()
        self.runs = {}
        self.revisions = {}
        self.recent = []
        self.initial = "stop"
        self.lock = threading.Lock()
        self.jobs = threading.Lock()
        self.capture = {"busy": False, "done": 0, "stage": None}
        if instrument and instrument.previous:
            rec = instrument.previous
            resumed = analyze(rec)
            self.initial = self.put("capture", rec.session, resumed)
            phase = rec.frames[-1].phase
            last = next(
                (i for i, f in enumerate(reversed(rec.frames)) if f.phase != phase), len(rec.frames)
            )
            self.capture.update(stage=phase, done=last, source=self.initial, name=rec.session)
            if resumed.calibration_issue:
                self.capture.update(stage="recalibrate", error=resumed.calibration_issue)
        if file:
            self.put("local", "Local recording", analyze(load(file)))
            self.initial = "local"
        if upstream:
            self.put("published", "Published tracking", published(upstream))

    def put(self, key, name, run):
        with self.lock:
            base = key
            version = self.revisions[base] = self.revisions.get(base, 0) + 1
            if version > 1:
                key = f"{base}-{version}"
                name = f"{name} · {version}"
            self.runs[key] = run
            self.names[key] = name
            if base != "published":
                self.recent.append(key)
                if len(self.recent) > 6:
                    old = self.recent.pop(0)
                    del self.runs[old], self.names[old]
                    if old == self.initial:
                        self.initial = key
            return key

    def get(self, key):
        with self.lock:
            if key not in self.names:
                raise ValueError("Recording unavailable. Refresh to choose an available snapshot.")
            if key not in self.runs:
                self.runs[key] = analyze(demo(key))
            return self.runs[key]

    def status(self):
        with self.lock:
            return dict(
                names=self.names.copy(),
                initial=self.initial,
                mode="device" if self.instrument else "rehearsal",
                job=self.capture.copy(),
                profile=None
                if not self.instrument
                else dict(
                    geometry=asdict(self.instrument.geometry),
                    settings=asdict(self.instrument.settings),
                ),
            )

    def start(self, stage, slots):
        if (
            stage not in ("wall", "empty", "track")
            or type(slots) is not int
            or not 1 <= slots <= 3000
        ):
            raise ValueError("invalid capture stage or length")
        if self.capture.get("stage") == "recalibrate" and stage != "wall":
            raise ValueError("Repeat the wall and empty references before tracking")
        if not self.jobs.acquire(blocking=False):
            raise ValueError("a stage is already active")
        if not self.instrument:
            prev = self.capture.get("stage")
            if (stage == "empty" and prev != "wall") or (stage == "track" and prev != "empty"):
                self.jobs.release()
                raise ValueError("rehearse wall and empty calibration first")
        # Preserve the last verified stage when an attempt fails before it
        # writes any data. Never retry a command or advance a stage implicitly.
        checkpoint = self.capture.copy()
        before = self.instrument.previous if self.instrument else None
        self.capture = dict(busy=True, stage=stage, done=0)

        def perform():
            def step(f, o):
                with self.lock:
                    self.capture.update(done=self.capture["done"] + 1, last=o.row())

            try:
                if self.instrument:
                    path, run = self.instrument.take(stage, slots, step)
                    label = path.name
                    key = "capture"
                else:
                    rec = demo("stop")
                    end = {"wall": 24, "empty": 48, "track": len(rec.frames)}[stage]
                    run = analyze(rec.prefix(end))
                    key, label = "practice", "Simulated rehearsal"
                    self.capture["done"] = sum(f.phase == stage for f in run.recording.frames)
                key = self.put(key, label, run)
                with self.lock:
                    self.capture.update(busy=False, source=key, name=label)
                    if run.calibration_issue:
                        self.capture.update(
                            stage="recalibrate", error=f"{run.calibration_issue} Saved {label}"
                        )
            except Exception as exc:
                with self.lock:
                    unchanged = self.instrument and self.instrument.previous is before
                    if (
                        unchanged
                        and not self.capture["done"]
                        and not isinstance(exc, FileExistsError)
                    ):
                        self.capture = dict(checkpoint, busy=False, error=str(exc))
                    else:
                        self.capture.update(busy=False, error=str(exc), stage=None)
            finally:
                self.jobs.release()

        threading.Thread(target=perform, daemon=False).start()


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass

    def _send(self, data, mime="application/json", code=200, filename=None):
        body = data if isinstance(data, bytes) else canonical(data)
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'",
        )
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def _request(self, write=False):
        host = f"127.0.0.1:{self.server.server_port}"
        if (
            self.headers.get("Host") != host
            or self.headers.get("Origin", "http://" + host) != "http://" + host
        ):
            return self._send({"error": "open the printed loopback URL"}, code=403)
        ws = self.server.workspace
        url = urlsplit(self.path)
        path = url.path
        q = parse_qs(url.query)
        key = q.get("key", ["stop"])[0]
        if write:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get("X-HiddenLight") != ws.token:
                # Finish small control messages before closing the connection.
                # Otherwise clients sending headers and body separately can see
                # a reset in place of the 403 refusal.
                if 0 < length <= 4096:
                    self.rfile.read(length)
                return self._send({"error": "refresh the instrument"}, code=403)
            if not 0 < length <= (MAX_BYTES if path == "/api/open" else 4096):
                raise ValueError("empty or oversized request")
            body = self.rfile.read(length)
            if path == "/api/open":
                rec = loads(body)
                run = analyze(rec)
                current = ws.put("local", "Local recording", run)
                return self._send(dict(key=current))
            args = json.loads(body)
            if path == "/api/capture":
                ws.start(args["stage"], args["slots"])
                return self._send(ws.status(), code=202)
            if path == "/api/confirmation":
                return self._send(confirmation(ws.get(key)))
            if path == "/api/offline":
                result = reconstruct(
                    ws.get(key).recording,
                    args["first"],
                    args["last"],
                    estimator=args.get("estimator", "column-min"),
                )
                return self._send(
                    dict(
                        **result.summary(), image=result.image.tolist(), grid_m=result.grid.tolist()
                    )
                )
        elif path in ("/", "/index.html"):
            doc = (WEB / "index.html").read_text().replace("LOCAL_TOKEN", ws.token)
            return self._send(doc.encode(), "text/html; charset=utf-8")
        elif path in (
            "/app.js",
            "/plots.js",
            "/app.css",
            "/mark.svg",
            "/PublicSans-Regular.woff2",
            "/PublicSans-SemiBold.woff2",
            "/PublicSans-Bold.woff2",
        ):
            asset = WEB / path[1:]
            return self._send(
                asset.read_bytes(),
                mimetypes.guess_type(asset.name)[0] or "application/octet-stream",
            )
        elif path == "/api/challenge":
            from .challenge import exhibit

            return self._send(exhibit())
        elif path == "/api/studies":
            return self._send(studies())
        elif path == "/api/status":
            return self._send(ws.status())
        elif path == "/api/run":
            return self._send(payload(ws.get(key)))
        elif path == "/api/export":
            run = ws.get(key)
            fmt = q.get("format", ["zip"])[0]
            if fmt == "csv":
                return self._send(run.csv().encode(), "text/csv", filename=f"{key}-tracks.csv")
            if fmt == "zip":
                return self._send(run.bundle(), "application/zip", filename=f"{key}.zip")
            if fmt == "hlz" and not run.indexed:
                return self._send(
                    run.recording.dumps(), "application/octet-stream", filename=f"{key}.hlz"
                )
            raise ValueError("unsupported export format")
        self._send({"error": "unknown route"}, code=404)

    def _safe(self, write):
        try:
            self._request(write)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            RuntimeError,
            OverflowError,
            RecursionError,
        ) as exc:
            self._send({"error": str(exc)[:240]}, code=400)

    def do_GET(self):
        self._safe(False)

    def do_POST(self):
        self._safe(True)


def server(port=8765, instrument=None, file=None, upstream=None):
    ws = Workspace(instrument, file, upstream)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.workspace = ws
    return srv


def serve(port, instrument=None, file=None, upstream=None):
    with server(port, instrument, file, upstream) as srv:
        print(f"HiddenLight   http://127.0.0.1:{srv.server_port}/", flush=True)
        srv.serve_forever()
