"""Command-line interface for local-only operation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .analysis import analyze, content_id, published
from .catalog import DEMOS, demo
from .consensus import METHODS
from .guided import GUIDE, Instrument
from .offline import reconstruct
from .recording import Geometry, Settings, load
from .reference import evaluate_reference, read_csv
from .sensor import inspect_probe, ports, probe
from .simulate import CASES, DRIFTS, simulate


def _json(data):
    print(json.dumps(data, allow_nan=False, indent=2))


def _profile(path):
    if path is None:
        return Settings(), Geometry()
    data = json.loads(path.read_text())
    if set(data) != {"settings", "geometry"}:
        raise ValueError("profile needs settings and geometry")
    return Settings(**data["settings"]), Geometry(**data["geometry"])


def _source(name):
    if name in DEMOS:
        return demo(name)
    return load(name)


def _device(p):
    p.add_argument("--port", required=True, help="explicit ST USB device from hiddenlight devices")
    p.add_argument("--profile", type=Path, help="survey and requested settings JSON")
    p.add_argument("--session", default=None, help="pseudonymous session ID")
    p.add_argument("--dir", type=Path, default=Path("captures"), help="private destination")
    p.add_argument("--previous", type=Path, help="verified earlier device snapshot")


def parser():
    p = argparse.ArgumentParser(
        prog="hiddenlight", description="Record and inspect around-corner timing histograms."
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("devices", help="list ST USB candidates without opening them")
    probe_p = sub.add_parser("probe", help="request and validate an eight-slot USB wall burst")
    probe_p.add_argument("--port", required=True)
    probe_p.add_argument("--profile", type=Path)
    probe_p.add_argument(
        "--out", type=Path, help="archive and read back the diagnostic burst (.hlz)"
    )
    cal = sub.add_parser("calibrate", help="guided wall and empty reference acquisition")
    _device(cal)
    cal.add_argument("--slots", type=int, default=50)
    cap = sub.add_parser("capture", help="add one stage to a recording")
    _device(cap)
    cap.add_argument("--stage", choices=tuple(GUIDE), default="track")
    cap.add_argument("--slots", type=int, default=250)
    cap.add_argument(
        "--live", action="store_true", help="print a causal decision per slot on stderr"
    )
    sim = sub.add_parser("simulate", help="generate a fresh synthetic file")
    sim.add_argument("case", choices=CASES)
    sim.add_argument("out", type=Path)
    sim.add_argument("--drift", choices=DRIFTS, default="step")
    sim.add_argument("--seed", type=int, default=7)
    sim.add_argument("--signal", type=float, default=1)
    for cmd, help_text in (
        ("replay", "replay the recorded histogram stream"),
        ("export", "export tracks or a full synchronized bundle"),
        ("inspect", "inspect recorded settings and provenance"),
        ("reconstruct", "offline interval backprojection"),
        ("assess", "score a device recording against independent observations"),
    ):
        a = sub.add_parser(cmd, help=help_text)
        a.add_argument("source", help="file.hlz or " + ", ".join(DEMOS))
        if cmd in ("export", "replay", "assess"):
            a.add_argument("--method", choices=(*METHODS, "predictive"), default="consensus")
            a.add_argument("--require-profile", type=Path)
        if cmd == "replay":
            a.add_argument("--frames", action="store_true", help="one JSON decision per line")
        if cmd == "export":
            a.add_argument("out", type=Path, help=".zip includes raw, settings and calibration")
        if cmd == "reconstruct":
            a.add_argument("--estimator", choices=("projected", "column-min"), default="column-min")
            a.add_argument("first", type=int)
            a.add_argument("last", type=int)
            a.add_argument("--out", type=Path, help="save the full score grid as JSON")
        if cmd == "assess":
            a.add_argument("reference", type=Path)
            a.add_argument("sync", type=Path)
            a.add_argument("--tolerance-ms", type=float, default=12)
    pub = sub.add_parser(
        "published", help="replay recorded upstream particles and processed histograms"
    )
    pub.add_argument("root", type=Path)
    pub.add_argument("--export", type=Path)
    pair = sub.add_parser("challenge", help="test a registered second view in simulation")
    pair.add_argument("case", nargs="?", choices=("repeat", "target", "echo", "twin"))
    pair.add_argument("--first", type=Path, help="registered simulated A burst")
    pair.add_argument("--second", type=Path, help="new B burst with matching displacement")
    booklet = sub.add_parser("standalone", help="build a self-contained HTML demo")
    booklet.add_argument("out", type=Path)
    app = sub.add_parser("serve", help="start the local instrument on 127.0.0.1")
    app.add_argument("--http-port", type=int, default=8765)
    app.add_argument("--file", type=Path, help="start with a saved .hlz recording")
    app.add_argument("--published", type=Path, help="add a pinned consumer-nlos checkout")
    app.add_argument("--port", help="enable capture only for this ST USB board")
    app.add_argument("--profile", type=Path)
    app.add_argument("--session", default=None)
    app.add_argument("--dir", type=Path, default=Path("captures"))
    app.add_argument("--previous", type=Path)
    return p


def execute(args):
    cmd = args.command
    if cmd == "challenge":
        from .challenge import example
        from .parallax import confirm, plan

        if args.first:
            if args.case:
                raise ValueError("choose a bundled case or a new first burst")
            p = plan(load(args.first))
            return _json(confirm(p, load(args.second)) if args.second else p.summary())
        if args.second:
            raise ValueError("--second requires --first")
        return _json(example(args.case or "target"))
    if cmd == "standalone":
        from .standalone import standalone

        print(standalone(args.out))
        return
    if cmd == "devices":
        return _json(dict(st_usb_candidates=ports(), histogram_access="unverified until probe"))
    if cmd == "probe":
        settings, geometry = _profile(args.profile)
        return _json(probe(args.port, settings, geometry=geometry, out=args.out))
    if cmd == "simulate":
        rec, _ = simulate(args.case, args.seed, drift=args.drift, signal=args.signal)
        rec.save(args.out)
        return _json({**rec.header(), "content_sha256": content_id(rec)})
    if cmd in ("capture", "calibrate", "serve"):
        previous = load(args.previous) if args.previous else None
        if args.profile or previous is None:
            settings, g = _profile(args.profile)
        else:
            settings, g = previous.settings, previous.geometry
        instrument = (
            Instrument(
                args.port,
                args.session or (previous.session if previous else "bench"),
                args.dir,
                settings,
                g,
                previous,
            )
            if args.port
            else None
        )
        if cmd == "serve":
            from .app import serve

            if not instrument and (args.previous or args.profile):
                raise ValueError("capture settings require an explicit device port")
            return serve(args.http_port, instrument, args.file, args.published)
        phases = ("wall", "empty") if cmd == "calibrate" else (args.stage,)

        def stream(frame, obs):
            if getattr(args, "live", False):
                print(json.dumps(obs.row(), allow_nan=False), file=sys.stderr, flush=True)

        for phase in phases:
            if cmd == "calibrate":
                input(GUIDE[phase] + " Press Enter to acquire. ")
            path, run = instrument.take(phase, args.slots, stream)
            print(f"Verified {path}", file=sys.stderr)
        if run.calibration_issue:
            _json(run.manifest())
            print(run.calibration_issue, file=sys.stderr)
            return 2
        return _json(run.manifest())
    if cmd == "published":
        run = published(args.root)
        if args.export:
            run.export(args.export)
        return _json(run.manifest())
    rec = _source(args.source)
    if cmd == "inspect":
        info = {**rec.header(), "content_sha256": content_id(rec)}
        if rec.origin.startswith("Diagnostic wire probe."):
            try:
                info["diagnostic"] = inspect_probe(rec)
            except (ValueError, RuntimeError) as exc:
                info["diagnostic"] = {"error": str(exc)}
        return _json(info)
    if cmd == "reconstruct":
        result = reconstruct(rec, args.first, args.last, estimator=args.estimator)
        if args.out:
            with args.out.open("x") as dest:
                json.dump(
                    dict(
                        **result.summary(), image=result.image.tolist(), grid_m=result.grid.tolist()
                    ),
                    dest,
                    allow_nan=False,
                )
        return _json(result.summary())
    if args.require_profile:
        rec.require(*_profile(args.require_profile))
    run = analyze(rec, method=args.method)
    if cmd == "export":
        run.export(args.out)
        return _json(dict(path=str(args.out), slots=len(run.observations), source=rec.source))
    if cmd == "assess":
        return _json(
            evaluate_reference(
                run,
                read_csv(args.reference),
                json.loads(args.sync.read_text()),
                tolerance_ms=args.tolerance_ms,
            )
        )
    if args.frames:
        for row in run.rows():
            print(json.dumps(row, allow_nan=False))
    else:
        manifest = run.manifest()
        _json(
            ({"calibration_issue": run.calibration_issue} if run.calibration_issue else {})
            | {
                k: manifest[k]
                for k in (
                    "session",
                    "source",
                    "clock",
                    "method",
                    "policy",
                    "counts",
                    "references",
                    "slots",
                    "profile",
                )
            }
        )


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return execute(args)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, EOFError, ImportError) as exc:
        print(f"hiddenlight: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
