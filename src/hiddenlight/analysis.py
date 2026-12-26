"""Synchronize each decision to the source frame. Truth is joined only after inference."""

from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from .catalog import archived, program
from .consensus import Tracker
from .predictive import BOUNDARY, PredictiveTracker
from .recording import Frame, Geometry, Recording, Settings, canonical
from .tracker import Observation

PUBLISHED_DATA = "67543269cd0c92ea7e8d4cf85dbbdc874e9a1ef66230259ec8f9ccb685a3c098"
PUBLISHED_COMMIT = "15314de422a765a2d1b72ea7037dfafb2f908d7c"


def content_id(recording):
    """SHA-256 of the canonical header and samples, independent of gzip version."""
    state = hashlib.sha256(canonical(recording.header()) + b"\n")
    for f in recording.frames:
        state.update(canonical(f.payload()) + b"\n")
    return state.hexdigest()


@dataclass(frozen=True)
class Run:
    recording: Recording
    observations: tuple[Observation, ...]
    history: tuple
    method: str
    policy: dict
    calibration_issue: str | None = None
    _binding: str | None = field(default=None, repr=False)

    def _digest(self):
        """Bind a completed inference to inputs and outputs, including fits.

        This local consistency check is not proof of acquisition provenance.
        """
        h = hashlib.sha256(
            canonical([self.recording.header(), self.method, self.policy, self.calibration_issue])
        )
        for f, o in zip(self.recording.frames, self.observations, strict=True):
            h.update(canonical([f.seq, f.t_ns, f.phase, f.issue, vars(o)]))
            for a in (f.hist, f.ambient, f.distance_mm, f.spots_m):
                if a is not None:
                    h.update(a.astype("<f8" if self.indexed else "<i4", copy=False).tobytes())
        for fit in self.history:
            h.update(canonical(fit.summary()))
            h.update(fit.background.astype("<f8", copy=False).tobytes())
            h.update(fit.noise.astype("<f8", copy=False).tobytes())
        return h.hexdigest()

    def verify(self):
        if self._digest() != self._binding:
            raise ValueError(
                "Input or decisions changed since inference. Replay before export or assessment."
            )

    def __post_init__(self):
        if any(
            (f.seq, f.t_ns) != (o.seq, o.t_ns)
            for f, o in zip(self.recording.frames, self.observations, strict=True)
        ):
            raise ValueError("track and histogram timestamps differ")
        if self._binding is None:
            object.__setattr__(self, "_binding", self._digest())
        else:
            self.verify()

    @property
    def indexed(self):
        return self.recording.clock == "index-only"

    @cached_property
    def content_sha256(self):
        return self.policy["inputs_sha256"] if self.indexed else content_id(self.recording)

    @property
    def simulated_reference(self):
        """Display-only reference joined to a completed run by recording content."""
        if self.recording.source != "simulation":
            return None
        return program(self.recording.source, self.content_sha256, len(self.observations))

    @property
    def optical_readout(self):
        """An archived alternative on four known simulations. Never used in tracking."""
        if self.recording.source != "simulation" or self.method != "consensus":
            return None
        self.verify()
        result = archived(self.recording.source, self.content_sha256)
        if result is None:
            return None
        if result["content_sha256"] != self.content_sha256 or result["method"] != "trained-split":
            raise ValueError("archived optical comparison and input disagree")
        for f, o in zip(result["frames"], self.observations, strict=True):
            if (f["seq"], f["t_ns"], f["calibration"]) != (o.seq, str(o.t_ns), o.calibration):
                raise ValueError("archived optical comparison is out of sync")
            tracking = f["state"] == "tracking"
            if f["state"] not in {
                "tracking",
                "calibrating",
                "lost",
                "absent",
                "insufficient",
            } or any((f[k] is not None) != tracking for k in ("x_m", "z_m", "radius_m")):
                raise ValueError("archived optical state and coordinates disagree")
        return result

    def manifest(self):
        self.verify()
        rec = self.recording
        header = rec.header()
        header["content_sha256"] = self.content_sha256
        if self.calibration_issue:
            header["calibration_issue"] = self.calibration_issue
        if self.indexed:
            header.update(
                profile=None,
                settings=dict(
                    zones=16, bins=128, bin_ps=250, unit="processed", hz=None, start=None
                ),
                geometry=dict(wall_m=0.82, screen_x=-0.30, screen_z=0.65),
            )
        states = Counter(o.state for o in self.observations)
        return dict(
            **header,
            method=self.method,
            policy=self.policy,
            counts=dict(states),
            history=[c.summary() for c in self.history],
            references=dict(
                wall=sum(f.phase == "wall" for f in rec.frames),
                empty=sum(f.phase == "empty" for f in rec.frames),
            ),
        )

    def rows(self):
        self.verify()
        for f, o in zip(self.recording.frames, self.observations, strict=True):
            row = o.row()
            if self.indexed:
                row["t_ns"] = None
            yield dict(**row, phase=f.phase, issue=f.issue)

    def csv(self):
        buf = io.StringIO(newline="")
        rows = list(self.rows())
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return buf.getvalue()

    def bundle(self):
        """Portable export. Raw/reference samples and derived tracks stay aligned by seq."""
        manifest = self.manifest()
        files = {
            "tracks.csv": self.csv().encode(),
            "tracks.jsonl": b"".join(canonical(row) + b"\n" for row in self.rows()),
        }
        if self.indexed:
            # No invented acquisition times, reference or raw settings.
            files["processed.jsonl"] = b"".join(
                canonical(dict(seq=f.seq, hist=f.hist.tolist(), spots_m=f.spots_m.tolist())) + b"\n"
                for f in self.recording.frames
            )
        else:
            files["recording.hlz"] = self.recording.dumps()
            labels = self.simulated_reference
            if labels is not None:
                files["simulated-reference.json"] = canonical(labels)
            readout = self.optical_readout
            if readout is not None:
                files["optical-readout.json"] = canonical(readout)
            for cal in self.history:
                files[f"calibration/{cal.id}.json"] = canonical(
                    dict(
                        **cal.summary(),
                        background=cal.background.tolist(),
                        noise=cal.noise.tolist(),
                    )
                )
        manifest["sha256"] = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
        files["manifest.json"] = canonical(manifest)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for k, data in files.items():
                z.writestr(zipfile.ZipInfo(k), data, compress_type=zipfile.ZIP_DEFLATED)
        return buf.getvalue()

    def export(self, path):
        path = Path(path)
        if path.suffix not in (".csv", ".zip", ".jsonl"):
            raise ValueError("export to .zip for full data, .csv or .jsonl for decisions")
        if path.suffix == ".csv":
            data = self.csv().encode()
        elif path.suffix == ".zip":
            data = self.bundle()
        else:
            data = b"".join(canonical(row) + b"\n" for row in self.rows())
        with path.open("xb") as dest:
            dest.write(data)
        return path


def analyze(
    recording: Recording,
    *,
    method="consensus",
    threshold=None,
    seed=42,
    settings=None,
    geometry=None,
):
    recording.require(settings or recording.settings, geometry)
    if method == "predictive":
        tracker = PredictiveTracker(
            recording.settings, recording.geometry, threshold=threshold, seed=seed
        )
    else:
        tracker = Tracker(
            recording.settings, recording.geometry, method=method, threshold=threshold, seed=seed
        )
    decisions = tuple(tracker.update(f) for f in recording.frames)
    issue = tracker.invalid
    if recording.origin.startswith("Incomplete"):
        issue = "Interrupted acquisition. Inspect the prefix and start a new session."
    elif recording.frames[-1].phase == "empty":
        try:
            tracker.finish_calibration()
        except ValueError as exc:
            issue = str(exc)
    if recording.origin.startswith("Recalibration"):
        issue = "Mount moved. Repeat wall and empty references."
    return Run(
        recording,
        decisions,
        tuple(tracker.history),
        method,
        dict(
            id=tracker.policy_id,
            seed=seed,
            threshold=tracker.threshold,
            support=tracker.support,
            **({"boundary": BOUNDARY} if method == "predictive" else {}),
            mode="causal",
            version="0.1.0",
        ),
        calibration_issue=issue,
    )


def published(root):
    """Read the authors' fixed *processed* series and their recorded particle means.

    This is replay only. No estimation, inference on new settings or scoring.
    """
    folder = Path(root) / "paper" / "captured_data" / "st_spad_person_tracking"
    files = sorted(folder.glob("volume_*.npz"))
    if len(files) != 475 or sum(p.stat().st_size for p in files) > 32 * 1024**2:
        raise ValueError("need the full pinned upstream tracking directory")
    data = [p.read_bytes() for p in files]
    if hashlib.sha256(b"".join(data)).hexdigest() != PUBLISHED_DATA:
        raise ValueError("unexpected processed inputs, use the pinned consumer-nlos revision")
    frames, obs = [], []
    for i, payload in enumerate(data):
        with np.load(io.BytesIO(payload), allow_pickle=False) as item:
            h, spots, samples = item["hists"], item["pt_cloud"], item["particles"][:, [0, 2]]
        mean = samples.astype(float).mean(axis=0)
        radius = float(np.quantile(np.linalg.norm(samples - mean, axis=1), 0.9))
        # A sequence index is the only clock available. Never export it as real time.
        frames.append(Frame(i, i, "track", h, spots_m=spots))
        obs.append(
            Observation(
                i,
                i,
                0,
                None,
                "recorded",
                "published estimate",
                "Processed replay only. Presence and error are unknown.",
                float(mean[0]),
                float(mean[1]),
                radius,
            )
        )
    rec = Recording(
        "published-object-tracking",
        "upstream-processed",
        Settings(sensor="ST upstream", firmware="unknown", bins=128, unit="processed"),
        Geometry(wall_m=0.82),
        tuple(frames),
        "index-only",
        PUBLISHED_COMMIT,
    )
    return Run(
        rec,
        tuple(obs),
        (),
        "recorded particles",
        dict(
            mode="published replay",
            inputs_sha256=PUBLISHED_DATA,
            scope="no independent truth or acquisition timestamps",
        ),
    )
