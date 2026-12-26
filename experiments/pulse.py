"""Causal optical readout with one unannounced local source.

The competing panel and interference scores are computed for the same lagged
contrast. The selector cannot use the exposure it acts on. This experiment
accepts only the registered finite-panel simulator with intact clocks.
"""

from __future__ import annotations

import numpy as np

from hiddenlight import calibrate

from . import families as model

CENTRES = np.arange(5, 22)  # within the 26-bin late gate
WIDTH = 2.1
THRESHOLD = 7.0
SHORT, LONG = 4, 8
OPTIONS = ("fixed", "expanded", "contrast", "level-check", "contrast-check")


def pulse_bank():
    """Three contiguous column pairs and 17 possible common delays."""
    offsets = np.arange(26) - CENTRES[:, None]
    g = np.exp(-0.5 * (offsets / WIDTH) ** 2)
    shapes = np.stack([g, offsets * g], axis=1)
    c = np.arange(3)[:, None, None] + np.arange(2)[None, :, None]
    columns = (c == np.arange(16) % 4).astype(float)
    return (columns[:, None, :, None, :, None] * shapes[None, :, None, :, None, :]).reshape(
        -1, 4, 16, 26
    )


def normalize(x):
    v = x.reshape(len(x), -1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def pulse_matches(scale, bank):
    """The detection atom has a fixed 2:1 column ratio, then removal relaxes it."""
    return normalize(model._rows(bank[:, 0] + 0.5 * bank[:, 2]) / scale)


def choose(history, contrast, check, threshold=THRESHOLD):
    """Use only rows before the reported sample. Returns a candidate and score."""
    v = history[LONG:].mean(axis=0)
    if contrast:
        v = (v - history[:LONG].mean(axis=0)) / np.sqrt(1 / SHORT + 1 / LONG)
    else:
        v /= np.sqrt(1 / SHORT + 1 / 24)
    j = int(np.argmax(v[:51]))
    if v[j] >= threshold and (not check or v[j] >= v[51:].max()):
        return j, float(v[j])
    return -1, 0.0


class Selector:
    def __init__(self, history, method):
        self.contrast = method != "level-check"
        self.check = method != "contrast"
        self.history = history.copy()
        self.index = self.first = -1
        self.peak = 0.0

    def select(self, seq):
        """Choose the best eligible match from first crossing through three more."""
        if self.first >= 0 and seq - self.first >= SHORT:
            return False
        j, score = choose(self.history, self.contrast, self.check)
        if score > self.peak:
            if self.first < 0:
                self.first = seq
            self.index, self.peak = j, score
        return True

    def remember(self, features):
        self.history[:-1] = self.history[1:]
        self.history[-1] = features


class SelectiveEvidence(model.Evidence):
    """One spatial matrix product per exposure plus small temporal corrections."""

    def __init__(self, shapes, cal, basis, references, method):
        # Quantile radii can jump at a single grid point when cumulative
        # mass is near 0.90. Keep the full spatial correlation in float64.
        self.basis = basis
        self.cal = cal
        self.scale = cal.noise[:, model.GATE :]
        self.templates = normalize((self.remove(shapes) / self.scale).reshape(624, 416))
        self.background = cal.background[:, model.GATE :]
        self.method = method
        self.selected = method not in OPTIONS[:2]
        if not self.selected:
            return
        bank = pulse_bank()
        self.pulses = pulse_matches(self.scale, bank)
        t = model._rows(shapes).reshape(len(self.templates), -1)
        inv = 1 / self.scale.ravel()
        norm = np.linalg.norm(t * inv, axis=1, keepdims=True)
        # Recover unprojected panel scores from pre-removal scores plus two
        # rank-five corrections. No second scan over positions is required.
        projected = (t - (t @ basis.T) @ basis) * inv
        self.ratio = (np.linalg.norm(projected, axis=1, keepdims=True) / norm).ravel()
        self.left = ((t * inv**2) @ basis.T) / norm
        self.right = (t @ basis.T) / norm
        # Fairly charge the 51 prospective QR factorizations and responses to setup.
        source = self.remove(bank) / self.scale
        q, _ = np.linalg.qr(source.reshape(-1, 4, 416).swapaxes(1, 2), mode="reduced")
        self.q = np.ascontiguousarray(q.swapaxes(1, 2))
        self.overlap = self.templates @ q
        energy = 1 - np.sum(self.overlap**2, axis=2)
        if np.any(energy < 1e-6):
            raise ValueError("an optical template is in the interference subspace")
        self.gain = 1 / np.sqrt(energy)
        # Reference-only initialization. Direct dot products here also serve as
        # an independent specification of the low-rank recovery above.
        h = np.stack([f.hist[:, model.GATE :] for f in references[-(SHORT + LONG) :]])
        x = (model._rows(h - self.background) / self.scale).reshape(len(h), -1)
        self.initial = x @ np.vstack([self.pulses, t * inv / norm]).T
        self.selector = Selector(self.initial, method)

    def recover(self, raw, z, score):
        """Raw panel evidence before the rank-five projection or clipping."""
        extra = z - np.clip(z, -8, 8)
        if extra.any():
            keep = extra != 0
            score = score + self.templates[:, keep] @ extra[keep]
        a = self.left @ (self.basis @ raw)
        b = self.right @ (self.basis @ (z / self.scale.ravel()))
        return self.ratio * score + a + b

    def scores(self, frame):
        if frame.phase != "track" or frame.issue:
            raise ValueError("intact scene frames only")
        active = self.selected and self.selector.select(frame.seq)
        j = self.selector.index if self.selected else -1
        raw = model._rows(frame.hist[:, model.GATE :] - self.background).ravel()
        y = raw - (raw @ self.basis.T) @ self.basis
        z = y / self.scale.ravel()
        clipped = z.clip(-8, 8)
        score = self.templates @ clipped
        if active:
            local = self.pulses @ (raw / self.scale.ravel())
            self.selector.remember(np.concatenate([local, self.recover(raw, z, score)]))
        if j < 0:
            return score
        return (score - self.overlap[j] @ (self.q[j] @ clipped)) * self.gain[j]


class Readout(model.Readout):
    """Reuses the same 624 optical states, position filter and history check."""

    def __init__(self, settings, geometry, references, basis, method):
        if (
            len(references) != 48
            or settings.sensor != "simulated"
            or method not in OPTIONS
            or len(basis) != (24 if method == "expanded" else 5)
            or any(f.seq != i or f.t_ns != i * settings.dt_ns for i, f in enumerate(references))
        ):
            raise ValueError("use the matched basis and 48 simulated references")
        self.cal = calibrate(references[:24], references[24:], settings, geometry)
        self.settings = settings
        self.evidence = SelectiveEvidence(
            model.templates(geometry, settings, self.cal), self.cal, basis, references, method
        )
        self.filter = model.Filter(geometry, True)
        self.guard = model.Coherence()
        self.last = references[-1]
