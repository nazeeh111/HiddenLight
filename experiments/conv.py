"""A trained temporal CNN comparator for the same 16 x 48 synthetic recordings.

Adapted architecture from Behari et al., DENALI. Different sensor, supervision,
presence head and preprocessing. No third-party weights or capture data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hiddenlight.calibration import calibrate
from hiddenlight.model import project
from hiddenlight.recording import canonical

from .bench import ROOT, evaluate, frozen, protocol_id, read_result, write_result
from .design import trials

WEIGHTS = ROOT / "results/temporal.npz"
CONFIG = ROOT / "results/temporal.json"
SEED = 7281
GATES = (0.5, 0.9, 0.99, 0.999, 0.9999)


class TemporalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        # Delay, plus 16 wall channels. As in DENALI, convolve over time only.
        for i, j, k in [(17, 128, 5), (128, 128, 3), (128, 64, 3)]:
            layers.extend(
                [nn.Conv1d(i, j, k, padding=k // 2, bias=False), nn.BatchNorm1d(j), nn.GELU()]
            )
        self.net = nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, 3),
        )

    def forward(self, x):
        return self.net(x)


def features(f, cal):
    start = int(np.ceil(cal.wall_bins.max())) + 7
    x = project(f.hist[:, start:] - cal.background[:, start:]) / cal.noise[:, start:]
    j = np.arange(28)[None, :] + 10 + cal.wall_bins[:, None] - start
    left = np.floor(j).astype(int)
    frac = j - left
    r = np.arange(16)[:, None]
    aligned = (
        x[r, left.clip(0, x.shape[1] - 1)] * (1 - frac)
        + x[r, (left + 1).clip(0, x.shape[1] - 1)] * frac
    )
    aligned[(left < 0) | (left + 1 >= x.shape[1])] = 0
    return np.vstack([aligned.clip(-8, 8), np.linspace(-1, 1, 28)]).astype("f")


def prepare(rec):
    wall = [f for f in rec.frames[:48] if f.phase == "wall"]
    empty = [f for f in rec.frames[:48] if f.phase == "empty"]
    return calibrate(wall, empty, rec.settings, rec.geometry)


def training_set():
    inputs, targets = [], []
    for trial in trials("pilot"):
        if trial.session != 1001:
            continue
        rec, truth = trial.inputs()
        cal = prepare(rec)
        for f, t in zip(rec.frames[48:], truth[48:], strict=True):
            inputs.append(features(f, cal))
            targets.append(
                [int(t.present), ((t.x or 0.72) - 0.72) / 0.2, ((t.z or 0.78) - 0.78) / 0.2]
            )
    return torch.from_numpy(np.stack(inputs)), torch.tensor(targets, dtype=torch.float32)


def fit():
    x, y = training_set()
    net = TemporalCNN()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    start = time.perf_counter()
    curve = []
    for epoch in range(60):
        losses = []
        for idx in torch.randperm(len(x)).split(64):
            target = y[idx]
            pred = net(x[idx])
            det = nn.functional.binary_cross_entropy_with_logits(pred[:, 0], target[:, 0])
            errors = (pred[:, 1:] - target[:, 1:]).square().sum(1)
            loss = det + (errors * target[:, 0]).sum() / target[:, 0].sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        curve.append(round(float(np.mean(losses)), 6))
        if (epoch + 1) % 5 == 0:
            print("Epoch", epoch + 1, curve[-1], flush=True)
    stats = dict(frames=len(x), training_s=time.perf_counter() - start, training_loss=curve)
    return net.eval(), stats


@torch.no_grad()
def predict(net, trial):
    rec, truth = trial.inputs()
    t0 = time.perf_counter()
    cal = prepare(rec)
    rows = []
    history = deque(maxlen=3)
    for f in rec.frames[48:]:
        start, cpu = time.perf_counter_ns(), time.process_time_ns()
        a = torch.from_numpy(features(f, cal)).unsqueeze(0)
        history.append(net(a)[0].numpy())
        logit, x, z = np.mean(history, axis=0)
        q = 1 / (1 + np.exp(-float(logit)))
        wall = (time.perf_counter_ns() - start) / 1e6
        cost = (time.process_time_ns() - cpu) / 1e6
        rows.append(
            [
                f.seq,
                "tracking",
                "cnn",
                round(0.72 + 0.2 * float(x), 7),
                round(0.78 + 0.2 * float(z), 7),
                None,
                float(round(q, 7)),
                None,
                round(wall, 6),
                round(cost, 6),
            ]
        )
    elapsed = time.perf_counter() - t0
    key = hashlib.sha256(canonical(rec.header()))
    for f in rec.frames:
        key.update(canonical([f.seq, f.t_ns, f.phase, f.issue]))
        for a in (f.hist, f.distance_mm, f.ambient):
            key.update(a.astype("<i4", copy=False).tobytes())
    return dict(
        trial=asdict(trial),
        method="cnn",
        inputs=key.hexdigest(),
        frames=rows,
        ref_s=48 / rec.settings.hz,
        empty_refs=24,
        hz=rec.settings.hz,
        elapsed_s=elapsed,
        setup_and_loop_s=elapsed - sum(r[-2] for r in rows) / 1000,
        truth=[
            [
                t.seq,
                t.present,
                round(t.x, 7) if t.present else None,
                round(t.z, 7) if t.present else None,
                t.event,
            ]
            for t in truth[48:]
        ],
    )


def score_pilot(net):
    """Evaluate only the independent pilot validation session."""
    validation = [predict(net, t) for t in trials("pilot") if t.session == 1002]
    errors = [
        np.hypot(r[3] - y[2], r[4] - y[3])
        for v in validation
        for r, y in zip(v["frames"], v["truth"], strict=True)
        if y[1]
    ]
    radius = round(float(np.quantile(errors, 0.9)), 6)
    for v in validation:
        for row in v["frames"]:
            row[5] = radius
    metrics = {str(gate): evaluate(validation, gate) for gate in GATES}

    def key(g):
        v = metrics[g]
        return (
            (1, v["coverage"], -v["false_fraction"], float(g))
            if v["meets_spatial_limits"]
            else (0, -v["false_fraction"], v["coverage"], float(g))
        )

    gate = float(max(metrics, key=key))
    return gate, radius, metrics


def pilot(destination):
    destination.mkdir(exist_ok=True, parents=True)
    weights = destination / WEIGHTS.name
    config = destination / CONFIG.name
    if weights.exists() or config.exists():
        raise ValueError("choose an empty training destination")
    net, stats = fit()
    gate, radius, metrics = score_pilot(net)
    np.savez_compressed(weights, **{k: v.detach().numpy() for k, v in net.state_dict().items()})
    receipt = dict(
        fit_session=1001,
        validation_session=1002,
        protocol=protocol_id(),
        seed=SEED,
        architecture_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        radius_m=radius,
        validation_scores=metrics,
        threshold=gate,
        **stats,
    )
    payload = json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False)
    with config.open("x") as out:
        out.write(payload + "\n")
    print("Selected threshold", gate)


def load_network(path):
    net = TemporalCNN()
    with np.load(path, allow_pickle=False) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return net.eval()


def load_frozen():
    frozen()
    cfg = json.loads(CONFIG.read_text())
    if (
        cfg["weights_sha256"] != hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
        or cfg["protocol"] != protocol_id()
        or cfg["architecture_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ):
        raise ValueError("frozen network or code changed")
    return load_network(WEIGHTS), cfg


def validate():
    net, cfg = load_frozen()
    gate, radius, metrics = score_pilot(net)
    if (gate, radius) != (cfg["threshold"], cfg["radius_m"]):
        raise ValueError("pilot decision did not reproduce")
    for key, m in metrics.items():
        for count in ("localizations", "empty", "present", "false", "retained"):
            if m[count] != cfg["validation_scores"][key][count]:
                raise ValueError(f"validation counts differ for {key}, {count}")
    print("Pilot validation matched. Cut", gate, "radius", radius)


def test_runs(directory):
    net, cfg = load_frozen()
    directory.mkdir(exist_ok=True, parents=True)
    for trial in trials("test"):
        path = directory / (trial.key + "-cnn.json.gz")
        if not path.exists():
            run = predict(net, trial)
            run.update(
                threshold=cfg["threshold"], protocol=cfg["protocol"], weights=cfg["weights_sha256"]
            )
            for r in run["frames"]:
                if r[6] < cfg["threshold"]:
                    r[1] = "absent" if r[6] < 0.2 else "insufficient"
                    r[3] = r[4] = None
                else:
                    r[5] = cfg["radius_m"]
            write_result(path, run)
        result = read_result(path)
        if result["trial"] != asdict(trial) or result["weights"] != cfg["weights_sha256"]:
            raise ValueError("stale neural result")
        print(trial.key, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "validate", "test"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    if args.stage == "pilot":
        pilot(args.out or Path("work/learned"))
    elif args.stage == "validate":
        validate()
    else:
        test_runs(args.out or Path("work/trials"))
