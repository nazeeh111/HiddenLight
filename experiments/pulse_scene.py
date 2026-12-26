"""Fresh optical acquisitions with an unannounced change and lamp-only controls."""

from __future__ import annotations

import numpy as np

from hiddenlight import Frame, Recording, Settings

from . import transport as sim

CONDITIONS = ("lamp", "early", "unlit", "both")


def event(block):
    """A typed record for the scorer. The readout never sees this or the seed."""
    rng = np.random.default_rng([719204, block])
    condition = CONDITIONS[(block // 2) % 4]
    early = condition == "early"
    return dict(
        condition=condition,
        onset=int(rng.integers(5, 11) if early else rng.integers(60, 92)),
        pulse=condition != "lamp",
        lamp=condition in ("lamp", "both"),
        column=int(rng.integers(0, 3)),
        ratio=float(rng.uniform(0.25, 0.75)),
        height=float(rng.uniform(16, 30)),
        width=float(rng.uniform(1.65, 2.55)),
        centre=float(rng.uniform(40, 53)),
    )


def lighting(info):
    j = np.arange(16)[:, None]
    k = np.arange(sim.BINS)[None, :]
    weights = np.zeros(4)
    c = info["column"]
    weights[c : c + 2] = [1, info["ratio"]]
    lamp = info["lamp"] * (20 + 4 * np.cos(0.7 * j))
    disturbance = (
        info["pulse"]
        * weights[j % 4]
        * info["height"]
        * np.exp(-0.5 * ((k - info["centre"]) / info["width"]) ** 2)
    )
    return lamp, disturbance


def draws(block):
    """One target path per geometry. New photons for every scene and readout."""
    r = sim.room(block)
    info = event(block)
    lamp, nuisance = lighting(info)
    relay = sim.Relay(r)
    base = relay.direct + r.background
    stop = relay.target(r.end)
    scale = r.total / np.sum(stop, axis=(1, 2))
    program = []
    for t in range(sim.END):
        xy = sim.position(r, t)
        raw = relay.target(xy) if sim.ENTRY <= t < sim.HOLD else stop if xy else (0, 0)
        program.append((0, *(x * k for x, k in zip(raw, scale, strict=True))))
    for j, channel in enumerate(sim.CHANNELS):
        settings = Settings(
            sensor="simulated",
            firmware="transport-" + channel,
            unit="signed synthetic bins",
            clip=32767,
        )

        def frame(k, phase, rng, signal=0, *, channel=channel, settings=settings):
            changed = k >= 48 + info["onset"]
            ambient = r.ambient + lamp * changed
            hist, aux = sim.readout(
                base + ambient + signal + nuisance * changed, ambient, channel, rng
            )
            mm = np.rint(relay.range_mm + rng.normal(0, 2.7, 16)).astype(np.int32)
            start = settings.wall_start if phase == "wall" else settings.start
            return Frame(k, k * settings.dt_ns, phase, hist[:, start : start + 48], mm, aux)

        ref_rng = np.random.default_rng([690712, block, j])
        reference = tuple(frame(k, "wall" if k < 24 else "empty", ref_rng) for k in range(48))
        for n, case in enumerate(sim.PANELS):
            rng = np.random.default_rng([218342, block, j, n])
            scene = tuple(
                frame(t + 48, "track", rng, signals[n]) for t, signals in enumerate(program)
            )
            rec = Recording(
                f"pulse-{block}-{j}-{n}",
                "simulation",
                settings,
                r.pose,
                reference + scene,
                origin="Unannounced optical change simulation",
            )
            yield channel, case, rec, list(sim.program(r, case))
