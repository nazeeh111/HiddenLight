"""Make the vector figures for the article from numerical inputs (no external art)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from hiddenlight import analyze, demo, reconstruct, simulate
from hiddenlight.parallax import WINDOW, _observation
from hiddenlight.recording import load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper"
BLUE = "#005b92"
RED = "#a63d1b"
TEAL = "#006960"
GRAY = "#5f6772"
GRID = "#dfe4eb"
INK = "#172331"
WARM = "#f7ead8"
COOL = "#dfecf5"
DIV = LinearSegmentedColormap.from_list("signed", [RED, "#edb07b", "#fafafa", "#77bad7", BLUE])
HEAT = LinearSegmentedColormap.from_list(
    "signal", ["#f3f6f9", "#b3dce5", "#3b98b7", "#0b4d76", "#112541"]
)
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.1,
        "axes.labelsize": 8,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#84909b",
        "axes.linewidth": 0.5,
        "axes.labelcolor": INK,
        "axes.titlesize": 8.3,
        "axes.titleweight": 700,
        "axes.titlepad": 6,
        "text.color": INK,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "mathtext.fontset": "dejavusans",
    }
)


def write(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT / (name + ".pdf"),
        metadata=dict(CreationDate=None, ModDate=None, Creator="Matplotlib", Author=""),
    )
    fig.savefig(OUT / (name + ".png"), dpi=176)
    plt.close(fig)
    print(name, flush=True)


def replay():
    a, b = [analyze(demo(k)) for k in ("stop", "empty")]
    rec = a.recording
    _, labels = simulate()
    x = np.array([t.x if t.present else np.nan for t in labels])
    est = np.array([t.x_m if t.x_m is not None else np.nan for t in a.observations])
    sec = (np.arange(len(labels)) - 48) / 25
    assert len(est) == len(x) == 290 and np.isfinite(est[94:198]).all()
    assert not any(o.x_m is not None for o in b.observations)
    fig = plt.figure(figsize=(6.45, 2.44))
    ax = fig.add_axes([0.067, 0.17, 0.301, 0.705])
    g = rec.geometry
    ax.set_xlim(-0.37, 1.12)
    ax.set_ylim(1.15, -0.10)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("X (m)", labelpad=1)
    ax.set_ylabel("Z (m)", labelpad=0)
    sensor = (0, g.wall_m)
    spot = (g.spots()[6, 0], 0)
    obj = (labels[150].x, labels[150].z)
    ax.plot([-0.31, 1.10], [0, 0], lw=2, color=INK, solid_capstyle="butt")
    ax.add_patch(
        Rectangle((g.x_min, g.z_min), g.x_max - g.x_min, g.z_max - g.z_min, facecolor=COOL)
    )
    ax.plot([g.screen_x] * 2, [g.screen_z, 1.15], lw=2.3, color=INK)
    ax.plot(
        [sensor[0], g.screen_x],
        [sensor[1], sensor[1] + (obj[1] - sensor[1]) * g.screen_x / obj[0]],
        color=RED,
        ls=":",
        lw=1.5,
    )
    ax.plot(*np.array([sensor, spot, obj]).T, color=BLUE, lw=1.15)
    ax.scatter(np.unique(g.spots()[:, 0]), np.zeros(4), color=BLUE, s=10, zorder=4)
    ax.plot(*sensor, marker="s", ms=4.7, color=INK)
    ax.text(-0.01, sensor[1] + 0.13, "sensor", ha="center", size=7.5)
    ax.text(0.30, 1.08, "screen", size=7.5)
    ax.text(0.65, 0.14, "relay wall", size=7.5)
    ax.plot(*obj, marker="o", ms=5, color=BLUE)
    ax.text(0.83, 0.85, "stop", ha="center", size=7.5)
    ax.set_title("(a)  Simulated geometry", loc="left")
    tr = fig.add_axes([0.475, 0.445, 0.502, 0.423])
    tr.axvspan(46 / 25, 150 / 25, color=COOL)
    tr.plot(sec, x, color=INK, lw=1.5, label="Reference")
    tr.plot(sec, est, color=BLUE, lw=0.95, label="Reported")
    tr.set_xlim(0, 241 / 25)
    tr.set_ylim(0.39, 1.075)
    tr.set_yticks([0.5, 0.7, 0.9])
    tr.set_ylabel("X (m)", labelpad=1)
    tr.set_title("(b)  Stop, two level changes, exit and return", loc="left")
    tr.tick_params(axis="x", labelbottom=False, length=0)
    tr.text(3.96, 1.01, "held", size=7, color=GRAY, ha="center")
    tr.legend(
        loc="lower right", fontsize=7, ncol=1, handlelength=1.1, columnspacing=0.9, borderpad=0.2
    )
    colors = {"tracking": BLUE, "absent": "#c2c8ce", "insufficient": "#db9a46", "lost": RED}
    bars = fig.add_axes([0.475, 0.225, 0.502, 0.166])
    for j, d in enumerate((b, a)):
        for i, u in enumerate(d.observations[48:]):
            bars.add_patch(
                Rectangle(
                    (i / 25, j + 0.08), 0.043, 0.73, facecolor=colors[u.state], edgecolor="none"
                )
            )
    for item in [tr, bars]:
        for k in (74, 137):
            item.axvline(k / 25, color=RED, ls="--", linewidth=0.85)
    bars.set_xlim(0, 241 / 25)
    bars.set_ylim(0, 2)
    bars.set_yticks([0.45, 1.45], ["Empty", "Object"])
    bars.tick_params(axis="y", length=0, pad=4)
    bars.spines["left"].set_visible(False)
    bars.set_xlabel("Scene time (s)", labelpad=2)
    write(fig, "replay")


def columns():
    report = json.loads((ROOT / "results/validation.json").read_text())
    fig = plt.figure(figsize=(6.45, 2.1))
    images = []
    for case in ("empty", "stop"):
        row = next(
            r
            for r in report["rows"]
            if r["room"] == 61 and r["case"] == case and r["drift"] == "local"
        )
        rec, _ = simulate(case, row["seed"], room=row["room"], obj=row["room"], drift=row["drift"])
        for kind in ("projected", "column-min"):
            result = reconstruct(rec, 124, 172, estimator=kind)
            assert np.isclose(result.peak_score, row[kind]["peak_score"])
            images.append((result, row["truth"]))
    vmax = max(max(r.peak_score for r, _ in images), 6)
    for i, (r, truth) in enumerate(images):
        ax = fig.add_axes([0.075 + 0.215 * i, 0.29, 0.182, 0.559])
        im = ax.imshow(
            r.image,
            extent=(0.4075, 1.0325, 1.0925, 0.4675),
            vmin=0,
            vmax=vmax,
            cmap=HEAT,
            interpolation="nearest",
        )
        ax.set_title(
            ("Empty" if i < 2 else "Object") + " / " + ("mean" if i % 2 == 0 else "min"),
            loc="center",
            fontsize=7.6,
        )
        ax.set_xticks([0.5, 0.75, 1.0], [".5", ".75", "1"])
        ax.set_yticks([0.5, 0.75, 1])
        if i == 0:
            ax.set_ylabel("Z (m)", labelpad=1)
        else:
            ax.tick_params(labelleft=False)
        if truth:
            ax.plot(
                *truth,
                marker="o",
                markeredgecolor="#f77728",
                markerfacecolor="none",
                ms=7.5,
                mew=1.1,
            )
        if r.estimate:
            ax.plot(*r.estimate, marker="+", color="white", mew=1.15, ms=7.5, clip_on=False)
        ax.set_xlabel(f"Peak {r.peak_score:.1f}", labelpad=1.5)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, cax=fig.add_axes([0.922, 0.29, 0.012, 0.559]))
    write(fig, "columns")


def shifts():
    scenes = ROOT / "src/hiddenlight/examples/registered"
    report = json.loads((ROOT / "results/paired.json").read_text())
    fig = plt.figure(figsize=(6.45, 2.86))
    for i, (file, title) in enumerate(
        [
            ("first", "A   Common first visit"),
            ("echo", "B   Device-fixed echo"),
            ("target", "B   Object or exact twin"),
        ]
    ):
        a = fig.add_axes([0.085, 0.697 - 0.277 * i, 0.383, 0.186])
        y = _observation(load(scenes / (file + ".hlz")))[0].reshape(16, -1)
        a.imshow(
            y,
            aspect="auto",
            vmin=-8,
            vmax=8,
            cmap=DIV,
            interpolation="nearest",
            extent=[WINDOW[0] - 0.5, WINDOW[-1] + 0.5, 15.5, -0.5],
        )
        a.set_yticks([0, 15])
        a.set_ylabel("Zone", fontsize=7, labelpad=0)
        a.set_title(title, loc="left", fontsize=7.9, pad=3)
        a.set_xticks([10, 16, 22, 28, 34])
        if i < 2:
            a.tick_params(labelbottom=False, length=0, axis="x")
        else:
            a.set_xlabel("Delay from wall peak (bins)", labelpad=1)
        for s in a.spines.values():
            s.set_visible(False)
    ax = fig.add_axes([0.612, 0.222, 0.36, 0.66])
    stress = report["echo_stress"]
    for name, x in [("device", 0), ("partial", 0.5), ("near", 0.85), ("world", 1.0)]:
        entry = stress[name]["emission"]
        y = 100 * entry["fraction"]
        lo, hi = 100 * np.array(entry["wilson_95"])
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], marker="o", ms=4, color=RED, capsize=2, lw=1.2)
        ax.annotate(
            str(entry["count"]),
            (x, y),
            xytext=(-5 if x > 0.7 else 6, 5 if x < 1 else -2),
            textcoords="offset points",
            size=7.3,
            ha="right" if x > 0.7 else "left",
        )
    ax.axhline(1, color=INK, ls="--", lw=0.8)
    ax.set_xlim(-0.065, 1.065)
    ax.set_ylim(-4, 84)
    ax.set_xticks([0, 0.5, 0.85, 1], ["0", "0.5", "0.85", "1"])
    ax.set_ylabel("False emissions (%)", labelpad=2)
    ax.set_xlabel("Echo displacement fraction", labelpad=4)
    ax.set_title("Empty controls, 400 episodes each", loc="left", fontsize=7.9, pad=4)
    ax.grid(axis="y", color=GRID, lw=0.6)
    write(fig, "shifts")


def long_holds():
    report = json.loads((ROOT / "results/endurance.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.17))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.82, bottom=0.34, wspace=0.21)
    methods = [
        ("consensus", "Motion + columns", BLUE, "o"),
        ("particle-check", "Particle + columns", TEAL, "s"),
        ("ema", "Adaptive mean", RED, "^"),
    ]
    for i, level in enumerate(["35", "65", "100"]):
        ax = axes[i]
        for m, name, color, mark in methods:
            a = report["methods"][m]["holds"]["hold-" + level]
            ax.plot(
                np.arange(5, 60, 10),
                100 * np.array(a["ten_second_hits"]) / a["ten_second_denominator"],
                marker=mark,
                ms=3.25,
                mfc="white",
                mec=color,
                label=name,
                lw=1.1,
                color=color,
            )
        ax.set_title(level + "% return", loc="left", fontsize=8)
        ax.set_ylim(-5, 105)
        ax.set_yticks([0, 50, 100])
        ax.set_xticks([5, 25, 45, 55])
        ax.grid(axis="y", color=GRID, lw=0.6)
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Localized (%)", labelpad=1)
    fig.text(
        0.535, 0.166, "Time since stop (s), midpoint of each 10 s block", ha="center", fontsize=8
    )
    fig.legend(
        [Line2D([], [], color=c, marker=s, mfc="white", lw=1.1, ms=3) for _, _, c, s in methods],
        [n for _, n, _, _ in methods],
        loc="lower center",
        ncol=3,
        fontsize=7.6,
        handlelength=1.5,
        borderaxespad=0.2,
    )
    write(fig, "holds")


def optical():
    from experiments import transport as sim

    r = sim.room(191)
    relay = sim.Relay(r)
    shapes = [x * r.total / x.sum() for x in relay.target(r.end)]
    fig, axes = plt.subplots(1, 3, figsize=(6.45, 1.73), gridspec_kw={"width_ratios": [1.28, 1, 1]})
    fig.subplots_adjust(left=0.070, right=0.991, top=0.81, bottom=0.233, wspace=0.31)
    k = np.arange(37, 60)
    ax = axes[0]
    ax.set_title("(a) Photon paths", loc="left")
    x, z = r.end
    ax.axhline(0, color=INK, lw=1.6)
    ax.plot([0.27, 0.27], [0.54, 1.22], color=INK, lw=3, solid_capstyle="butt")
    ax.scatter([0], [r.pose.wall_m], color=INK, s=19, marker="s", zorder=4)
    ax.scatter([x], [z], color=INK, s=19, zorder=4)
    ax.plot([0, 0.265, x], [r.pose.wall_m, 0, z], color=BLUE, lw=1.4)
    ax.plot([x, -0.21, 0], [z, 0, r.pose.wall_m], color=RED, lw=1.35, ls=(0, (3, 1.8)))
    ax.annotate("Panel", (x, z), xytext=(-17, -14), textcoords="offset points", fontsize=7.5)
    ax.annotate(
        "Sensor", (0, r.pose.wall_m), xytext=(-17, -14), textcoords="offset points", fontsize=7.5
    )
    ax.annotate("Screen", (0.27, 1.14), xytext=(6, 0), textcoords="offset points", fontsize=7.5)
    ax.set(
        xlim=(-0.3, 1.08),
        ylim=(1.25, -0.035),
        xlabel="X (m)",
        xticks=(0, 0.4, 0.8),
        yticks=(0, 0.6, 1.2),
    )
    ax.set_ylabel("Z (m)", labelpad=0)
    limit = max(x[:, k].max() for x in shapes)
    for i, (values, title) in enumerate(zip(shapes, ["(b) Retrace", "(c) Diffuse"], strict=True)):
        ax = axes[1 + i]
        ax.set_title(title, loc="left")
        ax.imshow(
            values[:, k],
            origin="upper",
            aspect="auto",
            extent=[36.5, 59.5, 15.5, -0.5],
            vmin=0,
            vmax=limit,
            cmap=HEAT,
            interpolation="nearest",
        )
        ax.set(xlabel="Delay bin", xticks=[38, 48, 58], yticks=[0, 5, 10, 15])
        if i == 0:
            ax.set_ylabel("Zone", labelpad=0)
    write(fig, "paths")


def pulse_example():
    """Lagged statistics on a fixed development example, including after selection."""
    from experiments.report import unpack

    data = unpack(ROOT / "results/pulse-pilot.jsonl.gz")
    (row,) = [
        d for d in data if (d["block"], d["channel"], d["case"]) == (903, "linear", "diffuse")
    ]
    assert row["event"]["onset"] == 83
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.44))
    fig.subplots_adjust(left=0.072, right=0.993, top=0.834, bottom=0.32, wspace=0.135)
    settings = [
        ("raw-contrast", "contrast-check", "(a) Change across windows", 85),
        ("raw-level", "level-check", "(b) Level above the empty fit", 129),
    ]
    high = max(max(z[1:]) for k, *_ in settings for z in row["pilot"][k])
    top = 10 * np.ceil((high + 1) / 10)
    for i, (ax, (field, key, title, when)) in enumerate(zip(axes, settings, strict=True)):
        trace = np.array(row["pilot"][field], float)
        first = row["data"][key]["selections"][-1][1] - 48
        assert first == when and trace[first, 1] >= max(7, trace[first, 2])
        assert not np.any(trace[:first, 1] >= np.maximum(7, trace[:first, 2]))
        x = np.arange(len(trace))
        ax.axvspan(52, 128, color=COOL, alpha=0.65, zorder=0)
        ax.axvline(83, c=GRAY, ls=":", lw=1.0, zorder=1)
        ax.axhline(7, c=INK, ls="--", lw=0.65)
        ax.plot(x, trace[:, 2], c=BLUE, lw=1.0)
        ax.plot(x, trace[:, 1], c=RED, lw=1.05)
        ax.plot(first, trace[first, 1], "o", ms=5.6, mec=RED, mfc="white", mew=1.25, zorder=8)
        ax.annotate(
            f"Select {first}",
            xy=(first, trace[first, 1]),
            xytext=(first - (26 if i == 0 else 13), top * 0.79),
            ha="center",
            va="top",
            fontsize=7.6,
            color=INK,
            arrowprops=dict(arrowstyle="->", color=INK, lw=0.75, shrinkB=4),
        )
        ax.set(
            xlim=(0, 151),
            ylim=(-1, top),
            xticks=[16, 52, 83, 128],
            xticklabels=["16\nEntry", "52\nStop", "83\nSource", "128\nExit"],
        )
        ax.set_title(title, loc="left")
        ax.grid(axis="y", c=GRID, lw=0.5)
        if not i:
            ax.set_ylabel("Maximum score")
        else:
            ax.tick_params(labelleft=False)
    fig.legend(
        [
            Line2D([], [], c=BLUE, lw=1.2),
            Line2D([], [], c=RED, lw=1.2),
            Line2D([], [], c=INK, lw=0.75, ls="--"),
        ],
        ["Panel", "Interference", "Threshold"],
        loc="lower center",
        ncol=3,
        fontsize=8,
        borderaxespad=0.18,
        handlelength=1.65,
    )
    write(fig, "selection")


def onset():
    """Align every change by the scheduled exposure. This is a retrospective plot."""
    profiles = json.loads((ROOT / "results/onset.json").read_bytes())["test"]["profiles"]
    fig = plt.figure(figsize=(6.45, 3.25))
    axes = fig.subplots(2, 2, sharex=True)
    fig.subplots_adjust(left=0.082, right=0.981, top=0.926, bottom=0.209, hspace=0.39, wspace=0.238)
    styles = [
        ("fixed", "Fixed", GRAY, (0, (1.3, 1.5))),
        ("contrast", "Contrast", RED, (0, (5, 2))),
        ("level-check", "Checked level", TEAL, (0, (4, 1.5, 1, 1.5))),
        ("contrast-check", "Checked contrast", BLUE, "-"),
    ]
    values = [
        ("identified", "a   Correct source, occupied takes"),
        ("hits", "b   Target within 15 cm"),
        ("false", "c   Position in an empty control"),
        ("queued", "d   Target within 15 cm and 40 ms"),
    ]
    x = np.arange(-8, 36)
    for ax, (field, title) in zip(axes.flat, values, strict=True):
        ax.set_title(title, loc="left")
        ax.set_xlim(-8, 35)
        ax.set_xticks([-8, 0, 8, 16, 24, 35])
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.grid(axis="y", color=GRID, lw=0.55)
        ax.axvspan(-8, 0, color="#f1f3f6", lw=0)
        ax.axvline(0, lw=0.8, color=INK)
        for k, _, color, style in styles:
            a = profiles[k]["aligned"]
            v = a[field]
            if v is None:
                continue
            scale = 100 / (a["empty"] if field == "false" else a["present"])
            ax.plot(
                x,
                np.asarray(v, dtype=float) * scale,
                color=color,
                lw=1.1 if k == "contrast-check" else 0.92,
                ls=style,
            )
    fig.text(
        0.53, 0.096, "Frame relative to the first affected observation", ha="center", fontsize=8
    )
    fig.legend(
        handles=[Line2D([0], [0], lw=1.25, label=n, color=c, ls=st) for _, n, c, st in styles],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.52, -0.005),
        columnspacing=1.6,
        handlelength=2.45,
        fontsize=7.5,
    )
    write(fig, "onset")


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "work/figures")
    charts = {
        "replay": replay,
        "columns": columns,
        "shifts": shifts,
        "holds": long_holds,
        "paths": optical,
        "selection": pulse_example,
        "onset": onset,
    }
    p.add_argument("--only", choices=list(charts), nargs="+", default=list(charts))
    args = p.parse_args()
    OUT = args.out
    for name in args.only:
        charts[name]()


if __name__ == "__main__":
    main()
