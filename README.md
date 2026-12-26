# HiddenLight

**Can a sensor keep a stopped object in view around a corner without drawing it into an empty room?**

HiddenLight is a local time-of-flight instrument for inspecting that question one histogram at a time. Play a recording, scrub to a background change and inspect the wall geometry, timing bins, calibration and decision together. A missing position stays missing.

The ten replay examples and the two-view experiment are **simulated**. The separate [consumer-nlos](https://github.com/sidsoma/consumer-nlos/tree/15314de422a765a2d1b72ea7037dfafb2f908d7c) replay uses published, preprocessed measurements. No new physical measurements were made. Live acquisition, optical timing and tracking performance on a real kit remain unverified.

![Frame 150 from the two simulated recordings. The top timeline retains the stopped object through a level change. The lower timeline withholds positions in the empty control.](docs/replay.png)

## Try it without a sensor

Use Python 3.11 or later. From a checkout, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
hiddenlight replay stop
hiddenlight replay empty
hiddenlight serve
```

Open [the local instrument](http://127.0.0.1:8765/). The default server does not open a serial port. For a portable demonstration, run `hiddenlight standalone replay.html` and open the resulting file locally. Its ten recordings, fonts, plots, preset offline intervals and downloads are self-contained.

| Recording | What to inspect |
|---|---|
| `stop` | Entry at frame 60, stop at 94, background step at 122, exit at 212 and return at 241 |
| `empty` | Same programmed changes, no target. Check every position field. |
| `post-exit` | The object has left. Inspect the two false positions at 218 and 229. |
| `column-empty` | Same localized change without an earlier entry |
| `faults` | Gaps, clipped returns, a moved mount and a new calibration |
| `ambiguous` | A static excess without a witnessed entry. Compare causal abstention with the offline peak. |
| `panel-211` and `control-211` | Compare the two-path filter with the default tracker on a simulated diffuse surface and an empty room. |
| `panel-212` and `control-212` | The second filter returns 74 positions during the stop. Five are within 15 cm. See the false position in the empty control at 196. |

**Compare rules** adds the stricter sequential decision in the lower strip. Choose **Next withheld position** to see a disagreement. On the post-exit take, confirmation suppresses both false positions and delays recovery after the return. The two localized-change recordings were selected from the test set to show this failure. The four optical recordings are also test examples selected after scoring. The other four demonstrations are outside evaluation.

Select **Compare empty scene** to align the two traces at the same bin. The upper strip follows the selected recording. The dashed amber line and lower strip show its matched comparison. **Swap recordings** preserves the frame and zone. Switch between raw values and residuals. Select a zone in the heatmap to follow the corresponding wall spot. The 90% radius describes conditional model spread. It needs independent coverage checks before it can be interpreted as an error bound.

```python
from hiddenlight import analyze, demo, reconstruct

recording = demo("stop")
run = analyze(recording)
print(run.observations[150])
print(reconstruct(recording, 124, 172).summary())  # offline only
run.export("scene.zip")
```

## Try to fool the instrument

`hiddenlight challenge target` and `hiddenlight challenge echo` start with the same measurements. A second, independently drawn burst from a position 16 cm away distinguishes these two examples. Now run `hiddenlight challenge twin`. The background produces precisely the same return as the target at both positions. Even a very small null rank p-value cannot establish object identity.

Use **Second view** in the app or inspect the [experimental design](docs/second-view.md). The conditional test is for the specified simulated alternatives only. For the clock and label pipeline, try the [virtual bench](docs/kit.md#exercise-the-reference-join-without-hardware).

## What a decision means

- **Tracking** requires a coherent entry, current delay evidence and support after removing any one sensor column.
- **Absent** means sustained quiet under the fitted sensitivity model. A dark or weak object can still be missed.
- **Lost** means a track has just lost support. No extrapolated position is shown.
- **Insufficient** means the input does not settle the question. The next step might be another sample, an independent observation or a fresh calibration.

If clutter can reproduce the entire target history, both explanations give the same observations. Any tracker that retains one will also retain the other. The [experiment protocol](docs/protocol.md) includes matched counterexamples and the pilot decision rule.

## Workflows

- [Kit, survey and independent ground truth](docs/kit.md)
- [CLI, Python API, recording format and exports](docs/use.md)
- [Evaluation design and exact reproduction commands](docs/protocol.md)
- [Upstream numerical replay checks](results/upstream.json)
- [Sources and reuse](NOTICE.md)

Use the instrument with permission in a controlled scene with test objects. Do not rely on it for collision avoidance, occupancy assurance or safety decisions. Capture files stay local by default. Report reproducible failures in [issues](https://github.com/nazeeh111/HiddenLight/issues) with synthetic examples in place of private recordings.
