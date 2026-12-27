# HiddenLight

An open-source, local instrument for studying when a consumer LiDAR can keep track of a stopped object around a corner. Step through a recording to see the return times, wall geometry, calibration and tracking decision for the same frame.

**[Download the offline viewer](https://raw.githubusercontent.com/nazeeh111/HiddenLight/v0.1.0/downloads/HiddenLight-viewer.zip)** · [One-minute recording pair](https://raw.githubusercontent.com/nazeeh111/HiddenLight/v0.1.0/downloads/HiddenLight-minute.zip) · [Paper](paper/main.pdf) · [LaTeX source](paper/) · [Kit guide](docs/kit.md)

Extract the ZIP and open `HiddenLight.html` in a browser. Its ten examples, comparison plots, calibration rehearsal and exports run locally without installation. The examples are **simulated**. For a separate replay of published measurements, see [consumer-nlos](docs/use.md#published-replay). We have no new physical recordings.

![Two simulated recordings at frame 150. The instrument retains a stopped target after a light change, while the matched empty control has no position.](docs/replay.png)

## When does a stopped target stay visible?

The tracker needs an observed entry and continuing evidence for the same location. Requiring each new frame to support a previously selected location can reject changing clutter. It can also interrupt a valid track, especially when the signal is weak.

| Simulation | What happened |
|---|---|
| [Short stops](docs/protocol.md) | The default localized 4,144 of 4,160 first-stop frames within 15 cm. It reported 19 false positions in 11,320 empty frames, all after exit. None occurred in the 40 wholly empty recordings. |
| [A minute under changing light](docs/episodes.md) | In 300 empty takes, the default raised at least one false track in 283. Sequential confirmation raised none. At full strength it localized 87.5% of stopped frames. Only 2 of 30 one-minute holds were uninterrupted. |
| [Diffuse surfaces](docs/transport.md) | The default retained 81.6% of stopped frames under retracing reflection and 1.5% with diffuse returns at the same full-clock incident strength. A [two-path filter](docs/families.md) recovered many positions but exceeded the false-report and latency limits. |
| [Persistent interference](docs/renewal.md) | Clearing the room and renewing the empty reference increased stationary coverage from 27.7% to 85.2%. False positions fell from 4,757 to 3 in 7,424 negative frames. This starts a new session. |
| [Interference during a stop](docs/pulses.md) | Checking whether the target itself explains the change raised localization from 67.0% to 83.8% over 2,880 post-change frames. The simpler checked level had fewer false positions. None of these methods met the time limit. |

A frame counts as localized only within 15 cm. A missing or withheld position counts as a miss when the target is present. On the first benchmark no Python method met all limits. On the [separate compiled replay](docs/protocol.md#recorded-implementation-and-clock-results), the checked grid had 91.6% timely coverage and 100 false positions. The default had 81.1% and 19. Both passed the pooled limits. Simulating a queue at 25 Hz pushed both past the latency limit. Host timings exclude capture and display.

**Can the same setting pass both checks?** Require 90% of the first stop within 15 cm and zero false positions, including after exit. In [the 40 paired short tests](docs/joint.md), the default passed 32 and the checked grid passed 3. With localized interference the default passed just 1 of 8. Adding the 40 ms deadline and queue reduced joint successes on the compiled replay to 11 and 0 overall.

The zero in 300 applies to one simulated family. Under independent takes, the one-sided 95% upper bound is 0.994% per empty take. Different backgrounds, real sensors and post-exit errors fall outside that bound. If an empty scene can reproduce the entire target response, no tracker can resolve the ambiguity from those observations alone.

## Try the instrument

Choose **Stop and return**. At frame 150, select **Compare empty scene** and then **Swap recordings**. Try **False track after exit** at 218 and **Compare rules** to see the stricter rule withhold the position. In **Results → One-minute pairs**, adjust the required hold coverage. At 90%, 18 of 30 full-strength pairs met the requirement with zero positions in the matched empty control. At 65% signal strength only 3 pairs did.

Use Python 3.11 or later for the instrument, custom recordings and guided capture. Install the [Python wheel](https://raw.githubusercontent.com/nazeeh111/HiddenLight/v0.1.0/downloads/hiddenlight-0.1.0-py3-none-any.whl) or run the following from a checkout.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
hiddenlight replay stop
hiddenlight replay empty
hiddenlight serve
```

Open [the local instrument](http://127.0.0.1:8765/). The default server opens no device. Run `hiddenlight standalone replay.html` to rebuild the sensor-free viewer.

```python
from hiddenlight import analyze, demo, reconstruct

recording = demo("stop")
run = analyze(recording, method="predictive")
print(run.observations[150])
run.export("scene.zip")
print(reconstruct(recording, 124, 172).summary())  # offline interval only
```

## Read the decision

- **Tracking** means that the current measurement supports a position under the selected model. A 90% model radius needs independent coverage checks before use as an error bound.
- **Absent** follows sustained quiet at the fitted sensitivity. A dark object can still be missed.
- **Lost** means an established track has lost support. The instrument clears the coordinates.
- **Insufficient evidence** means the measurement cannot settle the question. Check the suggested next observation or calibration step.

A different observation can help. Try `hiddenlight challenge target`, `hiddenlight challenge echo` and `hiddenlight challenge twin`. A second position can rule out a sensor-fixed echo in the first pair. The room-fixed twin produces the same recordings as the target at both stations. See [the two-visit experiments](docs/second-view.md). Offline reconstructions use an interval of frames and never change causal output.

## Evidence and reproduction

| What you need | Where to start |
|---|---|
| Local app, CLI, streaming Python, file format, calibration history and exports | [Recording guide](docs/use.md) |
| VL53L8CH assembly, survey, commissioning and independent position and presence measurements | [Indoor collection procedure](docs/kit.md) · [Example survey](docs/survey.json) |
| Algorithms, held-out rooms and objects, calibration and background comparisons | [Study protocol](docs/protocol.md) · [Reference renewal](docs/renewal.md) · [Interference onset](docs/pulses.md) |
| Rerun simulations, validate raw inputs, inspect failures or build the article | [Reproduction guide](docs/reproduction.md) · [Results](results/) · [Archive verification](scripts/verify_results.py) |
| Published research replay | [Cornar](https://cornar.media.mit.edu/) · [Pinned upstream code](https://github.com/sidsoma/consumer-nlos/tree/15314de422a765a2d1b72ea7037dfafb2f908d7c) · [Numerical receipt](results/upstream.json) |
| Files and reuse | [Release](https://github.com/nazeeh111/HiddenLight/releases/tag/v0.1.0) · [Downloads](downloads/) · [Checksums](downloads/SHA256SUMS) · [MIT license](LICENSE) · [Third-party notices](NOTICE.md) |

The published replay uses the authors’ processed histograms. The supplied estimates have no independent position and presence annotations for scoring retention. Those recordings and vendor firmware stay upstream.

The hardware adapter preserves the signed values emitted by the specified firmware. [ST documents](https://www.st.com/resource/en/technical_note/tn1527-frequently-asked-questions-on-compact-and-normalized-histograms-cnh--stmicroelectronics.pdf#page=2) compact normalized histograms with ambient subtraction. Native photon histograms are unavailable through this interface. The signed parser and serial exchange were tested on [synthetic data](results/virtual-uart.json). **Physical access, optical timing, indoor geometry and device performance remain unverified.** Use a matching recording or acquire new data after any change to the optics, settings or pose.

Use the instrument with permission in a controlled scene with test objects. Do not rely on it for collision avoidance, occupancy assurance or safety decisions. Recordings stay local by default. Please report [reproducible issues](https://github.com/nazeeh111/HiddenLight/issues) with synthetic examples in place of private recordings.
