# Working with a recording

## Replay and export

```sh
hiddenlight inspect stop
hiddenlight replay stop --frames
hiddenlight replay faults --method particle
hiddenlight simulate stop captures-new.hlz --drift sweep --seed 812
hiddenlight export captures-new.hlz scene.zip
hiddenlight export empty decisions.csv
hiddenlight reconstruct stop 124 172 --out image.json
hiddenlight serve --file captures-new.hlz
```

All output paths must be new. The CLI accepts a recording path or one of the ten built-in examples. Use arrow keys to step, space to play, or choose a frame by number. For a matching pair, **Compare empty scene** overlays the other trace in amber and adds a second decision strip below the first. **Swap recordings** exchanges the roles. The app checks both clocks, profile, fit IDs and policy before comparing. Only the selected recording is exported. The timeline counts every slot including references, losses and gaps. The replay starts paused at an informative frame. Its full-history strip is a navigation aid, unavailable to the online filter.

**False track after exit** opens at frame 218. The simulated object left at frame 212. The decision passes all four column checks and is wrong. Swap to the matched **Local interference, empty** take and check the same bin without the earlier trajectory. This pair was selected from test session 2011 after scoring. The recordings demonstrate a failure already counted in the results.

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

A ZIP includes the recording, CSV and JSON Lines decisions, per-fit background, noise, delay origins and survey diagnostics, plus a manifest with SHA-256 checks. For an exact bundled simulation it also includes `simulated-reference.json`, matched by the full input digest after inference. The frame display compares the current position with this programmed truth. Raw HLZ recordings do not contain these labels. Altering a sample or the recording identity removes the match. A completed Python `Run` checks the binding of the settings, frames, fitted arrays, decisions and policy before export or assessment. It detects accidental recombination, without authenticating an operator. To replay an export, reopen the enclosed `recording.hlz`. CSV and JSON Lines alone contain no samples. All tracks and raw slots join on zero-based `seq` and `t_ns`. The interval for offline backprojection is inclusive. Its default column-minimum 25 × 25 map estimates one stationary position across the full interval and can have a strong peak even when the causal tracker abstains. It is excluded from causal metrics.

## Four optical recordings

Choose **Diffuse panel · 211** and inspect frame 150. The blue mark is the standard tracker, the green cross is the true centre and the gold diamond is the archived [two-path filter](families.md). The lower strip follows that alternative. A large error can persist even with a small reported radius. **Next error** advances to the next position more than 15 cm from the programmed centre or a false position in either readout. It wraps at the end and skips abstentions. The score tables count abstentions against coverage.

Try **Empty optics · 212** at frame 196. The standard tracker withholds a position. The other filter puts a location in a scene with no target. Toggle the overlay off, or compare the matched panel recording. Selecting **Compare rules** or the paired scene temporarily replaces the optical comparison. Neither changes the measurement. The four exact simulations include the alternate estimates in `optical-readout.json` in their ZIPs and in `run.optical_readout` in Python. These traces were computed separately and are never input to the default tracker.

## Streaming Python

```python
from hiddenlight import Tracker, demo

rec = demo("faults")
tracker = Tracker(rec.settings, rec.geometry)
for frame in rec.frames:
    result = tracker.update(frame)
    if result.state != "tracking":
        assert result.x_m is None
    print(result.seq, result.state, result.action)
print([fit.summary() for fit in tracker.history])
```

`Tracker.update` consumes one frame. Whole-recording helpers call it in order. To use an explicit empty reference fit, call `finish_calibration()` after the last empty frame. A new wall segment starts a new epoch. A configuration is immutable for one recording. Use `rec.require(settings, geometry)` or `hiddenlight replay file.hlz --require-profile survey.json` to refuse a mismatch. Replay can change the estimator. A new rate, timing window, integration setting, optics or sensor position requires matching samples or another acquisition.

## File contract

`hiddenlight/1` is gzip wrapping canonical UTF-8 JSON Lines followed by the 64-character SHA-256 of the line bytes, including their final newline. Serialization sorts keys, uses compact separators and disallows non-finite numbers. The digest detects corruption, not authenticity. The header names the source, clock, session, acquisition settings, geometry, profile and slot count. Each line holds a phase (`wall`, `empty`, `track`), sequence, timestamp, issue code and, for received samples, a 16 × 48 signed integer histogram plus 16 ranges in mm and ambient values. A missing slot has an explicit issue and no histogram. Device samples are signed compact normalized histogram values from the firmware. ST documents the [limits of histogram access](kit.md#commission-and-record). The app labels these samples **Signed CNH**, the unmodified simulations **Raw** and upstream data **Processed**. Streams are bounded to 10,000 slots and 80 MiB decompressed. Keep device IDs and personal details out of session names.

The simulated clock and monotonic host receive clock have different meanings. A host timestamp is neither UTC nor a device timestamp. Host timing gaps are inferred. Serial timing cannot prove how many sensor cycles were missed. A checksum cannot prove that a recording came from real hardware.

## Published replay

```sh
git clone https://github.com/sidsoma/consumer-nlos.git ../consumer-nlos
git -C ../consumer-nlos checkout --detach 15314de422a765a2d1b72ea7037dfafb2f908d7c
hiddenlight published ../consumer-nlos --export published-local.zip
hiddenlight serve --published ../consumer-nlos
```

Choose **Published tracking**. The importer checks the content digest of the 475 original files. It reads the published 16 × 128 cropped histograms, per-frame relay samples and recorded particle clouds. It plots the particle mean and empirical 90% spread. The published inputs lack a recoverable raw window, original calibration history, independent presence labels and per-frame timestamps. Display playback uses the upstream visualization rate, 14 fps. The ZIP uses index order and null timestamps. This path is separate from running the upstream algorithm again. Do not publish local exports without rights to the original data.


## When another observation can help

```sh
hiddenlight challenge repeat
hiddenlight challenge target
hiddenlight challenge echo
hiddenlight challenge twin
```

Use **Second view** in the app to compare the independently generated return maps. All four examples start with identical simulated histogram evidence. The twin uses precisely the same second recording as the target. A small rank p-value rejects only the modeled sensor-fixed and plain-empty family. It is neither a probability that the object exists nor a guarantee against other clutter.

From the checkout, `hiddenlight challenge --first src/hiddenlight/examples/registered/first.hlz` plans the displacement. Append `--second src/hiddenlight/examples/registered/target.hlz` to test the new observation. The [registered protocol](second-view.md) rejects a reused first exposure, timing changes and mismatched geometry. The simulation-specific test will not run on a hardware capture.

## Optional sequential confirmation

Use `hiddenlight replay stop --method predictive --frames` or `analyze(rec, method="predictive")`. For direct streaming, construct `PredictiveTracker(rec.settings, rec.geometry)` from `hiddenlight`. This experimental readout keeps the original proposals. It may withhold positions while a point selected from previous frames accumulates support. The export includes the probe coordinates, minimum support and accumulated score. See the [tested assumptions](protocol.md#longer-replication-with-a-predictable-location). In the app, **Compare rules** runs both trackers on the same sequence. It draws the stricter rule in the lower strip. **Next withheld position** jumps to a disagreement. Open **False track after exit** and compare 218 and 229 with the re-entry at 242–245. The map and export retain the usual consensus rule. Use `hiddenlight export post-exit strict.zip --method predictive` to save the sequential decisions. Neither comparison control changes the sensing settings or fits a new background.

## Read the published comparisons

Choose **Results**, then a study. Switch between percentages and counts to see the denominators. For example, the short-stop view reports frames before entry, after exit and throughout empty controls in the false-position denominator. The long-hold comparison uses a different schedule. The finite-panel and two-path tables share a test set and report separate timing runs. Two further pairs of conditions test displaced interference and empty-reference renewal in fresh blocks. The latency column gives host wall time at the 95th percentile. A pass for a pooled run cannot establish a live rate.

For the timed compiled and optical studies, turn on **Include 25 Hz backlog**. The service clock starts when an individual update begins. The queue model also adds any time spent waiting for earlier frames, resetting at each new take. Its 95th percentile delay, on-time coverage and pass indicators update together. Settings, spatial decisions, errors and false reports stay fixed. This replay of service intervals omits USB and display time. In **Compiled timing**, compare 6,522 and 7,364 on-time hits before accounting for the queue with 5,824 and 6,495 after it.

For **Short stops**, **Compiled timing** and **Unannounced source**, switch **Score** from **Frames** to **All pairs**. The first three columns show how many settings still qualify as you require a good hold, an empty control with no positions, then a clean exit and pre-entry period. Try **Local interference** on the short course. The panel experiment also offers **All blocks**, requiring all four combinations of detector and panel to pass in each geometry. These are [secondary comparisons](joint.md). The defaults of the tracker never change when you change the score view.

In **Unannounced source**, select **Change timeline** under **Score** and choose **Correct source selected**. Drag the time slider to +3 and +35. The displayed choices use only previous frames. Switch to **Target localized** to see the current measurement’s contribution. A correct interference estimate alone cannot certify the target. The [time-aligned analysis](pulses.md#was-the-change-identified-in-time) also checks whether the first activation occurred after exit.

Choose **Inspect a false position** from the short-stop study to reopen the selected test example at slot 218. An uploaded file cannot affect the study results. To export the actual measurements and decisions, switch back to Replay.

## Inspect a decision

Expand **Why this decision?** below the timeline. It shows the current model weight, weakest leave-one-column-out check and active reference epoch when available. The weight is an internal score. A large value cannot prove the identity of a reflector. A missing score means the input did not reach that check.

In the stop example, frame 61 has a candidate without an established entry. Frame 150 passes all four column checks. In the fault recording, compare frames 108 (gap), 137 (clip), 181 (invalid calibration) and 274 (new epoch). **Test a simulated alternative** opens a separate, pre-recorded two-visit example. It never reinterprets the selected data as another acquisition.


## Long stops and empty alarms

Choose **Results → One-minute pairs**. Compare target strength at 100% and 65%. A success requires both a sufficient fraction of the stopped frames within 15 cm and no position anywhere in the matched empty control. The published criterion is 90%. Change the slider to see how often a stronger or weaker requirement holds. The slider only counts existing outputs. **Reset to 90%** restores the reported criterion.

Choose a block, then select a second on the plot or move the time slider with the arrow keys. The two upper rows show the motion and column rule on the occupied take and its matched empty recording. The two lower rows apply sequential confirmation to exactly the same samples. Each bar covers 25 frames. The readout gives the counts of hits, inaccurate locations and empty-scene positions for that second. The summary uses all 1,546 frames of each empty control. Comparisons with occupied takes use blocks 301–330. The alarm count and upper risk use all 300 controls. This section displays aggregated decisions from the [long simulation](episodes.md). Inspect the original timing histograms for a shorter demonstration in Replay.
