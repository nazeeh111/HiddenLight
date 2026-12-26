# One indoor bench

This is a proposed survey and independent measurement procedure. No kit or prior local acquisition was available. Coordinates, timing assumptions and tolerances are targets for commissioning.

## What to bring

- Use a [P-NUCLEO-53L8A1](https://www.st.com/en/evaluation-tools/p-nucleo-53l8a1.html) with F401RE and the histogram-capable [VL53L8CH](https://www.st.com/en/imaging-and-photonics-solutions/vl53l8ch.html) configuration, the data USB cable, a rigid clamp and a laptop. Verify the exact shield and firmware. A depth-only stream cannot substitute for CNH. No smartphone raw access is assumed.
- Bring a matte wall, a freestanding opaque screen, tape, a square, surveyed fiducials, a retroreflective card on a cart and at least one lower-reflectance object.
- Log position from a surveyed two-axis encoder or independent calibrated overhead fiducial system. Log presence from a separate gate or contact switch that detects the object rather than the carriage. Use a common pulse source recorded by the reference logger and the host. No webcam or human subject is required.

Use only unmodified manufacturer optics under the vendor's operating instructions. Confirm authorization for the whole hidden area. Mark off the test space, use inert objects and keep bystanders out. Never interpret a silent sensor as permission to enter a hazardous area.

## Survey

Top view, in metres. The relay plane is Z = 0. The origin is the normal projection of the sensor. Positive X runs to the right. The object centre stays at sensor height (Y = 0).

![Proposed indoor survey with the indirect relay path, blocked direct ray, entry and stop coordinates and independent reference channels](bench.svg)

The [straight-ray check](../results/sightlines.json) finds the direct segment blocked at every grid centre with at least four nominal relay spots visible. The smallest margin along the screen is only 47 mm. Verify the full object and its supports. A large object, finite beam footprint or a survey error can invalidate that clearance. Run `python -m experiments.sightlines` to repeat the geometric calculation, including all programmed positive one-view samples and the two-visit patch locations. This calculation assumes the screen covers the full relevant height.

Set a normal wall distance of 0.78 m. Extend the screen from (0.27, 0.54) to (0.27, 1.25) and beyond the height of the optics and cart. Survey the grid X = 0.42–1.02, Z = 0.48–1.08. Start with a straight traverse from (0.50, 0.87) to (0.84, 0.69), hold for at least 30 s, withdraw and repeat in reverse. Confirm that the direct segment from sensor to every test mark intersects the screen, while some wall-to-mark paths remain open. Verify by sight along a string before acquisition. Reject a run if the target or carrier peeks around an edge.

Record actual survey values in a local copy of [survey.json](survey.json). The forward model assumes perpendicular mounting and approximate 45° square field of view. It projects the 4 × 4 zone centres onto the plane with column 0 at positive X. Check direction with an asymmetric visible test card. If the map is flipped, correct registration and repeat the survey. Confirm per-zone delay with two measured ranges before treating the nominal 250 ps spacing as metrology. Use 0.03747 m of one-way range per nominal round-trip bin. Never infer bin timing from the rate of arriving serial lines.

## Exercise the host driver without a board

On a POSIX host with the sensor extra installed, run `python -m experiments.virtual_uart --out work/virtual-uart.json` from the checkout. Compare with [the expected result](../results/virtual-uart.json). This opens a fresh terminal pair, sends the real configuration bytes through pySerial and decodes four bursts of eight simulated frames. It checks a stale boot acknowledgement and a signed test value. The virtual terminal uses a conventional port setting because custom USB speed controls need hardware. No baud rate, USB throughput or sensor access is established.

## Commission and record

1. Use the pinned [upstream setup](https://github.com/sidsoma/consumer-nlos/blob/15314de422a765a2d1b72ea7037dfafb2f908d7c/README.md). Preserve current firmware and settings first. The project does not flash hardware. Use an isolated USB setup with only the intended ST board enabled.
2. Install the optional driver and inspect candidates.

```sh
python -m pip install '.[sensor]'
hiddenlight devices
```

3. Replace DEVICE with the confirmed serial device. A successful probe requires the requested 16-zone resolution echo followed by its configuration acknowledgement, at least four complete frames, 16 unique ordered rows, 48 bins per row, and variation within and across frames in every zone. Check the observed and requested rate separately. Inspect the wall trace before saving a new calibration.

```sh
hiddenlight probe --port DEVICE --profile docs/survey.json --out captures/diagnostic.hlz
hiddenlight inspect captures/diagnostic.hlz
hiddenlight serve --port DEVICE --session room01 --profile docs/survey.json
```

The optional `--out` keeps the signed burst for inspection, even if the subsequent flatness check fails. Compare the printed content identity, negative bin count, per-zone span, completeness and observed rate with the readback. Retain the operator's independent record of board model, firmware revision and setup privately. This snapshot cannot be used as a calibration. An acknowledgement alone cannot verify requested settings, sensor identity or the mapping from bins to range. Section 8 of [the data sheet](https://www.st.com/resource/en/datasheet/vl53l8ch.pdf) describes compact normalized histograms, including ambient subtraction. The **Signed CNH** view shows the original numbers received from the firmware before subtracting our empty reference. [ST's technical note TN1527, page 2](https://www.st.com/resource/en/technical_note/tn1527-frequently-asked-questions-on-compact-and-normalized-histograms-cnh--stmicroelectronics.pdf#page=2) explains that the VL53L8CH exposes normalized return rates with ambient subtraction. Native photon histograms and individual arrival times are unavailable through this interface.

The [pinned firmware](https://github.com/sidsoma/consumer-nlos/blob/15314de422a765a2d1b72ea7037dfafb2f908d7c/firmware/vl53l8ch/Core/Src/app.c) starts with a 64-zone profile. The host skips an acknowledgement for that profile, checks the 16-zone echo and stops if the board reconfigures during a burst. The firmware prints signed bin values after scaling and integer conversion. Preserve that stream. Inferring photon counts from its scale would require independent characterization.

4. Use **Guided capture**, or use the CLI below. Leave the wall visible, remove the target for the independent empty reference, then start the synchronized reference log and acquire the scene. With 50 frames per reference, the second snapshot below starts at slot 50. Follow the exact filenames printed on your machine.

```sh
hiddenlight calibrate --port DEVICE --session room01 --profile docs/survey.json --slots 50
hiddenlight capture --port DEVICE --session room01 --previous captures/room01-00050-empty.hlz --slots 1500 --live
hiddenlight inspect captures/room01-00100-track.hlz
hiddenlight export captures/room01-00100-track.hlz room01-local.zip
```

The firmware protocol sends 13 little-endian 16-bit settings at 2,250,000 baud. Each D marker precedes 16 rows of zone index, ambient, distance in mm and signed CNH × 1000. Each bin is a scaled, normalized return rate. The firmware does not echo every setting or include an exposure timestamp, sequence number or saturation flag. Validate the response, shift of the wall peak between windows and consistency of physical distances. Real optical saturation needs independent diagnostics. The numerical ceiling check is insufficient on its own. A USB identifier only identifies a possible host board.

The acquisition request uses 25 Hz, 48 bins, a wall window starting at 1, a scene and reference window starting at 12 and continuous mode. The 10 ms integration field is a request, not a measured exposure. The demo deliberately uses a different start bin from the upstream live demo to keep the direct peak visible as a motion check. Reacquire both references after a changed profile or rig. Monotonic times are local to one host boot. On interruption inspect the last snapshot before retrying. Output files are exclusive. Start a new session for an incomplete or uncertain calibration. If a cable error or keyboard interruption occurs after receiving samples, the guided interface verifies a separate `.incomplete.hlz` prefix. It never treats a partial stage as a new calibration. A power failure or hard process kill can still lose an in-progress stage.

A detected mount shift during guided tracking stops acquisition at the first invalidating sample. The new `.remount.hlz` file includes that slot. The CLI exits with code 2. Review that file, restore and verify the original survey and resume **that file** with both wall and empty references. For a changed survey, start a new session instead. The low-level serial reader only decodes the wire. Use `Instrument.take` for this stop and recovery behavior.

## Independent labels

Survey at least nine points using a ruler or second independent check. Fit the transform into the wall frame on a subset, report residuals on the remainder and preserve the survey separately. Log a shared pulse before, during and after the scene. Record USB delay and its variability with a known switched return. Do not estimate time alignment by maximizing agreement with predictions.

Provide a private CSV with header `time_ns,present,x_m,z_m,sigma_m`. Use the reference clock, measured values in metres, and the independently assessed position uncertainty. Write `1` and coordinates for confirmed presence, `0` with all three numerical fields empty for confirmed absence, or `?` with blank fields for unresolved states. Log near or above the frame rate. The JSON sync sidecar needs the exact `session`, `profile`, `source` and `content_sha256` from inspect, distinct `position_source` and `presence_source` descriptions, `independent` set to true and `anchors` containing at least three increasing pairs of reference and host monotonic nanoseconds bracketing the scene. This attestation cannot prove independence.

```sh
hiddenlight assess captures/room01-00100-track.hlz reference.csv sync.json --tolerance-ms 12
```

The join fits an affine clock map and rejects excessive drift or residuals. It first maximizes the number of ordered one-to-one matches, then minimizes their total absolute time difference. Only pairs shared by every optimal alignment receive a match. Equally good alternatives count toward `ambiguous_matches` and remain unknown, even when their labels agree. No reference can be reused. Unmatched slots are unknown and abstention counts as a miss for confirmed positives. Inspect timing bias and the unknown fraction alongside coverage. This single-session check does not qualify the instrument.

## Collection plan

Randomize empty and occupied takes under a lamp ramp, a step, a moving reflector and local multipath. Include motion, a prolonged hold, exit, return, a deliberate remount, clipped or obstructed returns and a controlled transport interruption. Record signal loss without treating a missing frame as absence. Log both operator time and sample time. Capture separate empty references for each acquisition and any remount. Hold out complete rooms, objects and visits, freeze thresholds on pilot data only, then score unopened sessions. For a sensing change, acquire the proposed settings and a paired control in randomized order. A crop, warp or scaled histogram cannot stand in for a new exposure.

Keep raw recordings, sidecars and personal or identifying details out of Git. Publish only authorized de-identified material with a license and a complete provenance statement.

## Exercise the reference join without hardware

```sh
hiddenlight assess stop examples/bench/stop-reference.csv examples/bench/stop-sync.json
hiddenlight assess empty examples/bench/empty-reference.csv examples/bench/empty-sync.json
python -m experiments.virtual_bench work/new-reference
```

These sample files are simulated. They use a separately clocked virtual encoder with 5 mm noise, an independent gate with unresolved observations, a 72 ppm clock mismatch, pulse jitter and deliberate missing readings. The encoder and gate sample the simulator's latent scene, never the estimates. The session, settings and exact recording digest must all match. Sensor-file authenticity and physical independence require an external check.

## Why check the timing window first?

The upstream live configuration starts the tracking window at bin 30. The example survey in this repository starts at 12 because the tracker needs both the direct wall return and late energy in each tracking frame. The [paired sweep](../results/windows.json) drew fresh histograms for each requested start while holding the simulated scenes fixed. Each setting used eight new stop and empty pairs with the same level changes. Fit failures count as missed localizations.

| Start bin | Failed fits / 16 | Localized / 1,608 | Stationary / 832 | False / 2,264 |
|---:|---:|---:|---:|---:|
| 8 | 0 | 1,328 | 822 | 0 |
| 12 | 0 | 1,335 | 823 | 0 |
| 16 | 0 | 1,373 | 829 | 1 |
| 30 | 16 | 0 | 0 | 0 |

The late window missed the required direct peak for this simulated geometry. That row has no usable calibration. Keep the reference cost visible. Each row spends 384 wall slots and 384 empty slots, or 30.72 seconds in total on the simulated clock. The original upstream algorithm can use a separate wall calibration. These numbers do not score its hardware. Confirm both peaks on the actual kit and recollect for every window change.

## Missing labels and reference uncertainty

The `assess` command reports known labels and the number of missing or ambiguous labels separately. Its `sensitivity` fields describe what those unknown labels could change.

- `unknown_emissions` counts positions reported on slots without a known label.
- `coverage_over_unknown_labels` gives the lowest and highest possible localization coverage when each unknown can be absent or present at an unspecified position. The lower endpoint treats every unknown as a positive miss. The upper endpoint treats only unknowns with an emitted position as positive hits.
- `false_fraction_over_unknown_labels` assigns unknowns with no position to the empty class for the lower endpoint and those with positions to the empty class for the upper endpoint.
- `known_coverage_one_sigma_disk` perturbs each known target location inside a disk of radius `sigma_m`. A hit survives throughout the disk if error plus radius is at most 15 cm. A hit somewhere inside it requires error minus radius at most 15 cm. This is a sensitivity check. It has no specified statistical coverage.

The bounds are marginal and may require different completions of the missing observations. Each conditions on the relevant denominator being nonzero. A null value means no such denominator is possible. A missing reference cannot establish a correct detection or an empty-room error on its own.
