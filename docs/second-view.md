# Does another view resolve the ambiguity?

This simulation deliberately changes a sensing action. Every option draws new wall, empty and scene exposures. No histogram from the first pose is shifted or reused as the second. This file records the design before held-out evaluation. No physical data or acquisition rate is inferred.

## Task

One stationary object is observed from a planar relay, or the scene is empty with either plain drift or a structured echo. Construct that echo to match the object exactly at the first view. In the primary null family the structured echo remains fixed in local sensor coordinates after a displacement. A room-fixed return is outside this family. Such a return can match the target for every action.

The independent finite-patch simulator uses nine surface points, a 14 mm horizontal and 9 mm vertical return-path displacement, path-length and angle-dependent attenuation, binary visibility, an asymmetric temporal response, zone gains and delays, offset illumination and localized late interference. These are modeling choices, not specifications or measured optical parameters. Poisson observations are a tractable count proxy. Each synthetic episode varies wall distance, position, height, size, tilt, response width, return strength, ambient level, drift and clutter. The inference model uses a single symmetric template at the surveyed height.

## Information and cost

Each visit has 12 wall frames, 12 designated empty frames and 8 scene frames. The reference is a separate acquisition with the target removed in the simulator. The second scene assumes reproducible placement or a pre-calibrated second station. In a physical trial, calibrate the stations before the challenge and charge those references and registration time. The 25 Hz simulation clock and 2 s separation of burst starts do not estimate physical switching time.

At visit A, align the return to the wall peak, remove the nuisance means and evaluate a 25 × 25 position grid. For each displacement of ±0.16 m, take the worst residual template norm across the nine strongest first-view locations after fitting a nonnegative multiple of the sensor-fixed prediction. Choose the larger of those two minima. Use no B data to make this choice. In all 199 calibration episodes the planner chose +0.16 m. A fixed offset may suffice in this geometry.

At B, collect the new samples and evaluate the change against the fixed echo. Profile a nonnegative gain for each map, compare the best joint powers and bound the signed square-root contrast by the two individual supports. Controls use the same frame budget. Compare both fixed displacements, a no-motion repeat, and confirmation without the sensor-fixed competing model. This two-burst statistic is separate from the causal tracker.

## Frozen decision

The calibration range is 810000–810198. Use an independent block for each nuisance draw. Per method take the larger of the plain-empty and sensor-fixed scores within each block. Use a strict rank test against all 199 maxima with ties counted against emission, at level 0.01. This calibrates one predeclared decision per episode under exchangeable null blocks. It does not guarantee a conditional per-room rate, indefinite repeated testing, or protection against novel clutter.

The evaluation range is 920000–920399. Count every abstention against coverage, require an estimate within 15 cm and report both empty controls. Include intermediate echo displacements at 50% and 85%, the exactly coupled room-fixed echo, and a 3.8 cm registration perturbation. All exclusions and unmatched takes must remain visible. Treat full episodes as statistical units. Test the equivalence of the no-motion paired measurements and of the world-fixed echo with the positive target.

## Reproduce

From the repository root with the package installed, run

```sh
python -m experiments.paired.study calibrate
diff -u src/hiddenlight/parallax.json work/pairs/calibrated.json
python -m experiments.paired.study test
```

The test runner checks the procedure fingerprint and consumes the released [rank calibration](../src/hiddenlight/parallax.json). Use a fresh output directory with `--out` for independent replication. NumPy builds can have small floating-point differences. Compare ranks, check raw evidence and keep the released thresholds fixed.

## What happened in the first study

[Rebuild the report](../experiments/paired/report.py) with `python -m experiments.paired.report`. Supply `--trials work/pairs --out work/recomputed` to repack your own simulation. The [decision traces](../results/paired.jsonl.gz) contain all 199 calibration blocks and all 400 test blocks with hashes of the inputs. The [summary](../results/paired.json) includes paired intervals and conditional error.

| Rule | Within 15 cm of 400 | Any false emission in 400 paired empty blocks |
|---|---:|---:|
| Repeat the same view | 9 | 9 |
| Move left | 226 | 4 |
| Move right | 268 | 7 |
| Choose from A | 268 | 7 |
| Require only persistence after moving | 13 | 4 |

The planner chose the right station in every case. On that side, none of 400 plain controls triggered but 7 sensor-fixed ones did. This exceeds the nominal 1% rate on this realization. The rank test controls a probability averaged over calibration and future exchangeable null draws. It does not fix the risk conditional on a particular calibration set. Repeating a view could not discriminate the matched pair. Even movement failed for a room-fixed echo. When the echo shifted by 50%, 85% and 100% of the modeled displacement, it triggered 100, 260 and 284 times respectively. The last count equals the number of positive emissions, including the 16 that missed the position tolerance.

## Follow-up for partial echoes

This is a distinct protocol prompted by those failures. We leave the first policy in the app unchanged. Fix a rightward 16 cm move, the same 12/12/8 exposure budgets and the same simulator. The new calibration seeds are 1310000–1310649 and the test seeds are 1650000–1651599. Smoke tests 714001–714003 are excluded. Use the worst score within each matched block among a blank scene, a device-fixed echo and a half-displacement echo. The paired construction specifies a discrete family of nulls. Interpolation and nearly world-fixed motion need their own checks.

All readouts share the same 625 spatial candidates, calibrated input, three response maps and candidate position. Fit a nonnegative gain per visit. For a displacement fraction r, let L(r) be the best joint sum of squared positive supports. Use the location maximizing L(1). Let P be the lesser signed support at that location over the two stations. Compare three readouts.

- **Persistence** uses P.
- **Fixed** takes the minimum of P and the signed square root of L(1) − L(0).
- **Composite** also takes the minimum with the signed square root of L(1) − L(0.5).

For each readout use strict exceedance of the second largest of 650 block maxima. The cut is a one-sided [statistical tolerance limit](https://doi.org/10.1214/aoms/1177731788). If independent calibration and new blocks follow the same distribution, the probability over calibration that a rule has true false-block risk above 1% is at most `0.99^650 + 650 × 0.01 × 0.99^649`. This counts at most one draw in the top percentile. Strict exceedance handles ties conservatively. The union bound over all three rules is 0.03303. The statements apply to one matched block from this simulation distribution. They do not cover a new nuisance family, repeated attempts, per-room conditioning or real observations.

Report all three rules, localizations within 15 cm over 1,600 target episodes, conditional 90th percentile error, blank and echo-specific false rates, their blockwise union and the outside-family displacement fractions 0.25, 0.85 and 1. A quarter shift is an uncalibrated interpolation even though it lies between the modeled endpoints. The 100% case has the target's exact observations. Compare the composite rule to both others by resampling whole test blocks. No additional tuning or small-interval choice by test outcome.

```sh
python -m experiments.paired.tolerance calibrate
diff -u results/tolerance-gates.json work/tolerance/gates.json
python -m experiments.paired.tolerance test
python -m experiments.paired.tolerance_report --trials work/tolerance --out work/recomputed
```

## Independent-exposure check

A different time, session name or calibration ID cannot by itself establish a new measurement. Before planning or scoring a registered pair, compare every 16 by 48 histogram in both visits, including both references. Convert integer widths to signed 32-bit for this check. Reject any repeated sample. This deliberately conservative check is limited to this simulation design. It cannot prove physical provenance or detect every form of data reuse.

After [the original archives](https://github.com/nazeeh111/HiddenLight/commit/9b48228686871a120ea4fd554fac102781c544cc), the stronger check changed the procedure fingerprint. We regenerated the complete 599-record and 2,250-record studies. Both calibrations were unchanged numerically. Every measurement hash, score and decision in the decompressed archives matched byte for byte. The [comparison receipt](../results/exposure-check.json) lists the original and updated identifiers and both trace digests. No ranks, thresholds or labels were adjusted.


## Checks on the evaluation

The two report builders reconstruct the programmed position from every test seed before calculating errors. The first checks that the recorded station maximizes the logged utility and that every selected observation agrees with the corresponding fixed-station run. The blank first visit can produce a different choice. The source of its evidence remains distinct.

At a blocked grid cell the predicted second-view template can vanish. Normalization uses a floor of 0.00001 on the norm. A fully hidden cell contributes zero support in that view and zero to the minimum planning utility. The calibration example with seed 810022 has two such candidates among the nine proposals at the left station. The planner selects the right station. The [regression tests](../tests/test_visit_integrity.py) also check that conflicting station choices or swapped target coordinates invalidate the analysis.
