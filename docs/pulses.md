# Detecting a new return without knowing its start time

An interferer that moves away from the trained delay and column can create persistent [false tracks](interference.md). An independently cleared [empty reference](renewal.md) is a strong intervention when the disturbance persists. Here the question is whether the instrument can reject one **previously unannounced** local source while the scene stays occupied.

This is a follow-up simulation. The displaced-source results motivated its design. It uses new synthetic samples, a separate development set and a fixed evaluation schedule. It gives no right to label arbitrary data as empty or to change an acquisition setting in software.

## Predictions and controls

A new source produces a change across nearby zones. A stationary reflector contributes to the measured level but approximately cancels in the change. An entering target can also produce a large change. We test whether comparing the change against plausible panel returns prevents the filter from suppressing the target itself.

All methods use the same measurements, the [split optical filter](families.md) with 624 joint position and path states and the same current support and coherence checks. They start from the original five directions learned from eight prior empty controls. Each receives 24 wall and 24 empty samples for its own calibration. There is one decision for every subsequent frame. No inference receives a source onset, waveform, object identity, event, independent label or future observation. The simulated detector law is visible in the acquisition settings but ignored in the calculation.

| Readout | Background treatment | What the comparison tests |
|---|---|---|
| `fixed` | Five pilot directions | Original split filter |
| `expanded` | 24 translated directions | Cost of removing a larger space at every frame |
| `contrast` | Previous four frames minus the preceding eight | Selection without a competing panel explanation |
| `level-check` | Previous four frames relative to the fitted empty level, with panel check | Effect of keeping the stationary signal in the selector |
| `contrast-check` | Previous four minus the preceding eight, with panel check | Proposed conditional selection |

## What is available at frame t

1. Use the 26 late bins. Subtract the empty mean, centre each zone and divide by the fitted noise scale. For selecting the extra direction use these residuals **before** removing the five pilot directions. Initialize a 12-frame history with the final 12 empty references.
2. Correlate the lagged change against 51 unit templates for interference. There are three adjacent column pairs and 17 candidate delays at full-clock bins 39 through 55. The template has the same mean profile in each detector row, a Gaussian width of 2.1 bins and a 2 to 1 column ratio. Use the same centering and scaling for each template. Divide the contrast by $\sqrt{1/4+1/8}$ or the empty-referenced level by $\sqrt{1/4+1/24}$. These scales are working normalizations. Overlap, photon statistics and subtraction prevent a simple Gaussian interpretation.
3. Require a maximum interference score at least 7. For both checked variants, require it to be at least the largest of the 624 unit panel correlations for that same lagged signal. The winning direction is applied to the **next** frame after the evidence was collected. Allow a stronger eligible match in the next three updates and then lock the direction. The detector is designed for one persistent change. It need not recover after a mistaken selection.
4. Apply the original five-direction projection and noise scaling to four basis vectors for that pair and delay. Each column has a pulse and a delay derivative. QR factorization produces four orthonormal directions. Remove this space from the current residual and from every optical template. Renormalize the remaining templates before computing the scores. Use the unchanged optical filter, including its absence state. No position is copied from a preceding frame.

The [NumPy specification](../experiments/pulse.py) and [compiled loop](../experiments/fast/pulse.cpp) use one full spatial correlation per exposure. Two low-rank corrections recover the pre-projection score for the competing explanation. A separate correction restores clipped components for this diagnostic only. The [pilot check](../experiments/pulse_pilot.py) recomputes the selected index, first activation and retained peak by direct multiplication. This tests the choices, leaving the other panel scores unchecked. The [direct replay](../scripts/check_onset.py) compares all 624 recovered scores per scene exposure, even after selection locks. A [separate test](../tests/test_pulse.py) injects large positive and negative components to force clipping. The approach uses classical [matched subspace detection](https://doi.org/10.1109/78.301849) with a source hypothesis selected from past data. Its thresholds do not imply a false-alarm guarantee.

## Development record

Eight pilot room, object and trajectory blocks (896–903) give 48 recordings. Early trials without the competing explanation sometimes selected the entering panel as the source. The [pilot traces](../results/pulse-pilot.jsonl.gz) provide preceding-window maxima for the level and change statistics, with and without the trained projection. The [pilot summary](../results/pulse-pilot.json) reports 80 combinations across those four choices, cutoffs 5 to 9 and no check or margins of 0, 1 and 2 over the best panel score.

The development criterion used the unprojected change and a panel check. Exclude premature activations, activations on lamp-only controls and wrong pulse locations. A correct final location requires the exact column pair and a centre within 1.5 bins. Maximize correctly identified source takes, then minimize total first activation delay, then cutoff and margin. This chose 7 and 0. We apply the same cutoff to all three adaptive variants. The level control uses the same margin. Selection is exploratory on the pilots. The original tracker gates and user-facing default remain unchanged.

### Numerical check before the freeze

An early single-precision implementation agreed on every state but disagreed on one reported radius. In block 899, linear retracing frame 182, the cumulative mass at one grid radius was within a millionth of 0.90. The implementations selected adjacent radii about 1.27 cm apart. We changed scoring for all five arms in this study to double precision, retained the 0.0001 numerical tolerance and repeated all 48 pilot takes. All 36,480 decisions then matched in state, reason and selected direction. All six reported maximum absolute differences were below $2 \times 10^{-14}$ on this build. Earlier experiments were left unchanged.

The checked contrast recognized the injected pulse in 36 of 36 pilot takes and made no selection in 12 lamp-only controls. It localized 457 of 576 frames in the principal window and emitted 3 false positions in 3,712 negative slots. These figures describe development and cannot establish transfer.

## Held-out design

The [generator](../experiments/pulse_scene.py) varies survey, pulse, scattering law, incident brightness, height, target path and random draws across 40 new blocks numbered 3216–3255. For each block use the linear and first-arrival readouts, each with an empty control, a retracing panel and a diffuse panel. Initial references are shared between cases within a detector and charged to each take. Each exposure has one timestamp. The conditions below are balanced at both 600 and 1,200 integrated incident counts at the stop. Each of eight cells contains five distinct blocks.

- **Lamp only** changes the ambient level during the stop. There is no new local source.
- **Early** introduces the local source without a lamp at scene slot 5 through 10, before entry at 16.
- **Pulse only** introduces the source without a lamp at a random slot from 60 through 91.
- **Both** adds the lamp and source together at a random slot from 60 through 91.

Each local source has a random adjacent column pair with common centre from 40 to 53 bins, width from 1.65 to 2.55 bins, peak height from 16 to 30 and second column ratio from 0.25 to 0.75. The delay is continuous. The source family, but not its particular draw, is known to the model. The source remains on. The scene has 152 frames at 25 Hz. The panel is stationary from scene slots 52 to 127 inclusive. It leaves at 128.

The principal window is the **first 36 slots starting at source onset during a hold**. Include the entire detection delay. In the pulse-only and both conditions this yields 2,880 slots for localization within 15 cm. Compare all five readouts at the established limits over 17,920 positives and 18,560 negatives, including 80 wholly empty controls. Count every missed or withheld positive against coverage. Count false reports even if late. Also report all 12,160 stationary slots, affected empty takes, interrupted holds, radius coverage, 90th percentile position error, 95th percentile service time and a single-worker 25 Hz queue model. Use 10,000 paired bootstrap draws with seed 17931, resampling complete blocks within the eight cells. Intervals are descriptive.

Each method is charged 460.8 seconds of nominal reference sampling, including 5,760 empty frames. Calibration computation and precomputation of the 51 possible projections are separate setup costs. Time the one-thread native update with its Python dispatch, input layout checks and decision conversion. The additional 51 nuisance scores and low-rank corrections use the same deadline. Rotate the order of the five methods through all ranks once in each cell for each detector and case. After timing each take, independently advance the Python readout with the same fitted coefficients and record disagreements. Both implementations use the same template builder. Native results are the stated endpoint. No USB read, display, physical calibration or independent clock synchronization is timed.

## What survived the change?

Checking the competing panel explanation mattered more here than differencing the history. Of the 2,880 frames immediately following interference onset during a stop, checked contrast localized 2,413 (83.8%). Contrast alone localized 1,930 (67.0%). The paired improvement was 16.8 percentage points, with a descriptive 95% interval of 8.4 to 26.1. The gain over the fixed filter was 22.1 points (12.2 to 31.4).

| Readout | Within 15 cm at onset / 2,880 | All held hits / 12,160 | False / 18,560 | Empty takes affected / 80 | Error p90 | Wall p95 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 1,777 | 8,387 | 4,902 | 52 | 25.0 cm | 49.2 ms |
| Expanded | 1,845 | 8,166 | 2,090 | 34 | 17.3 cm | 55.5 ms |
| Contrast | 1,930 | 9,522 | 763 | 2 | 13.3 cm | 50.9 ms |
| Level with panel check | 2,359 | 10,475 | 56 | 1 | 11.3 cm | 57.6 ms |
| Contrast with panel check | 2,413 | 10,529 | 166 | 3 | 11.6 cm | 57.1 ms |

**The simpler checked level remains competitive.** The contrast advantage over this readout was 1.9 points in the onset windows (−1.6 to 5.5). The level check had fewer false positions, slightly lower conditional error and more timely localizations under the queue model. Both checked variants cleared the pooled false and error limits. None of the five cleared the wall-time limit on this shared host. The numbers give no general preference for differencing. The [paired check](joint.md) asks what fraction of settings retain the target while avoiding every false position.

### What failed

Checked contrast identified the source column pair and delay within 1.5 bins on 172 of 180 source takes. For these eventual successes the median delay to first activation was three frames. The chosen direction can still change for three updates after that activation. It activated prematurely four times, missed four sources and switched on three of 60 lamp-only takes. Contrast alone switched prematurely 65 times. The source is a single persistent change drawn from a known family. These counts cannot predict success on a moving interferer or a simultaneous target entry.

Of 166 false positions under checked contrast, 64 occurred in three wholly empty takes and 102 followed a departure. None preceded entry in occupied takes. The pulse plus lamp condition contributed 122 of 166 errors. The loss in stationary coverage comprised 1,115 withheld positions and 516 localization errors. Of 160 holds, 92 were uninterrupted. The nominal 90% radius covered just 79.3% of positions on emitted positives.

For checked contrast the median time to first correct position from entry was 0.16 s among successful takes. Of 17,920 positives, 15,292 were localized, 14,207 also met the update deadline, and 11,420 survived the modeled queue. Average setup took 2.83 s per take beyond reference sampling. Per-update CPU p95 was 0.529 ms, while modeled latency including the wait rose to 353.7 ms at p95. The test observed those service times on a heavily shared computer. It cannot establish the acquisition rate of a device.

The [published summary](../results/pulse.json) and [compressed traces](../results/pulse.jsonl.gz) retain all five arms. The native and Python readers agreed on state, reason and selection across all 182,400 updates. Shared outputs differed by less than 0.0000001 m in each coordinate and radius. This checks implementations that share a fitted template builder. It does not validate the optics.

## Was the change identified in time?

Open **Results → Unannounced source** and choose **Change timeline** under **Score**. Eight frames before the change and 36 affected frames line up the same 80 occupied and 40 wholly empty takes. Each offset uses the decision made on that frame, including the direction in force then. False positions here refer to the paired empty recordings alone.

| Checked method | Correct source at +3 | At +35 | Last frame before exit | End of take | False positions in 1,440 affected control slots | Window hits within 40 ms with queue |
|---|---:|---:|---:|---:|---:|---:|
| Contrast | 62 / 80 | 74 / 80 | 74 / 80 | 74 / 80 | 39 | 1,774 / 2,880 |
| Level | 20 / 80 | 55 / 80 | 56 / 80 | 73 / 80 | 3 | 1,775 / 2,880 |

Of the 73 eventual level successes, 17 first activated only after the panel left. The nominally similar final totals mask the difference during the stop. Earlier source identification did not deliver more timely target localizations once the recorded queue was included. At p95, waiting alone took a modeled 313.0 ms and total latency reached 353.7 ms for checked contrast across the complete test. Quantiles of wait and service cannot be added.

### A correction to the time split

The original summary intentionally stays reproducible from its [frozen code](https://github.com/nazeeh111/HiddenLight/commit/45bdc7bb599a7e4e1fe15a7cc4bb23504424398b). Its inherited `before_*` and `after_*` fields split at the prior study's constant scene slot 76. They are fixed-slot diagnostics. **Use [the event-relative file](../results/onset.json) for before and after comparisons in this experiment.** It counts lamp-only trials at lamp onset, early-source holds entirely after onset, and the other two schedules at their actual source onset. This reclassifies 1,852 stationary slots. The 36-frame primary window was already event-relative.

Checked contrast localized 2,773 of 2,964 stationary frames before the scheduled change and 7,756 of 9,196 from the change onward. Restricted to the two schedules with source onset during the hold, those counts are 1,950 of 2,068 and 3,296 of 4,012. The two phases have different durations and background mixtures. These are descriptive comparisons on the same test data.

### Direct numerical replay

The [replay receipt](../results/onset-replay.json) covers all 48 pilot and 240 test recordings. It checks hashes of regenerated measurements, uses the same calibration and template builder, and replaces the optimized selector and projection arithmetic with direct matrix products. All 218,880 updates matched the native states, reasons, direction indices, first activation indices and localization hit classifications. The check includes 131,328 updates to adaptive methods. It uses the same position recursion and coherence rule. Its processing time belongs to verification alone.

Across 27,316,224 optical scores the largest discrepancy in the recovery identity was below 0.000000000001. Seven components of the standardized scene measurements exceeded the ±8 clip limits in the test set and none did in the pilot. The projection check computes every score even where the causal selector would already have locked. The [verifier](../scripts/verify_results.py) checks receipt identity and counts. The optional command below recomputes the numerical comparisons.

## Reproduction

Use the [one-thread environment](reproduction.md#host-and-dependencies) and a C++17 compiler on macOS or Linux to repeat the trials. The audit of published traces needs only the base package and checkout.

```sh
python -m experiments.pulse_study pilot
python -m experiments.pulse_study test
python -m experiments.pulse_study audit
python -m scripts.onset
# Full direct reanalysis from generated measurements
python -m scripts.check_onset work/check-onset
```

The [runner](../experiments/pulse_study.py) writes under `work/pulse` and `work/recomputed` by default. It checks the published pilot and method hashes before testing. Compare the results without replacing the release. For a different build, specify new `--trials` and `--out` directories. Use independent samples for changes to the measurement process.
