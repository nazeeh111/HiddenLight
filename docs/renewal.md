# Does a new empty reference help?

This is a new session after an operator independently clears the test area. It tests the effect of a stale reference under persistent interference. It cannot recover a track while the object is removed. The normal instrument requires both references again if the pose or profile has changed. Never mark a frame empty based solely on the tracker's output.

## Paired procedure

The [generator and comparison](../experiments/refresh.py) retain the displaced two-column source and the lamp increase from the [interference experiment](interference.md). The nuisance now stays on throughout the scene. Keep the same measurement settings, panel path, reference budget and [fixed five-direction split filter](families.md) under both conditions. The pilot uses 790 and 791. Test 16 further block IDs between 810 and 841 with residues 2 or 3 modulo 4. Test each block with the two synthetic readouts on a directional panel, a diffuse panel and a wholly empty scene. The decision thresholds and pilot-trained basis stay unchanged.

1. Draw 24 direct wall frames at the calibrated mount. Draw 24 empty frames in the original light for the stale condition.
2. Independently draw 24 further empty frames under the persistent new illumination. This is the renewed condition. Both references precede the scene. The nuisance, wall distance, receiver gains and clock profile are fixed within the scene.
3. Draw 152 scene frames. In an occupied take, move the panel into view at slot 16, stop at slot 52 and remove it at slot 128. All three scene types have their own noise. Within each pair, the two filters see exactly the same wall and science samples. Check this by comparing the hashes after standardizing only the empty reference for the comparison. Neither filter sees the other reference.
4. Charge each condition for 24 wall and 24 empty frames per take, or 184.32 simulated seconds and 2,304 empty samples per condition for 96 takes. Count shared calibration across target types in the resource budget. Clearing, switching and surveying take additional unmeasured time. Replacing just the 24-slot empty reference costs an extra 0.96 seconds of simulated sampling on an already surveyed, stationary mount. This comparison is experimental. The public guided workflow records the complete pair again.

Measure all first holds (4,864 slots), all positives (7,168 slots), wholly empty control takes (32) and all negative slots (7,424). Include rejected fits and every missed position. Report error p90 among positive emissions, total false positions, p95 time and within-radius inclusion. The first 24 hold frames and last 52 have the same persistent disturbance here. The phase split retained in the result schema has no intervention at its boundary. Compare renewed minus stale by resampling complete blocks 10,000 times with seed 6017. Intervals are descriptive.

## Repeat

Run under the [reproduction environment](reproduction.md#host-and-dependencies) with original pilot assets in place.

```sh
python -m experiments.refresh pilot
python -m experiments.refresh test
python -m experiments.refresh report --out work/recomputed
python -m experiments.refresh audit
```

A return that changes again, an incorrect empty attestation or an unsurveyed remount lies outside this comparison. Repeating a reference cannot distinguish an exact target-shaped replacement without independent evidence.

## Result

With a stale reference the filter localized 1,347 of 4,864 stationary frames and produced 4,757 false positions in 7,424 negative slots. With the new reference it localized 4,142 stationary frames and produced three false positions. All 32 empty controls had at least one false position with the stale reference. None did after renewal. The remaining three false positions occurred in takes that also contained a target. The paired improvement in stationary coverage was 57.5 percentage points, with descriptive 95% interval [46.3, 67.3]. This is a calibration intervention under a persistent simulated disturbance. See the [summary](../results/refresh.json) and [matched observations](../results/refresh.jsonl.gz).
