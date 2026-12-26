# What if the interference moves?

The original empty training examples place a two-column disturbance in a fixed part of the histogram. Holding out synthetic rooms and objects does not by itself test whether the learned projection depends on that alignment. We therefore check the same split filter with two different background bases when a new source lies outside the pilot pattern.

The [study](../experiments/generalization.py) uses [the optical renderer](transport.md) and [the frozen two-family model](families.md). The new comparison has a separate pilot and separate test inputs. The original templates, optical modes, presence update, peak threshold, coherence check and position grid stay fixed.

## Two projections

1. **Fixed** uses the five fitted directions from the original eight pilot empty controls.
2. **Expanded** augments those directions with translated versions of the leading pilot vector. Move it cyclically through all four column positions and by −4, −2, 0, 2 or 4 delay bins, using zero fill in delay. Demean the zone rows again. Exclude the unchanged vector from the additions. Compute an orthonormal basis of the resulting span by singular value decomposition, retaining singular values above 0.0000001. The rank is at most 24.

The transformations act on pilot vectors only. No transformed recording or observed test label enters model construction. Both rules score 624 joint position and reflection hypotheses. The second projection costs additional arithmetic and can remove real signal. Report setup and inference time. The original procedure stays available regardless of the outcome.

## Matched exposure pairs

Use development input 686 for code checks and pilot blocks 690–691 to exercise the full procedure. Evaluate the 16 block IDs between 710 and 741 inclusive with residues two or three modulo four. These have a column-local disturbance. For each block simulate a wholly empty scene, a retracing panel and a diffuse panel with each of the two detector laws. This produces 96 matched pairs. The first 48 references and 76 scene frames are identical within a pair. A second branch changes the nuisance field at scene slot 76, 24 frames into the hold.

- Under the original field, two neighboring columns receive late peaks with heights 24 and 11 at bin 47.
- Under the displaced field, move the two-column signal left or right one column and move the peak earlier or later by 2.75 bins. The shifted centre is outside the discrete shifts used to construct the expanded projection. Keep the programmed lamp and integrated interference strength. Draw new arrivals, ambient estimates and ranges from this point on. No existing histogram is translated.

Balance the two directions, delay signs and two brightness levels at two replicates per combination. Calculate both detector laws using separate recordings. Reject mismatches in input prefix, label program, acquisition profile or calibration. Both methods must give identical prefix decisions between original and displaced conditions, excluding execution times. The inverse method never sees the branch label or the true displacement. Every matched pair costs two complete sets of references for the resource calculation. Shared samples do not supply additional independent evidence.

## Measures and reproduction

The main outcome is the fraction localized within 15 cm over slots 76–127 of the occupied holds, with 3,328 slots per condition. Include every abstention as a miss. Also report the false fraction over all 7,424 negative slots per condition, the original error and latency checks and the number of wholly empty takes with an emission. Contrast displaced minus original under each basis, expanded minus fixed under displacement, and the difference of the two transfer effects. Use 10,000 paired bootstrap draws of the entire block with seed 37424. The intervals are descriptive. They do not provide simultaneous tests.

Use the [reproduction environment](reproduction.md#host-and-dependencies) and run

```sh
python -m experiments.generalization pilot
python -m experiments.generalization test
python -m experiments.generalization report --out work/recomputed
python -m experiments.generalization audit
```

The pilot and test use distinct directories under `work/generalization`. The test checks the exact pilot procedure identifier, including aggregation and the learned model. The audit command rechecks the paired results from the release.

## Result

| Source and projection | Hits after change / 3,328 | False positions / 7,424 |
|---|---:|---:|
| Original, fixed | 2,860 | 6 |
| Original, expanded | 2,066 | 4 |
| Displaced, fixed | 1,649 | 2,474 |
| Displaced, expanded | 2,046 | 857 |

Expanding the space reduced the effect of displacement and also removed useful signal in the original condition. Neither rule met the 1% false-position limit on the displaced source. See [paired effects](../results/generalization.json) and [per-frame traces](../results/generalization.jsonl.gz).
