# Disentangling light paths from background changes

A filter with one fixed return model can assign an accurate delay to the wrong place. A moving or brightening background can make that assignment look more confident. This follow-up keeps two possible reflection laws alive at each grid point. It also tests a background subspace learned exclusively from pilot empty controls.

This is a pilot-developed, simulation-only readout. The [finite-panel study](transport.md) had four fixed readouts before this extension. We used only pilots 190–193 for the extension, including exploration of the number of recent matching positions, minimum instantaneous scores and existence-weight thresholds. The earlier pilot version of the optical model used a different retracing weight. All gate choices here use the corrected simulator. No test outcomes choose an optical class, a basis or a threshold.

## Registered procedure

Use the same 24 held-out blocks 211–234, with all six takes per block. This is **one** test set shared by the optical models and the methods below. Every take supplies 24 wall slots, 24 empty slots and 152 scene slots. Check all six input fingerprints per block against the optical study. Reject any disagreement in fitted reference identity, labels, geometry, clock or raw input content. The estimator receives the profile, survey, references and one frame at a time. The renderer's latent room, detector class, presence and panel program never enter an update.

The [readout](../experiments/families.py) approximates the panel with a point facing the wall origin. Four midpoint rays represent each angular cell. Use surveyed leg lengths, approximate visible area, a direct timing calibration applied at the receiver and a Gaussian of width 1.24 bins. The two template sets use either the same wall point on both legs or a sum over transmitting points for each receiving zone. Use delay bins 22–47 of the original 48. Normalize each shape over the gated window.

Cross two choices of model and two choices of background. No per-test tuning is allowed.

| Choice | First level | Second level |
|---|---|---|
| Model | Average the two shapes before projection, then score 312 positions | Keep separate spatial mass for both laws on the same 312 positions, for 624 states |
| Background | Remove the per-zone and per-delay means, adding the grand mean once | Subtract the per-zone means and remove five leading directions of empty-scene change |

The training matrix consists of nonoverlapping eight-slot means of late residuals on the eight pilot empty takes. Subtract the initial reference and the row means. This gives 152 rows of 416 entries. Use the top five right singular vectors. There is no scene-specific fitting of those vectors. The cost is 1,216 pilot scene samples plus 384 pilot reference samples. The trained comparison has more prior information than the common-background comparison. Basis reconstruction checks the projection matrix, since reversing a singular vector does not change the subspace.

Apply the selected projection and divide both the residual and templates by fitted per-cell noise. Normalize each template in Euclidean norm. Clip observed components at eight noise units. The resulting inner products enter a Gaussian working likelihood with effect size 3.5. This is an empirical score. It does not imply Gaussian device noise or a calibrated posterior.

### Online rule

A Bernoulli recursion assigns probability mass to absence. Survival is 0.90 and birth 0.05. A surviving state uses a reflecting random walk on a 24 by 13 grid. A moving step goes to either vertical neighbor with probability 0.23 each and either horizontal neighbor with probability 0.12 each, with the two axes conditionally independent. A mode switch in that step has probability 0.002. The transition retains an additional 17% stationary mass without switching. Birth is uniform over states.

Marginalize the two families over position. Center a 12 cm local average on the spatial mode, and use the smallest radius containing 90% of conditional spatial mass around that average, floored at 3 cm. A proposal needs all of

- existence weight at least 0.5,
- current score at the joint mode at least 2,
- radius at most 18 cm,
- distance between joint-mode position and spatial estimate at most 12 cm.

Report only if the current proposal has at least three compatible proposals within 12 cm among the preceding four slots. Other slots abstain. Every method uses the same gate. This check requires recent support and does not require actual motion. It cannot resolve the matched replacement counterexample. The experimental reader requires a simulated profile, two ordered reference bursts of 24 valid frames each and a regular scene clock beginning at the last reference. It checks order within references, with no fixed cadence test there. Missing samples invalidate this comparison. The detector law appears in the profile metadata. None of the four readouts branches on it. Keep using the instrument for general-purpose replay and interruption handling.

### Evaluation

Use the same 15 cm hit, 40 ms deadline, p90 error and 1% false-slot limits as the initial study. Charge one CPU thread and at most 625 hypotheses per update. The averaged variants evaluate fewer states. Report setup time separately, including construction of the two optical dictionaries. A scan over both families is included in the split methods' inference cost. Interleave by the registered order within each study. Compare timings within a run only. These measurements cannot establish live throughput.

Preserve every internal candidate separately from the emitted positions. Recheck the gate on every prefix. Report the four cells, within-background changes for splitting paths, within-model changes for training the background and the difference of those effects. Compute paired differences in coverage, retention and false-slot rate per block. Bootstrap whole blocks 10,000 times with seed 89320. Intervals are descriptive. A result conditional on one detector or brightness level has a smaller sample and does not add independent blocks. The aggregate uses every empty control exactly once.

## Reproduction

Use the [reproduction environment](reproduction.md#host-and-dependencies). Complete the optical study first, using the same profile and seeds.

```sh
python -m experiments.family_study pilot
python -m experiments.family_study test
python -m experiments.family_study report --reference work/recomputed/transport.jsonl.gz --out work/recomputed
python -m experiments.family_study check
```

The [runner](../experiments/family_study.py) writes new trial files in `work/families`. Compare the pilot configuration and projection with the frozen one. Use the test procedure without replacing it. The check command validates the released comparison and regenerates the empty training inputs. With only the base package and checkout, a single simulated take can be inspected as follows.

```python
import json

from experiments.families import Readout
from experiments.family_study import FREEZE, basis_from
from experiments.transport import synthesize

basis = basis_from(json.loads(FREEZE.read_bytes()))
for detector, case, rec, truth in synthesize(211):
    if (detector, case) != ("linear", "diffuse"):
        continue
    reader = Readout(rec.settings, rec.geometry, rec.frames[:48], basis, split=True)
    for frame in rec.frames[48:]:
        decision, candidate = reader.update(frame)
        print(frame.seq, decision)
```

Only `decision` contains the emitted location, when supported. Candidate coordinates are internal diagnostics. Their existence cannot establish presence.

## What changed

On the same 7,296 stationary frames, the trained average filter localized 4,197 and the trained split filter localized 6,189. That improvement cost 59 additional false positions, from 62 to 121 in 11,136 negative frames. The split model put a position in 15 of 48 wholly empty takes. Its 90th percentile position error was 11.7 cm, while its 95th percentile latency was 190 ms on the shared host. It failed the false-position and latency limits. See the [summary](../results/families.json) and [four matched readouts](../results/families.jsonl.gz).

The app includes the first two linear diffuse test cases and their empty controls. We chose them for illustration after scoring. Each held panel has 76 stationary frames and each wholly empty take has 152 scene frames.

| Simulation | Standard tracker | Trained split |
|---|---:|---:|
| `panel-211` stationary hits | 4 | 76 |
| `control-211` false positions | 5 | 0 |
| `panel-212` stationary hits | 0 | 5 |
| `control-212` false positions | 0 | 4 |

In 212 the split filter actually returned 74 positions during the stop. Only five were accurate. To inspect this distinction, follow the [recording guide](use.md#four-optical-recordings).
