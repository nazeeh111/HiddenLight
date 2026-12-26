# Can a point-return model transfer to a finite panel?

This is a separate simulation study. The first experiment uses perturbed point-like returns. A tracker using a related template could perform well there and still fail elsewhere. The consumer LiDAR paper reports that diffuse targets admitted nonconfocal paths and gave weaker signals in its experiments. We match integrated incident signal at the stop over the full synthetic clock. The fractions inside the retained window and detected counts can still differ. We also test sensitivity to a hypothetical nonlinear detector.

The design is based on [the consumer LiDAR paper](https://arxiv.org/abs/2605.17865), [three-bounce surface rendering](https://imagesci.ece.cmu.edu/files/paper/2019/NLOSInvRender_CVPR19.pdf) and [first-photon statistics](https://openaccess.thecvf.com/content_CVPR_2019/papers/Gupta_Photon-Flooded_Single-Photon_3D_Cameras_CVPR_2019_paper.pdf). It does not use data or code from those sources. [ST's compact normalized histogram](https://www.st.com/resource/en/datasheet/vl53l8ch.pdf) has its own signal processing. Neither synthetic detector is a claim about its internal implementation.

## Freeze before evaluation

Use block 189 for code tests and 190–193 for numerical checks. Use 211–234 for the 24 test blocks. The full [renderer](../experiments/transport.py), [experiment and readouts](../experiments/transport_study.py), main model, confirmation rules and original thresholds are tied to the pilot fingerprint. Do not adjust decisions after inspecting test outcomes. The two added template banks are experimental controls. The instrument retains the original model.

Each block has a new wall distance, room-dependent gains, delay offsets, instrument response, panel dimensions, orientation, height, trajectory and noise seeds. Each sensor law has one wholly empty control and two target takes, with separately simulated scene noise. Within a law these share the same initial reference samples. Different laws require separate wall, background and scene observations. Charge each take the full 24 wall and 24 empty slots, including when shared within a block. Never count the empty control twice in pooled rates.

One second contains 25 slots. In the 152-slot scene, slots 0–15 are empty, 16–51 follow a curved trajectory, 52–127 are stationary and 128–151 are empty after abrupt removal. The lamp steps at 76. Combine this with either a sweeping broad return or a two-column peak. The stationary target contributes an integrated 600 or 1,200 expected counts over all 16 zones on the full 96-bin simulation clock before any readout effects. Set that scale once for each path model and preserve the geometric change during motion. The factors cross at six blocks per combination. This equalization is a controlled intervention. It suppresses some of the natural brightness difference between materials.

## Forward model

The transmitter and receiver are 10 mm apart. Both face the same finite wall. For each point on a vertical rectangular panel, integrate the visible wall area inside each angular pixel. The room contains a tall opaque screen with the near edge at horizontal coordinate s and depth b. When a panel point (x, z) has z greater than b and x greater than s, a ray from wall coordinate u can reach it only if

```text
u > (z s − b x) / (z − b).
```

Split each pixel at that boundary before placing the quadrature nodes. This avoids a jump when the edge crosses a pixel centre. Direct sightlines to sampled panel points from both optics must intersect the screen. Use 2 by 2 Gauss–Legendre nodes per clipped angular pixel and 3 by 3 on the panel. Include the angular-to-area Jacobian. The pilot compares normalized temporal and spatial mass, relative total flux and the mean bin to a finer 4 by 4 wall and 5 by 5 panel quadrature at eight placements. These diagnostics compare two discretizations and cannot bound error against a real scene.

- **Retrace** integrates a path from the transmitter to a wall sample, to the panel, back through the same wall point, then to the receiver. All incident power reaching a panel element returns along its incoming direction up to a fixed efficiency. The panel-to-wall direction is deterministic and introduces no second inverse-square factor. This is an ideal retroreflector limit. An earlier pilot used a product of two free-space factors at the same wall point. We replaced it with a power-conserving directional law and reran all pilots before opening the test blocks.
- **Diffuse** integrates all combinations of outgoing and returning wall points, with the receiving wall sample selecting the detector zone. Each of the two diffuse hidden legs contributes the positive wall and panel cosines divided by the squared path length. Both sensor legs contribute projected solid-angle factors. The common scaling absorbs the fixed panel area.
- **Empty** has no target contribution. The same direct wall, nuisance and illumination model remains active.

Convert the four-segment optical path length to a delay, add a per-zone bias, distribute between adjacent bins and convolve with an asymmetric pulse. Add the direct wall, stationary multipath, ambient and programmed nuisance. Windows are applied after readout. Linear detection draws Poisson counts per bin. The second detector keeps the first bin with an arrival in each of 12,000 independent cycles. Draw from a multinomial including a no-arrival outcome. Both detectors subtract an independent noisy ambient estimate. Preserve signed values. This model omits additional bounces, a real SPAD array's electronics, detailed optics, gain control and manufacturer normalization.

## Compare the readouts

Every causal method uses the same frames, one CPU thread, one update per slot, the same references, 625 candidate locations and the same gate. Rotate method order by replicate and condition, balancing each method over all 24 blocks for each case and readout. Record setup time separately from per-frame inference. The 40 ms wall deadline, 1% false-slot limit, 15 cm hit tolerance and 15 cm conditional error p90 carry over. A rejected calibration loses every positive slot. The four readouts are

1. The default motion and column rule.
2. The stricter prediction rule, which can withhold locations but cannot add one.
3. The diagonal intervention, a point facing the wall origin with the same outbound and return zone, an approximate cosine and range weight and a 1.55-bin Gaussian pulse.
4. The mixed intervention, averaging the diagonal model and a sum over all transmitting zone centres at equal integrated in-window weight before projection and normalization. The weights remain 50–50 on every take. Compute the outgoing delay from surveyed geometry. Apply the fitted timing residual once, at the receiving zone.

Only the last comparison against the diagonal intervention isolates the additional nonconfocal paths. Neither intervention receives panel properties, path family, brightness, trajectory or labels. The detector label is part of the requested sensor profile. Neither readout branches on it.

Count localization, empty errors separately for pure controls, before entry and after exit, first hit, stationary hits before and after the change, unbroken stops, observed radius inclusion, mistaken absence, withheld positions, processing deadlines and rejected references. Bootstrap whole paired blocks 10,000 times with seed 83413. Compare diffuse minus retrace within method, first arrival minus linear within method, mixed minus diagonal and mixed minus default within target family. These are descriptive intervals over simulated blocks. The comparisons have no multiple-testing correction. The main benchmark stays separate.

## Counting outputs and backlog

The [operating report](../results/operating.json) counts every state, also on positive frames outside the stationary interval. Of 10,752 positives the default reported 5,929 positions. It classified 183 as absent, lost tracking in 451 and found insufficient evidence in 4,189. The sequential test withheld 810 additional positives. The 128 mistaken absences in the default hold breakdown refer only to stationary frames.

In the tables, timely means within 40 ms from the start of the individual update. As a separate sensitivity check, feed the measured service intervals into a single-worker queue with one new frame every 40 ms. Reset the queue at each take and assume the calibration is ready. This reduces timely hits from 3,096 to 615 for the default and from 7,857 to 3,555 for the trained split readout. The clock calculation does not simulate USB, display or OS scheduling changes under sustained load. Run `python -m scripts.operating` to verify all 14 readouts.

## Repeat

Use the [one-thread environment](reproduction.md#host-and-dependencies), then run

```sh
python -m experiments.transport_study pilot
python -m experiments.transport_study test
python -m experiments.transport_report --trials work/transport --out work/recomputed
python -m experiments.transport_report
```

The pilot writes under `work/transport`. Compare its protocol with the released pilot. Timing varies by host. The test reads the published fingerprint. Every rerun checks completed files against the same samples before reuse. To inspect an individual synthetic stream, start a new file from a checkout.

```python
from experiments.transport import synthesize
from hiddenlight import analyze

for channel, panel, recording, reference in synthesize(211):
    if channel == "first" and panel == "diffuse":
        run = analyze(recording)
        run.export("finite-panel.zip")
        recording.save("finite-panel.hlz")
        print(run.observations[124], reference[76])
```

The programmed truth is returned separately for evaluation. Inspect with `hiddenlight serve --file finite-panel.hlz`. Six illustrative recordings in the app use the original generator. Four use this second renderer with linear readout.

## Test results

Across both detectors, the default tracker localized 2,975 of 3,648 stationary frames with retracing reflections and 56 of 3,648 with diffuse reflections within 15 cm. Its apparent success with the first simulated path did not transfer to the second. Of 4,265 missed hold frames, 1,601 had a reported position outside tolerance. The sequential rule eliminated 118 false positions but still had a 35.5 cm 90th percentile error. See the [full summary](../results/transport.json) and [per-frame evidence](../results/transport.jsonl.gz).
