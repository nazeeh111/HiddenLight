# Reproduce the instrument and studies

Run these commands from the checkout root. Use new output directories for independent runs. Python 3.11 or later and NumPy are sufficient for the instrument, simulation and arithmetic checks. The optional sensor extra adds pySerial. No experiment writes to hardware.

## Inspect the packaged files

The tagged checkout includes the [five prebuilt downloads](../downloads/) and [SHA-256 list](../downloads/SHA256SUMS). Check their bytes before using the wheel or extracting the viewer. These files are excluded from wheel builds. The HTML in the viewer ZIP is the output of the standalone command below. The minute and paper source ZIPs can be regenerated with the paired replay and article commands.

```sh
(cd downloads && shasum -a 256 -c SHA256SUMS)
```

## Check the release without downloading data

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install '.[test]'
python -m pytest -q
mkdir -p work
hiddenlight replay stop
hiddenlight replay empty
hiddenlight standalone work/HiddenLight.html
python -m scripts.check_demo work/HiddenLight.html
python -m scripts.audit_pilots --refit
python -m scripts.secondary
python -m scripts.operating
python -m scripts.verify_results --samples
python -m scripts.build_evidence --out work/studies.json
cmp work/studies.json src/hiddenlight/examples/studies.json
```

The demonstration check decodes every export, rejoins timestamps, verifies the recording and calibration digests and reevaluates the interval maps. It expects 104 localized stationary frames in the stop example and no positions in 242 scene slots of its matched empty example. These two illustrative takes are outside evaluation. The post-exit example and its matched control are selected after evaluation from session 2011. The check also verifies the stricter decisions, the programmed labels, the two interval estimators and the calibrated second visits.

The study check reads the published traces, validates all method and scene pairings and recomputes summaries. It never imports PyTorch or creates new results. With `--samples` it also regenerates two main inputs, selected two-visit episodes, a finite-panel block, the pilot-only nuisance projection and a set of matched long holds. The full recomputation below draws the remaining inputs. Run the checks with assertions enabled. A matching summary is a check of the stored numbers, independent of the physical truth of the model.

Regenerate the demonstration streams and the virtual encoder and gate logs in a new directory.

```sh
python -m scripts.build_examples work/recordings
python -m scripts.optical_examples work/recordings
python -m experiments.virtual_bench work/virtual
hiddenlight assess stop work/virtual/stop-reference.csv work/virtual/stop-sync.json
hiddenlight assess empty work/virtual/empty-reference.csv work/virtual/empty-sync.json
```

The optical builder regenerates the first two linear diffuse panels and their empty controls. It checks the input digest, truth and decision history against both studies before writing the archived overlay. Input identity uses the canonical decoded content. Compression headers and floating-point details can differ across library versions. Do not fix a mismatch by changing calibration IDs.

## Thresholds and provenance

The [pilot archive](../results/pilot.jsonl.gz) contains 420 threshold and method runs on 20 distinct recordings. The [sequential pilot](../results/predictive-pilot.jsonl.gz) contains eight further runs. The audit regenerates the input hashes, recomputes the scores, checks both frozen decisions and verifies the sequential pilot's recorded counts, stage, threshold and input list. The test runner itself checks the procedure identifier. The audit adds a separate retrospective consistency check. It uses the next logged probe to reconstruct the previous mode and verify 117,024 nonterminal test updates. The last mode in each of 96 takes is unavailable from a subsequent log. The audit can verify the final emission against the logged evidence, with the terminal reset cause still unknown. The estimator has no access to a future probe.

The [initial training source](https://github.com/nazeeh111/HiddenLight/blob/21578910147b58380ab01e327dea289d81e2198a/experiments/conv.py) has the SHA-256 in `temporal.json` under `training_code_sha256`. The original training finished but serializing the validation receipt stopped on a NumPy integer. We preserved the tensors, converted scalar scores to Python floats and added a separate validation step. Compare [the source changes](https://github.com/nazeeh111/HiddenLight/compare/2157891...f81580f). The `fit` body is unchanged.

A separate [clean-checkout rerun](../results/training-replication.json) at [the corrected serialization revision](https://github.com/nazeeh111/HiddenLight/commit/f81580fb70bd88b04fd573e7e06a9a8af9b94389) preserved the model, optimizer and PyTorch random state at epoch boundaries so training could resume. The 60 logged loss values, all 22 parameter arrays, compressed archive bytes, validation thresholds, fixed radius and all non-timing metrics agreed exactly. Training elapsed time differed at 11,692.2 s versus 10,720.0 s, excluding interruptions between checkpoints. This uses the same host, data and seeds. No new generalization evidence follows from the repetition.

```sh
python -m scripts.check_training
# Optional, after installing the upstream extra and applying the one-thread settings
python -m experiments.conv pilot --out work/training-repeat
python -m scripts.check_training work/training-repeat
```

The first command only checks the released receipt and weights. The last two repeat training and compare the new arrays directly. New library versions and hardware can affect exact reproduction.

Policy and data identifiers can show that methods used a consistent setting. They cannot establish the absence of prior exploratory work. The version history includes [the primary pilot](https://github.com/nazeeh111/HiddenLight/commit/21578910147b58380ab01e327dea289d81e2198a), [sequential pilot](https://github.com/nazeeh111/HiddenLight/commit/4d8d6b2), [transfer design](https://github.com/nazeeh111/HiddenLight/commit/b5d7a5e), [finite-panel procedure](https://github.com/nazeeh111/HiddenLight/commit/e649681e2aa9e895d01ea4049b6a84502824717b) and [family-filter pilot](https://github.com/nazeeh111/HiddenLight/commit/d3db581a707816430e86933b5b25950a65079edb).

## Host and dependencies

We used Python 3.12.13 on macOS arm64. The full numerical runs used NumPy 2.5.5, PyTorch 2.15.0, SciPy 1.18.1, OpenCV headless 5.1.0.95, PyYAML 6.0.4, tqdm 4.70.1, Matplotlib 3.11.2 and pySerial 3.5. Tests used pytest 9.2.0. The optional [constraints](../experiments/reproduction-constraints.txt) name the versions tested on that platform. For other platforms use the compatible ranges in the project manifest. The published replay loader for the original scripts uses NumPy 2.

```sh
python -m pip install -c experiments/reproduction-constraints.txt '.[test,upstream]'
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPL_IGNORE_SYSTEM_FONTS=1
git clone https://github.com/sidsoma/consumer-nlos.git ../consumer-nlos
git -C ../consumer-nlos checkout --detach 15314de422a765a2d1b72ea7037dfafb2f908d7c
```

Keep that checkout separate. The original reconstruction uses object arrays. Only run trusted, unmodified code and data. See [the upstream procedure](protocol.md#upstream-replay) and [recording importer](use.md#published-replay).

```sh
python -m experiments.wire_check ../consumer-nlos
python -m experiments.domain_check ../consumer-nlos
python -m experiments.reproduce ../consumer-nlos
```

The wire check uses synthetic serial rows. On POSIX systems, `python -m experiments.virtual_uart` adds a pySerial check over paired pseudoterminals. Compare with `results/virtual-uart.json`. Neither exercise opens a physical port. The representation check compares processed arrays without assigning ground truth. The last command reruns the published paper scripts and verifies the numerical outputs. Wall time and video codec availability vary by host.

## Recompute the comparisons

First run the pilot and test commands in [the one-view protocol](protocol.md#one-view-pilot-and-evaluation). Then add the neural comparator and aggregate all 13 runs per take. The summary contains 14 readouts including the derived rejection variant. The additional upstream rejection row is derived from the original particle outputs.

```sh
python -m experiments.conv validate
python -m experiments.conv test
python -m experiments.report --trials work/trials --out work/recomputed
python -m experiments.withdrawal --run work/withdrawal --references work/trials --out work/recomputed
```

The validation command reloads the released, locally trained tensor arrays without pickle and checks the pilot decision on session 1002. To retrain independently, run `python -m experiments.conv pilot --out work/retrained`. The fit uses only pilot 1001. Training time is outside the online budget. Test commands always use the released weights. Report a new training experiment separately. Do not overwrite the released gates or weights to resolve a discrepancy.

```sh
python -m experiments.intervals
python -m experiments.validation
python -m experiments.windows
python -m experiments.endurance
python -m experiments.endurance_report --trials work/endurance --out work/recomputed
```

Use the [implementation timing procedure](protocol.md#separate-implementation-timing-check) for the optional C++17 run. The [position transfer test](protocol.md#position-transfer-with-a-matched-trajectory) uses disjoint trajectories and the frozen original models. Run `python -m experiments.sightlines` to check the top-view geometry.

Use the [two-visit protocols](second-view.md) and [sequential confirmation protocol](protocol.md#longer-replication-with-a-predictable-location) for the other studies. Only combine methods within their own study. Pilot decisions for a follow-up cannot revise the study that motivated it. The new observations in these commands are simulated draws.

## Stress the optical assumptions

The [finite-panel renderer](transport.md) and [two-family readout](families.md) use the same 144 test recordings. Match the profiles and input hashes before crossing their results. The original simulator stays unchanged. Verify the rule learned from eight pilot empty takes separately.

```sh
python -m experiments.transport_study pilot
python -m experiments.transport_study test
python -m experiments.transport_report --trials work/transport --out work/recomputed
python -m experiments.family_study pilot
python -m experiments.family_study test
python -m experiments.family_study report --reference work/recomputed/transport.jsonl.gz --out work/recomputed
python -m experiments.family_study check
```

A [spatial and temporal shift of the interfering return](interference.md) uses 16 further blocks. The expanded projection uses the frozen empty training directions. This study charges the full reference budget to both branches while explicitly preserving their common prefix.

```sh
python -m experiments.generalization pilot
python -m experiments.generalization test
python -m experiments.generalization report --out work/recomputed
python -m experiments.generalization audit
```

To vary only the previously acquired empty response, run the [independent cleared-scene comparison](renewal.md) in 16 further blocks. Each pair joins exactly the same wall and scene samples to one of two fresh empty acquisitions.

```sh
python -m experiments.refresh pilot
python -m experiments.refresh test
python -m experiments.refresh report --out work/recomputed
python -m experiments.refresh audit
```

The [whole-take risk study](episodes.md) uses a compiled, fixed-rate implementation. Validate it on the frozen 12-take subset before running 300 fresh simulated controls and 60 occupied takes.

```sh
python -m scripts.repeat_episodes work/repeated-episodes
python -m experiments.fast.episodes audit
```

For [the unannounced source comparison](pulses.md) the [pilot and full procedure](https://github.com/nazeeh111/HiddenLight/commit/45bdc7bb599a7e4e1fe15a7cc4bb23504424398b) precede the new test recordings.

```sh
python -m experiments.pulse_study pilot
python -m experiments.pulse_study test
python -m experiments.pulse_study audit
python -m scripts.onset
python -m scripts.check_onset work/check-onset
```

Use [the event-relative results](../results/onset.json) to examine unannounced interference at its actual start. The original pulse files inherit a fixed slot-76 split for the before and after fields. The principal comparison always uses the first 36 affected slots. The secondary file includes a timeline of eight earlier and 36 affected slots. The full direct check regenerates each recording and compares all 624 scores per exposure with an explicit matrix product, using the shared template builder and state recursion. It also computes the decisions after directly projecting every template onto the complement of the selected interference space. Use an empty output directory for a fresh run. The checker resumes previously completed blocks with matching archive and code identifiers.

The [joint hold and negative check](joint.md) recomputes the secondary counts using the published short, compiled and unknown-source trials, including the service time for each update. No new measurement is created.

```sh
python -m scripts.joint --out work/recomputed
diff -u results/joint.json work/recomputed/joint.json
```

## Read the files

| File under `results/` | Contents |
|---|---|
| `pilot.jsonl.gz`, `predictive-pilot.jsonl.gz` | Threshold trial rows and the eight fixed sequential pilot inputs |
| `initialization.json`, `secondary.json` | Selected upstream process messages, pre-entry pair and return-hold checks |
| `online.jsonl.gz` | One row per take and method with trial ID, input fingerprint, labels, decisions and measured durations. Match `seq` to the first 48 reference slots followed by the 242 scored samples. |
| `online.json` | Every method, scene subset, state count, time limit, radius check, paired room bootstrap and timing-by-background ablation |
| `fast.jsonl.gz` | Two deterministic readouts timed separately with a C++17 kernel. The [equivalence check](protocol.md#separate-implementation-timing-check) reuses the main observations. |
| `intervals.json`, `validation.json` | Original and follow-up noncausal results. Each row includes the fixed interval or its key. |
| `endurance.jsonl.gz` | Long holds and failure controls. Expand each span as state, reason, localization hit and run length. |
| `withdrawal.jsonl.gz` | Retrospective sequential filter on the original 80 takes, matched by input fingerprint to `online.jsonl.gz` |
| `predictive.jsonl.gz` | Sequential confirmation study with field names, paired outputs, probe scores, input identity and truth |
| `paired.jsonl.gz`, `tolerance.jsonl.gz` | Calibration blocks followed by test blocks, with action-specific hashes, candidates and raw scores |
| `episodes-check.json`, `episodes.jsonl.gz` | Agreement with Python on 12 prior recordings, then paired state runs, emitted positions, known hold coordinates and input hashes |
| `episodes-recheck.json` | Repeated decisions on the same 360 takes, including the digest of the original trace before adding the evidence check |
| `transport.jsonl.gz` | Four readouts of the same 144 synthetic optical exposures, with fitting cost and calibrated decision fields |
| `families-pilot.json`, `families-pilot.jsonl.gz` | Prior empty identities, projection, simulator and procedure digest, and all pilot decision rows |
| `families.jsonl.gz` | Four optical and nuisance combinations with diagnostic proposals and final decisions on the same finite-panel test inputs |
| `generalization.jsonl.gz` | 96 paired programs, matched prefixes, original and displaced illumination suffixes and two background projections |
| `refresh.jsonl.gz` | 96 matched reference pairs with identical wall and science samples under a persistent displaced source |
| `routes.jsonl.gz` | Twenty disjoint blocks with a stop near the training region, a rotated trajectory and an empty control |
| `sightlines.json` | Direct and indirect intersections for the survey and programmed target locations |
| `windows.json` | Matched setting changes with new exposures and explicit failed references |
| `pulse-pilot.jsonl.gz`, `pulse.jsonl.gz` | Prior-only detection statistics in pilots, matched native decisions, direction selections, timings and Python checks |
| `onset.json`, `onset-replay.json` | Event-relative counts, recognition at exit and change timelines, plus direct verification of every test and pilot update |
| `joint.json` | Same-setting hold, matched empty and exit checks, including a complete-block count across four panel and detector combinations |
| `training-replication.json` | Second training log and comparisons with the original network |
| `operating.json` | Positive and negative state totals and single-worker queue sensitivity on optical tests |
| `wire.json`, `virtual-uart.json`, `domain.json`, `upstream.json` | Serial compatibility, representation audit and published replay checks |

All compressed JSON Lines files can be read with `gzip.open(path, "rt")`. The online frame tuple is `seq, state, reason, x_m, z_m, radius_m, weight, score, wall_ms, cpu_ms`. Its truth tuple is `seq, present, x_m, z_m, event`. Missing positions remain null. The spread score in the upstream comparator and the neural output have different meanings from a Bernoulli existence weight.

The app tables come from the same checked summaries. Use `scripts.build_evidence` to reproduce the compact view with a SHA-256 identifier for each source report. The packaged HTML can be inspected locally without a server. Its charts never depend on an external service.

Within each comparison the same limits apply to identical test inputs. Timing comes from actual inference calls on a heavily shared host. The upstream initialization and network training are additional costs. Treat the stored timings as observations from that machine. For deployment, measure cold start, calibration, acquisition, inference, transfer and display on the intended platform.

## Rebuild the figures and article

```sh
python -m scripts.figures --out work/figures
python -m scripts.paper_numbers --out work/numbers.tex
diff -u paper/numbers.tex work/numbers.tex
python -m scripts.bundle_paper work/source.zip
```

See the [article build](../paper/README.md) for compiling the self-contained source. For optional JavaScript tests, install `@napi-rs/canvas` on a development machine and run `node scripts/controls_check.cjs work/HiddenLight.html` and `node scripts/overview.cjs work/HiddenLight.html work/replay.png`. These tests exercise controller events and rendering operations on native canvases. They cannot verify browser layout, permissions or USB acquisition.
