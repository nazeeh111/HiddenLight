# Reproduction protocol

## Evidence boundary

The first study uses count simulations, separate from the upstream replay and a future physical bench. No local legacy fixture with this project name or compatible raw recording was available. Four versioned recordings are included. The generator constructs the position and presence labels before drawing observations. No labels, event names, object identifiers or future samples enter the tracker. The unit tests change future frames and check the prefix.

## One-view pilot and evaluation

Run these commands from a checkout, after the [pinned upstream checkout](use.md#published-replay). Keep one native thread and one CPU worker per method. Upstream and neural comparisons are optional dependencies for full reproduction.

```sh
python -m pip install '.[test,upstream]'
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPL_IGNORE_SYSTEM_FONTS=1
python -m pytest -q
python -m experiments.bench pilot
python -m experiments.bench pilot --upstream ../consumer-nlos
python -m experiments.bench select > work/pilot-rebuilt.json
python -m experiments.consensus pilot > work/support-rebuilt.json
python -m experiments.bench test
python -m experiments.bench test --upstream ../consumer-nlos
python -m experiments.consensus test
```

Compare the two rebuilt files with [the fixed gates](../src/hiddenlight/thresholds.json) and [the column tests](../src/hiddenlight/consensus.json). The test path reads the shipped decisions. It checks the digest of the design and code and never optimizes on the test outputs. Pilot selection excludes measured run time, which depends on contention. Record it independently. Run a single method with `--only guarded` if desired. Existing trial files are checked before reuse. Select a new `--out` directory for a fresh timing run. The upstream comparison loads a large precomputed table and can take much longer than the local methods.

The fixed [trial list](../experiments/design.py) uses two pilot and eight disjoint test room–object–session blocks, each with five programmed background changes and matched stop/empty takes. Pilot identifiers do not recur in testing. The test blocks share four room and four object parameters in a balanced incomplete crossing. These are synthetic groups, not independent physical rooms. Each take has 24 wall and 24 independently designated empty samples before 242 scene slots at 25 Hz. The stationary interval is scene slots 46–149, or 4.16 s. Entry starts at 12, exit at 164 and return at 193. Only the simulator knows that schedule.

All position searches use at most 625 spatial candidates per frame, identical samples and a shared 40 ms deadline. Calibration and preprocessing are reported separately where they occur before scoring. Pilot selection maximizes within-15 cm coverage subject to at most 1% of known-empty slots receiving a position and a 90th percentile emitted-position error of at most 15 cm. Infeasible pilots fall back to the least false output and are flagged. The default instrument additionally prefers zero observed pilot false positions. Threshold grids and all pilot scores are published. Neither a pilot zero nor a quiet frame proves physical absence.

The benchmark counts every known positive, including absence decisions, losses, skips and abstentions. A localized hit must be within 15 cm. Timely coverage also requires the position by 40 ms measured wall time from inference start. Report the 95th percentile wall and process time separately. A method qualifies at all limits only if it passes the false, error and 95th percentile latency criteria. Late false positions are still charged. This measures local computation, not acquisition-to-display latency. No accuracy ranking is justified between methods failing different constraints.

| Method | Role |
|---|---|
| Upstream | Actual pinned root particle filter and preprocessing with a shared search plane, survey and 625 particles. Also examine a pilot spread rejection rule. No native absence state. |
| `particle` | Resampled Bernoulli filter with a separate null atom and uniform births. |
| `grid` | Deterministic grid version with local diffusion and global births. |
| `ema`, `gated-ema` | Continuous or low-existence-only updates of the histogram background. |
| `guarded` | Grid filter requiring observed displacement before retention. |
| `nominal`, `fixed`, `nominal-fixed` | Matched 2 × 2 ablation with guarded. Per-zone versus one rounded delay crossed with projected versus fixed background. The same reference budget and guarded threshold apply. |
| `consensus`, `grid-check`, `particle-check` | Verify a proposed position after every single-column deletion. Reproject after deletion. Each uses its pilot support threshold. |

The temporal CNN comparison uses the [DENALI architecture](https://github.com/NikhilBehari/denali/blob/098416a8a237afe07496bfbd41bb3f6c7ef4039c/benchmark/main_table/models.py) as a design reference. It uses 16 direct-aligned late-bin channels plus a delay coordinate, a new presence head and a three-frame trailing average. It learns only on pilot session 1001 and selects its emission threshold on 1002. No original weights, restricted data or test labels are required for training. Training and its additional supervision are outside online inference and must be reported. This is not a reproduction of the original 3 × 3 benchmark.

## Upstream replay

Use an isolated trusted copy of the exact revision. The original reconstruction code reads NumPy objects with pickle. The runner refuses a dirty input tree or a changed file set. Run once in an unused upstream output directory.

```sh
python -m experiments.reproduce ../consumer-nlos
python -m experiments.reproduce ../consumer-nlos --collect --out work/recheck.json
```

The paper scripts use seed 42 and 1,000 particles, independent of the matched resource experiment. The [numerical receipt](../results/upstream.json) records input Git trees, versions, array shapes, finite outputs and numerical hashes. The ST tracking files contain processed histograms and recorded particle clouds. The camera-localization inputs also supply camera depth. None provides the independent position and presence needed for scoring retention. The AMS reconstruction uses files 1 through 36, with the upstream script skipping file 0. Its projection was checked separately. Both original AVC files were empty on the test Mac despite successful script exits. The fallback renders the saved particles with MJPEG, then decodes every frame. It changes no inference output.

## Identical observations

Use `simulate("ambiguous")` and `simulate("impostor")` with the same seed for a static-onset pair, or `carry` and `replace` for an already witnessed track. The latter replaces the object at scene slot 100 with a background producing the identical response. The recordings are byte-identical, while the labels disagree. Detection of either class cannot resolve the other from those data alone. These stress tests are not folded into the ordinary background suite.
