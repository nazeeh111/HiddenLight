# Reproduction protocol

## Evidence boundary

The first study uses count simulations, separate from the upstream replay and a future physical bench. No local legacy fixture with this project name or compatible raw recording was available. The four original demonstrations are outside evaluation. Two further examples are exact copies of a selected test pair from session 2011 with a localized change, released for diagnosis after scoring. The generator constructs the position and presence labels before drawing observations. No labels, event names, object identifiers or future samples enter the tracker. The unit tests change future frames and check the prefix.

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

The fixed [trial list](../experiments/design.py) uses two pilot and eight disjoint test room–object–session blocks, each with five programmed background changes and matched stop/empty takes. Pilot identifiers do not recur in testing. The test blocks share four room and four object parameters in a balanced incomplete crossing. These are synthetic groups, not independent physical rooms. The 12 pre-entry scene samples and the references are shared within each pair. These repeated opportunities are charged to both takes. They do not give independent evidence. Each take has 24 wall and 24 independently designated empty samples before 242 scene slots at 25 Hz. The primary stationary interval is the first stop, scene slots 46–149, or 4.16 s. A secondary [return-hold check](../results/secondary.json) separately counts slots 219–241. For the instrument these yield 873/920 within 15 cm and two entirely missed return holds. Together the two holds have 5,017/5,080 hits. Entry starts at 12, exit at 164 and return at 193. Only the simulator knows that schedule.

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

The crossed calibration and background rows share a weight threshold of 0.9999. Changing the delay origin can change the late gate and the pose diagnostic. The column-confirmed policies use 0.5. Their contrast with the unconfirmed filters changes multiple choices.

The temporal CNN comparison uses the [DENALI architecture](https://github.com/NikhilBehari/denali/blob/098416a8a237afe07496bfbd41bb3f6c7ef4039c/benchmark/main_table/models.py) as a design reference. It uses 16 direct-aligned late-bin channels plus a delay coordinate, a new presence head and a three-frame trailing average. It learns only on pilot session 1001 and selects its emission threshold on 1002. No original weights, restricted data or test labels are required for training. Training and its additional supervision are outside online inference and must be reported. This is not a reproduction of the original 3 × 3 benchmark.

The CNN timer includes feature computation, network inference and smoothing. It excludes the final coordinate conversion, decision threshold and spread assignment. The upstream rejection row inherits the upstream times, excluding the spread cutoff. Both already missed the 40 ms p95 criterion. These are optimistic timing boundaries. We preserve the [two upstream process excerpts](../results/initialization.json) separately. The first process checked 64 takes. The resumed process validated those same files before loading the upstream model for the remaining 16. The full timing comparison is limited by host scheduling.

## Upstream replay

Use an isolated trusted copy of the exact revision. The original reconstruction code reads NumPy objects with pickle. The runner refuses a dirty input tree or a changed file set. Run once in an unused upstream output directory.

```sh
python -m experiments.reproduce ../consumer-nlos
python -m experiments.reproduce ../consumer-nlos --collect --out work/recheck.json
```

The paper scripts use seed 42 and 1,000 particles, independent of the matched resource experiment. The [numerical receipt](../results/upstream.json) records input Git trees, versions, array shapes, finite outputs and numerical hashes. The ST tracking files contain processed histograms and recorded particle clouds. The camera-localization inputs also supply camera depth. None provides the independent position and presence needed for scoring retention. The AMS reconstruction uses files 1 through 36, with the upstream script skipping file 0. Its projection was checked separately. Both original AVC files were empty on the test Mac despite successful script exits. The fallback renders the saved particles with MJPEG, then decodes every frame. It changes no inference output.

## Identical observations

Use `simulate("ambiguous")` and `simulate("impostor")` with the same seed for a static-onset pair, or `carry` and `replace` for an already witnessed track. The latter replaces the object at scene slot 100 with a background producing the identical response. The recordings are byte-identical, while the labels disagree. Detection of either class cannot resolve the other from those data alone. These stress tests are not folded into the ordinary background suite.

## Additional stress test

Use `python -m experiments.endurance` after the one-view gate freeze. Six new room and object draws (41–46, seeds 44041–44046) have 60-second holds at 35%, 65% and 100% of the generator return scale, plus a matched empty control. A new independent Poisson component models a sinusoidal level, recurring step, traveling late return and a moving affected column. All four conditions pay the same acquisition cost. No adjustments are made to the thresholds.

The preselected readouts are consensus, the column-checked Bernoulli particle filter and the continuously adapting background. Score sustained coverage, conditional continuity, longest interruption, time to first missed localization and the fraction of each ten-second period localized. A single miss breaks continuity. A miss at the start counts immediately. Also record short loss and recovery trials and the two exactly coupled semantic controls. The short trials use the original step schedule. Stress cells are descriptive and separate from the primary matched comparison.

## Offline intervals and a disjoint follow-up

Run `python -m experiments.intervals` for the original projected mean on frames 124–172 (inclusive). The 49-frame interval is fixed by the experimental schedule before calling the estimator. It uses future samples. Compare [the recorded outcomes](../results/intervals.json) separately from the online decisions. All eight localized-interference empty trials yielded false peaks. We retained these failures.

That observation motivated a second estimator which repeats the projection and variance normalization on every grid point after omitting each of the four sensor columns. The score at each point is the minimum of the four contrasts. Only then is the strongest point selected. Both methods use the same interval, finite-reference scaling and threshold of 6. The original projected method remains available with `--estimator projected`. The follow-up uses fresh rooms and objects 61–68, five nuisance conditions and the two scene types per block, yielding 40 positive and 40 negative trials. The original 80 trials are excluded from the follow-up. Run `python -m experiments.validation`.

## Longer replication with a predictable location

An empty 60-second stress control produced false reports. This led to a separate test of a stricter rule. A previous estimate must predict the next frame. The original pilot, trials, thresholds and reported errors stay in place.

Use the previous spatial mode if the previous existence weight reached 0.5. Before the new observation, this fixes the point for a second column test. Divide the weakest column-deletion support at that point by 1.5, multiply by two and subtract two. Cap this increment at six. Accumulate from zero, clipping to the interval from zero to `log(10000 / 0.01) + 4`. Reset on a missing probe, timing fault, invalid reference, low current weight or mode jump above 12 cm. Publish only if the original consensus rule also publishes, the score reaches `log(10000 / 0.01)`, and the current estimate lies within 12 cm of the probe. No aspect of the new readout changes the proposals.

Under a conditional exponential moment bound on a clean column test in every empty frame, multiplying the corresponding exponential increments from any fixed start gives a nonnegative supermartingale. Maximizing over at most 10,000 start times motivates the boundary. The assumption is unverified for both physical devices and simulations with a reused noisy reference. The score is not an occupancy probability, and the argument cannot protect against removal of an object after a genuine entry.

Use two pilot blocks 71 and 72 as implementation checks. The parameters were fixed analytically before running them. Freeze the code and pilot counts before opening the new data. The 24 new room and object pairs 81–104 each have an empty long run, holds at 65% and 100% of the nominal return and the short step-change entry, stop, exit and return sequence. For long cases reuse the 60-second protocol with fresh draws. Alternate execution order of the two estimators. Use identical inputs, one native CPU thread and the main error, false-position and latency limits. Estimate paired differences by resampling 24 complete room and object blocks with replacement 5,000 times (seed 8231). Count both empty slot errors and the fraction of pure empty takes containing any emission. All trials including the follow-up use the fixed 25 Hz sample clock.

```sh
python -m experiments.predictive pilot
diff -u results/predictive-pilot.json work/predictive/pilot.json
python -m experiments.predictive test
python -m experiments.predictive_report --trials work/predictive --out work/recomputed
```

## Counterfactual acquisition windows

The [representation check](../results/domain.json) compares the 475 published, processed arrays to the two demos passed through the pinned upstream preprocessing function. Run `python -m experiments.domain_check ../consumer-nlos` to repeat it. A nonzero delay index has at least one nonzero zone value somewhere in the series. For each nonzero frame divide the whole array by the sum of its absolute entries, then take the L1 distance between consecutive normalized arrays. This diagnostic cannot identify the cause of any difference. In particular the default in upstream `config.py` is not evidence for the settings used to record the paper data.

This mismatch motivated a separate simulation sweep. Before running it we fixed the acquisition starts at 8, 12, 16 and 30 and the room and object identifiers at 121–128. For each identifier generate an entry–stop–exit–return and an empty level-step control at every setting. The forward simulator draws new count histograms under each timing window with common random seeds to match trajectories. The reference budget, sample clock, delay increment and estimator stay fixed. Report rejections, stationary coverage, total localization counts and empty errors at the released operating point. Keep the full denominators if calibration fails. These tests evaluate compatibility of this estimator with a simulated window. They cannot establish performance of the original upstream tracker on its own hardware. Run `python -m experiments.windows`.

## Reading the long holds

Use `python -m experiments.endurance_report` to check [all 54 traces](../results/endurance.jsonl.gz) against their [summary](../results/endurance.json). To pack your own run add `--trials work/endurance --out work/recomputed`. Each span encodes the state, reason, within-tolerance indicator and run length. An interruption lasting one sample breaks continuity.

| Readout | 35% return | 65% return | 100% return | False positions in six empty takes |
|---|---:|---:|---:|---:|
| Motion witness and column checks | 1,966 | 6,064 | 8,731 | 184 |
| Particle filter and column checks | 2,082 | 6,216 | 8,518 | 223 |
| Continuously adaptive mean | 82 | 171 | 165 | 1,917 |
| Opportunities | 9,000 | 9,000 | 9,000 | 9,276 |

These are localized stationary slots under the combined background changes. In the default readout every empty take had at least one false position and each individual false run lasted at most two frames. None of the six holds was uninterrupted even at full strength. The result supports checking both event-level and slot-level risks.

For the identical-input controls, the default emitted 127 times in 1,380 static-onset slots and 852 times in all 852 slots after the matched replacement. If the original target stays, those 852 reports are accurate. If it leaves and its return is reproduced exactly by new clutter, all 852 are false. The labels are different while the input digests and state traces match.

## Separate implementation timing check

On the loaded evaluation machine, the default Python estimator spent far less process time than elapsed time per decision. This motivated a second timing run. This study reuses the 80 main recordings, with no new statistical test set. Its purpose is to check implementation equivalence and execution cost. It cannot add independent observations or change the original timings.

We selected two deterministic projected-grid filters, the motion witness with column confirmation and the grid with column confirmation alone. Both passed the spatial limits in the main simulation. These are the two confirmed readouts sharing a deterministic transition and the same proposal cutoff. Preserve the frozen support cutoffs of 2 and 2.5. Run the same 625 candidates with one native CPU thread and alternate which readout executes first across cases and backgrounds. Process one slot per call. There is no batch of future observations.

The [C++17 implementation](../experiments/fast/grid.cpp) reuses the Python calibration and template construction. It removes temporary arrays for already typed signed inputs, accumulates inner products across 16 lanes, skips radius computation when the proposal cannot pass and sorts only neighbors within the 18 cm radius limit. The latter gives the same accepted quantile when at least 90% of the mass lies within that distance. It must still reject an unsupported proposal. The readout accepts only the intact fixed-rate simulation design. Use the original instrument for arbitrary recordings, gaps, sensor movement, real acquisition and fault recovery.

Report all slot states, emitted coordinate and radius differences, changes to the 15 cm hit criterion, pooled and per-take timing, and missed deadlines. Require identical state and hit classifications and maximum coordinate and radius discrepancies within 0.1 mm before interpreting the timing run as an equivalent readout. Keep all differences in the report. The timing interval includes the Python input checks, foreign function boundary and creation of the returned numerical row. Compilation, reference fit, pretty-printing, acquisition and display are outside it. Record setup cost separately. Compare projected-grid timing within this run. Host scheduling and the change in implementation prevent attributing a timing difference across runs to the estimator alone.

Use a C++17 compiler on macOS (Clang) or Linux (c++). Run from the checkout with the single-thread settings above. The code compiles into a fresh directory inside the chosen output folder. No prebuilt native library is distributed.

```sh
python -m experiments.fast.run
python -m experiments.fast.report --trials work/fast --out work/recomputed
```

By default the comparison reads the original Python traces under `results/`. To use your own complete checked grid runs, append `--references work/trials`. Rerun with a fresh output folder and record the compiler, CPU, concurrent load and wall time. Running `python -m experiments.fast.report` checks the stored cross-implementation comparison without compiling anything.

## Retrospective check after exit

The 19 false positions of the motion and column rule in the main study all occurred after exit. Apply the frozen predictive readout to the same 80 takes. This is a diagnostic after seeing the outcomes. It supplies no fresh trials or post-exit probability bound. The [commands](reproduction.md#recompute-the-comparisons) compare every frame to a proposal from the same input. The [event log](../results/withdrawal.json) reports elapsed slots since exit and distance from the last true position. Count 29 post-exit slots per positive take. Include the short gap before the return. Keep the separate 24-block predictive experiment as an independent test of its own design.

## Position transfer with a matched trajectory

The first set of stops varies by less than 4 cm from a common centre, inside the localization tolerance. Good coverage there may reflect a learned location prior. This motivated a separate falsification test with no adjustment of scores, weights, thresholds or sensor settings. The selected estimators are the motion and column readout, the checked grid and particle filters, and the adapted learned model. This follow-up tests spatial transfer only.

The [trajectory study](../experiments/routes.py) uses 20 additional independent room, object and session parameters 151–170. For each, draw a new reference and three matched takes with the same reference exposures and background program. One is empty. The other two have identical presence, timing and signal parameters. They follow the same arc, rotated rigidly around the wall origin for the second take. The representation of the old trajectory is restored before any inference. Smoke tests on 139–140 are outside this evaluation.

Use the five original backgrounds twice per direction. Start entry on slots 12–25 and traverse 10.25° with a cubic ease curve in 18–24 slots. Hold 120 slots, reverse the traversal and leave. The first stop lies within 6 mm of (0.84, 0.69) m. For the other, rotate by +14° to +22.5° or −12.5° to −11.5°. The radial distance from the wall origin stays identical at every paired slot. The distance from individual wall spots and the set of visible paths can change. We verify the full trajectory relation, visibility and that the shifted stop falls outside 15 cm of the old centre. Every histogram is redrawn. The control is never scored twice.

Compare localized slots of 2,400 in each stop condition, positions still emitted near the original centre, pure empty take errors, pooled error and timing under the original limits. Charge 24 wall and 24 empty references to each of 60 takes. Bootstrap the paired retention change by sampling the 20 whole blocks 10,000 times with seed 9137. A fixed location at the old centre can pass every original stationary slot and none of the rotated ones. It is an illustration of the spatial prior and has no valid presence test.

```sh
python -m experiments.routes
python -m experiments.route_report --trials work/routes --out work/recomputed
```

### Recorded implementation and clock results

On the same 80 simulated takes the two compiled filters matched every one of 38,720 Python states. Each maximum coordinate and radius discrepancy was below 0.000001 m. The [timing summary](../results/fast.json) and [all implementation outputs](../results/fast.jsonl.gz) are separate from the original estimator runs.

| Readout | Timely hits / 8,040 | Stationary hits within deadline / 4,160 | False positions / 11,320 | Error p90 | Service p95 | Takes passing service p95 / 80 |
|---|---:|---:|---:|---:|---:|---:|
| Motion + columns | 6,522 | 3,953 | 19 | 7.01 cm | 35.69 ms | 47 |
| Grid + columns | 7,364 | 3,904 | 100 | 7.23 cm | 39.26 ms | 42 |

Both readouts met the pooled limits in this timing run. All 19 motion-gated false positions occurred after exit. That is 1.64% of the 1,160 post-exit slots, even though there were no positions in the 40 wholly empty takes. For the checked grid, 83 of 100 false positions occurred in wholly empty takes, 15 after exit and two before entry. Zero errors in an empty example cannot certify safe operation.

**Additional queue simulation.** Keep every input. Set the delay at each step to the measured wall service interval plus the positive part of the previous delay minus 40 ms. Reset at take boundaries. With periodic arrivals and a single first-in first-out worker, estimated p95 delays rise to 211.9 and 200.7 ms. Timely localization falls to 5,824 and 6,495 slots respectively. The queue uses measured intervals from back-to-back replay. Scheduling under a live clock, device buffering, data transfer and display remain unmeasured.
