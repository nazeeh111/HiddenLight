# Does an entire empty take stay clear?

A pooled count can hide short false tracks in every recording. In the [first 24 long controls](../results/predictive.json), the default tracker emitted at least once in all 24. The stricter tracker emitted in none. Even under independent trials, zero events in 24 empties admits an upper 95% endpoint of 11.7% per take. This motivates a fresh, fixed-size simulation. No parameter of either tracker changes.

## Design set before the run

Take blocks 301–600 of [the cycling generator](../experiments/endurance.py), without overlap with the 24-block study. In every block, acquire one empty take with the same programmed step, sinusoid, moving component and changing affected column. This gives 75 draws per possible starting column. In blocks 301–330, include matching occupied takes at both 65% and 100% of nominal amplitude. This fixed subset measures the cost in missed targets. Pair the lighting and the two reference acquisitions within a block. Keep those samples out of the inference score until their prescribed arrival. The two methods share a proposal and each receives the same measurement budget. No threshold, stopping rule or hold interval depends on an outcome.

Each take contains 24 wall and 24 empty reference samples at 25 Hz, then 1,546 scene slots. An occupied take begins with 12 empty slots, enters over 34 slots and holds for 1,500 slots, or one minute. No departure is included here. Count every false position, including one isolated estimate. The primary failure event is **any position during a wholly empty take**. Report early empty errors on occupied takes separately. Report unbroken holds, position hits within 15 cm, longest gaps, and the number of matched blocks satisfying both at least 90% localized stationary slots and no output during the empty control. The last threshold defines a summary measure only.

The first aggregation implementation indexed both holds by room. Review caught the collision before an aggregate was computed. We stopped that partial run, added a regression with opposite outcomes for the two strengths, repeated the numerical cross-check and started again in a new directory. The emission code, thresholds, episode allocation and statistic definitions were unchanged. Only the restarted evaluation counts.

## Statistical scope

For each method separately, let X be the number of empty takes with an emission and n = 300. Let p denote the mean event probability over the design. Assume independent simulation draws across blocks. For a measured proportion q = X/n below p, the probability of seeing at most X failures is bounded by

```text
exp(−n D(q || p)),   D(q || p) = q log(q/p) + (1−q) log((1−q)/(1−p)).
```

This follows from the exponential moment of a sum of independent indicators. For a fixed negative tilt, the log of a Bernoulli moment is concave in its success probability. The moment is therefore bounded by that of n common-risk trials with mean p. Optimizing the exponential bound gives the displayed expression. Invert it at 0.05 for a one-sided, pointwise upper endpoint. The endpoint is 1 when every take fails. At zero events the expression reduces to 1 − 0.05^(1/n), approximately 0.994% for 300. This sample size allows the stated model to clear a 1% upper limit if all 300 empties stay clear. No independence of consecutive frames is assumed. This does not control unknown clutter, hardware, multiple choices of method or repeated runs selected after inspecting outcomes.

## Independent implementation check

The [C++17 extension](../experiments/fast/confirm.cpp) processes only intact simulated takes. It shares the verified grid update and adds the predictable probe, accumulation, resets and separate history of supported estimates. The wrapper groups calls to save interpreter overhead. It exposes no following frame to the current computation. It makes no timing claim.

Before opening these blocks, compare it to the original Python decisions in blocks 81, 92 and 104, all four cases each. Require the same input identity, every decision state and every 15 cm hit classification. Check the maximum discrepancy in location, radius, probe position, accumulated evidence and probe support is below 0.0001 in the corresponding units. Stop if a profile, sample or equivalence check fails. A comparison on 12 prior takes cannot certify equivalence on every possible input. Report this as an experiment with the native implementation.

## Reproduce

Run from a checkout with the [one-thread environment](reproduction.md#host-and-dependencies). The check and test require a C++17 compiler on macOS or Linux. The last command needs only NumPy and the released traces.

```sh
python -m scripts.repeat_episodes work/repeated-episodes
python -m experiments.fast.episodes audit
```

The first command cross-checks the local compiler and writes a local equivalence receipt before running any new episodes. Use a fresh directory for each toolchain. It never replaces the published receipt. The second command checks the published arithmetic.

The trace stores paired state runs followed by a sparse table of emitted coordinates. Each run contains the ordinary state index, the stricter state index and the number of consecutive slots. Coordinates use zero-based scene indices. If the stricter rule emits, its coordinates are identical to the corresponding proposal. The true position is stored once for the hold and explicitly for entry. Unknown or invalid input aborts this special-purpose experiment. The instrument's general error handling is separate.

## Whole-take result

The [native trace summary](../results/episodes.json) covers 300 wholly empty recordings. The ordinary motion and column rule emitted at least once in 283, with 6,586 positions in 463,800 slots. Sequential confirmation emitted in none. Across this fixed simulation distribution, the one-sided upper endpoint for the sequential rule is 0.994% per 61.84-second empty take. The experiment cannot estimate the risk after an exit because no target departs in this design.

| Readout | Strength | Held hits / 45,000 | Uninterrupted / 30 | Joint successes / 30 | Median longest interruption |
|---|---:|---:|---:|---:|---:|
| Motion and columns | 65% | 27,517 | 0 | 0 | 5.84 s |
| Sequential | 65% | 25,632 | 0 | 3 | 6.24 s |
| Motion and columns | 100% | 40,069 | 2 | 1 | 0.22 s |
| Sequential | 100% | 39,384 | 2 | 18 | 0.30 s |

The joint criterion allows interruptions while requiring at least 90% of the hold within 15 cm and an entirely clear matched empty take. Two strong-signal holds satisfied the stricter uninterrupted requirement under sequential confirmation. A clear empty control says little about weak reflectors. See [the exact decision runs](../results/episodes.jsonl.gz).

## What did the repeat verify?

We repeated all 360 simulations with the same seeds, schedule, numerical kernels and decision thresholds. This adds **no new independent takes**. The [original archive](https://github.com/nazeeh111/HiddenLight/commit/2818998206bfc640fe47d60d8d3142a3de0eeb01) already recorded states and positions. A check of only the largest accumulated score in each take could miss a spurious confirmation at a different frame. The new archive pairs each of 80,357 emitted proposals with its accumulated score and the grid index selected on the preceding update, using −1 for no proposal. The decoder checks the score threshold and displacement for that exact decision and derives the target program from the block seed.

All earlier fields apart from the procedure identifier matched, including input hashes, reference labels, paired decisions, positions and aggregate outcomes. The [comparison receipt](../results/episodes-recheck.json) covers all 556,560 scene frames. The [archive verifier](../scripts/verify_results.py) checks the new evidence and reconstructs the digest of the original decompressed file. The [earlier grouping correction](https://github.com/nazeeh111/HiddenLight/commit/4c289ab) preceded both full runs.

## Replay a matched pair with full histograms

The [one-minute recording bundle](https://raw.githubusercontent.com/nazeeh111/HiddenLight/v0.1.0/downloads/HiddenLight-minute.zip) uses block 301 at nominal strength. This is the first scheduled pair. The following commands regenerate the source histograms and recorded settings from the released simulation program, check their hashes, replay the sequential filter in Python and compare all states and 15 cm classifications with the archived native decisions.

```sh
python -m scripts.replay_pair work/first-minute.zip
unzip work/first-minute.zip -d work/first-minute
hiddenlight replay work/first-minute/hold/recording.hlz --method predictive
hiddenlight replay work/first-minute/empty/recording.hlz --method predictive
```

Choose a block from 301 to 330 with `--block`, a signal strength with `--strength 65` or `--strength 100`, and the original filter with `--method consensus`. Use a new output filename. In each directory the `program.jsonl` file supplies simulated labels separately from the source recording. Match them to `tracks.jsonl` on frame number and timestamp. In the local app open the enclosed recording and choose **Compare rules** to see both methods.

In block 301 the sequential filter scored 1,124/1,500 stationary hits and 0/1,546 false positions in the matched empty control. This pair falls short of the 90% joint target because of missed or inaccurate estimates. Compare the same block in **Results → One-minute pairs**.
