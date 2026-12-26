# Can a good hold and a clear control occur together?

A high fraction of stationary hits and a low fraction of false positions can come from different rooms. This additional analysis asks for both properties in the **same** simulated setting. It also counts errors after a target leaves. It supplements the [first experiment](protocol.md), [one-minute check](episodes.md) and [unannounced change study](pulses.md). It changes no model or primary endpoint.

## Rule and scope

This is a secondary analysis. The short-stop results and the unannounced-change pilots were already known. The new source study was running when this rule was specified, before examining its test outcomes. We reuse the 90% threshold from the one-minute study, add a separate check on every negative frame of the occupied take and keep the matched control mandatory. This descriptive check gives no confidence guarantee.

For each paired setting and readout, ask the following in order.

1. Did the method locate the object within 15 cm on at least 90% of the first stationary interval? That requires 94 of 104 frames on the short course or 69 of 76 on a finite panel. Withheld positions, lost tracks and absences are misses.
2. Did the matched wholly empty scene have **zero** reported positions? Count even one isolated report.
3. Did the occupied take also have **zero** reported positions whenever the object was absent? Include pre-entry and the entire interval from exit to the next entry or recording end. A late false report still fails.

Report the cumulative number clearing each step. Also count intervals passing all three with every held position correct. Repeat the 90% joint count requiring each credited hit to finish within 40 ms, first using measured service times, then a single-worker first-in-first-out model starting with no delay per take. Both retain all negative errors. Only scene updates enter those timing calculations. These diagnostic counts cannot waive a failed pooled timing, error or false-track limit.

## Units of comparison

- For the 40 short pairs, show the original Python arms and both compiled readouts separately. Match by session and drift. Summarize the five backgrounds without interpreting their shared room draws as independent. Exclude the second hold from the positive requirement, as in the primary analysis. Include all negative slots through the return.
- For the unknown source, compare all five readouts over 40 new blocks. Each block uses two detector models. Within a detector, retracing and diffuse targets share **one** empty control. There are 160 target-control comparisons and 80 distinct controls. Report a stricter block count requiring **all four** comparisons to succeed, also grouped by change schedule and brightness. The complete hold counts, including slots before the event. The separate 36-frame post-onset endpoint is unchanged.
- The one-minute study has no exits and no per-update timing measurement. Its [published joint endpoint](episodes.md#whole-take-result) uses its own original definition and remains separate.

The unit of replication is never an individual frame. A failed check does not identify a cause by itself. Review the underlying hold errors, empty controls and post-exit reports separately.

## Results on the same recordings

The [scoring rule](https://github.com/nazeeh111/HiddenLight/commit/cc6786176561e051cdf460f89882b2ab59206618) was saved before these totals were computed. The first three columns are cumulative. On time and queued each add their own deadline to the third column. No estimate is retroactively filtered out. Numbers are counts of settings except where blocks are specified.

| Readout | Hold ≥90% | Also clear control | Also clear exit and pre-entry | On time | Queued |
|---|---:|---:|---:|---:|---:|
| Short, compiled motion and columns / 40 | 39 | 39 | 32 | 28 | 11 |
| Short, compiled grid and columns / 40 | 39 | 5 | 3 | 3 | 0 |
| Panels, fixed / 160 | 85 | 41 | 36 | 27 | 8 |
| Panels, expanded / 160 | 81 | 51 | 46 | 30 | 6 |
| Panels, contrast / 160 | 99 | 98 | 74 | 50 | 17 |
| Panels, checked level / 160 | 116 | 115 | 106 | 63 | 21 |
| Panels, checked contrast / 160 | 118 | 114 | 110 | 69 | 11 |

On short recordings, the compiled grid with column checks had the highest pooled timely coverage under the three limits. It also produced 83 false positions spread over 35 wholly empty recordings. The motion rule emitted in none of those controls. All 19 of its false positions followed a departure in eight occupied takes. Under that rule, all eight settings in each of quiet, ramp and step passed the joint test before timing. Seven of eight passed under sweep, and one of eight under localized interference. The four rooms and eight sessions recur across conditions.

On panels, the checked contrast passed all four comparisons in 13 of 40 blocks, including just 1 of 20 at the lower incident brightness and 12 of 20 at the higher level. The checked level passed all four in 10 blocks. **No panel method passed all four comparisons within the modeled queue in any block.** The corresponding short and optical experiments have different samples, motion, holding times and computing loads.

Open **Results**, select **Compiled timing** and set **Score** to **All pairs**. Choose **Local interference** to see the failure concentrated in one condition. In **Unannounced source**, choose **All blocks** or a single brightness and source schedule. Switch on the backlog model to see its effect on the deadline column. The [complete results](../results/joint.json) include all 14 short Python readouts, their grouped counts and individual pairs.

Run following the [reproduction guide](reproduction.md) with the released traces.

```sh
python -m scripts.joint --out work/recomputed
diff -u results/joint.json work/recomputed/joint.json
```
