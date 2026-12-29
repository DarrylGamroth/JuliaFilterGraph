# Progressive RTC service limit on SDK 5

[JuliaFilterGraph #82](https://github.com/DarrylGamroth/JuliaFilterGraph/issues/82)
asked where this connected graph saturates on the isolated workers of
`rtc`. With two rows per block, the original placement and 200 µs
readout, **2,700 Hz was
the highest tested rate with complete delivery in every trial**. At
2,800 Hz one trial lost seven frames. Commands already missed their
period at 2,200 Hz. These are observations for this workload and host,
not guaranteed limits.

At 4,000 Hz the main cost was the time **between** Julia callbacks.
Putting the command and graph loops on separate polling cores recovered
full delivery in two 10,000-frame trials. Most commands still took longer
than 250 µs. Keep the [qualified 500 Hz target](QUALIFICATION.md) and
treat 4,000 Hz as an overload probe for this two-row configuration.
The later [block-size sweep](BLOCK_SIZE_SWEEP.md) met every 4,000 Hz
deadline with eight rows per block on both CPU and CUDA. No production
defaults changed.

## Fixed-schedule sweep

Each pair shows trials A and B in order. Counts cover the probe cohort,
including commands that arrived after the rate changed. A late command
arrived more than one integer frame period after its nominal first row.
A rejection has no command and never counts as late.

| Hz | Offered per trial | Commands | Rejected | Late | Strict gate, entire run |
|---:|---:|---:|---:|---:|:---|
| 1,500 | 1,000 | 1,000 / 1,000 | 0 / 0 | 0 / 0 | pass / pass |
| 2,200 | 1,000 | 1,000 / 1,000 | 0 / 0 | 2 / 2 | pass / pass |
| 2,500 | 1,000 | 1,000 / 1,000 | 0 / 0 | 5 / 0 | pass / pass |
| 2,700 | 1,000 | 1,000 / 1,000 | 0 / 0 | 23 / 0 | pass / pass |
| 2,700 | 10,000 | 10,000 / 10,000 | 0 / 0 | 18 / 0 | pass / pass |
| 2,800 | 1,000 | 993 / 1,000 | 7 / 0 | 346 / 342 | fail / pass |
| 2,900 | 1,000 | 999 / 926 | 1 / 74 | 397 / 926 | fail / fail |
| 3,000 | 1,000 | 941 / 975 | 59 / 25 | 941 / 975 | fail / fail |
| 4,000 | 1,000 | 690 / 674 | 310 / 326 | 690 / 674 | fail / fail |

The longer 2,700 Hz trials had p99 latencies of 354,866 / 355,203 ns
and maxima of 644,920 / 363,305 ns against a 370,370 ns period. The
highest tested probe rate with zero late commands in both trials was
1,500 Hz. The sweep leaves the interval up to 2,200 Hz unresolved.

At 4,000 Hz the source offered 32,000 row blocks in 250 ms. It published
22,037 / 21,537 inside the window and 22,080 / 21,568 eventually.
Only 688 / 673 commands arrived inside the window, equivalent to
2,752 / 2,692 commands/s. None met its own 250 µs period.

### Overload and recovery contract

The [source](scripts/julia_progressive_rtc_latency_client.c#L655-L677)
reserves all 32 rows at the first row of a frame. With more than 32
reservations outstanding, it rejects the entire new frame before
publication. Publication releases one reservation. Unavailable dequeues
retain the FIFO head. The 64-row limit, open-loop deadlines and two-second
drain grace apply across rate changes. Admission has no deadline guarantee.
Rejections fail `--require-success` even when `--require-admitted-work`
passes. A late command alone does not fail either gate.

All baseline recovery phases delivered 1,000 commands except the two
4,000 Hz runs, which each delivered 999. In A, 43 prior rows were still
unpublished at the nominal boundary and the source rejected sequence
1102. In B it admitted 1102. Later, callback starts for offsets 32 and
34 of sequence 1116 were 4.361 ms apart. Commands 1116 and 1117 took
4.850 and 3.369 ms, and 1118 was rejected. The longest callback in B
was 22.43 µs. The trace cannot explain the gap. Keep this separate from
the rate transition in [#83](https://github.com/DarrylGamroth/JuliaFilterGraph/issues/83).

## What limits 4,000 Hz

There are 128,000 row cycles/s to serve, or **7.8125 µs per row** on
average. During readout rows are nominally 6.25 µs apart. Means below
use consecutive admitted probe rows in the original graph.

| Interval, µs | A | B |
|---|---:|---:|
| Callback start to next start | 11.344 | 11.607 |
| Inside callback | 2.241 | 2.276 |
| Callback end to next start | 9.103 | 9.331 |
| Publication to callback start | 8.138 | 7.881 |
| Terminal callback end to command receipt, once per frame | 2.396 | 2.524 |

The gap alone exceeded the budget. Publication to callback overlaps
the previous cycle. In 43.8% / 37.7% of adjacent pairs the next row
was already published before the prior callback ended. Adding that
interval to callback duration would double-count work.

### Where the source waits

A private diagnostic build recorded the schedule
decision, first dequeue attempt, failure errno and available ring count,
trigger entry and exit with publication counts, and ordinal
`trigger_done` timestamps. The following numbers come from two runs
of the instrumented default placement. They delivered 715 / 705 frames,
so use the original trials above for throughput.

- Mean decision lag across scheduled rows was 6.27 / 6.33 µs, with
  p99 of 13.97 / 14.39 µs. Admitted rows waited 302 / 306 µs on average
  from decision to first attempt and 307 / 311 µs to publication. The
  backlog accumulated before the first attempt. Timer delay alone cannot
  account for the observed queue.
- All 16,658 / 16,629 failed dequeues for probe rows returned `EAGAIN`.
  Every corresponding sample showed 30 available buffers out of 32.
  SDK 5 [checks queued output and HAVE_DATA before popping a buffer](https://github.com/DarrylGamroth/PipeWireAO/blob/337bd2bb1623747af6822b1d9c7844525a6b12fe/src/pipewire/stream.c#L2484-L2502).
  The ring count is sampled after failure. It cannot distinguish the two
  conditions. Increasing the loan count would leave this guard in place.
- In the 250 ms window, 16,626 / 16,604 busy trigger calls advanced
  publication by one row. The same number of successful calls advanced
  it by zero. The [driver processes output before calling ready](https://github.com/DarrylGamroth/PipeWireAO/blob/337bd2bb1623747af6822b1d9c7844525a6b12fe/src/pipewire/stream.c#L2693-L2707).
  [Reliable row transport checks completion, release and borrowed rows](https://github.com/DarrylGamroth/PipeWireAO/blob/337bd2bb1623747af6822b1d9c7844525a6b12fe/src/pipewire/impl-node.c#L2829-L2843).
  Count delivery by FIFO identity. Trigger return codes alone misclassify
  work.

### Controlled changes at 4,000 Hz

Each row uses the instrumented client, with 1,000 offered frames per
trial. The times are mean µs across adjacent probe rows. For the first
interval, start at the successful trigger return. For the last two,
split the time after callback execution at the source's ordinal
[`trigger_done`](scripts/julia_progressive_rtc_latency_client.c#L554-L574).
The kth successful return saw exactly k publications in every traced
run. These boundaries measure elapsed intervals across threads. They
cannot isolate kernel wakeup time, transport or scheduling individually.
In six cases in `diagboth` A the callback had already started at return.
The signed intervals retain that overlap.

| Variant | Commands | Return → callback | Callback | End → done | Done → next return |
|:---|---:|---:|---:|---:|---:|
| `diag` original placement | 715 / 705 | 2.814 / 2.921 | 2.193 / 2.175 | 3.978 / 3.974 | 1.953 / 2.027 |
| `diagsmall` reduced work | 768 / 785 | 2.970 / 2.877 | 0.989 / 0.942 | 4.269 / 4.244 | 1.959 / 1.901 |
| `diagsplit` command on CPU 6 | 771 / 757 | 2.746 / 2.867 | 2.168 / 2.173 | 3.187 / 3.208 | 2.045 / 2.076 |
| `diagpoll` command polling on 6 | 867 / 874 | 2.927 / 2.881 | 2.232 / 2.233 | 1.762 / 1.787 | 2.092 / 2.047 |
| `diagboth` also graph polling on 3 | 998 / 1,000 | 1.488 / 1.414 | 2.165 / 2.186 | 1.953 / 1.802 | 2.227 / 2.410 |

The reduced-work control used a 30 × 3 pupil and 360 columns in place
of 30 × 30 and 3,600. It kept the same input and command shapes but
changed the calculation. More than halving callback cost still left over
200 rejections per trial. With the full workload, moving the command
loop off the source CPU and then polling it shortened the interval
after the callback. Polling the graph loop also shortened the interval
before callback start. These changes implicate the cost of handing each
row through the reliable cycle. They do not identify a native defect.

With both loops polling and extra probes removed (`diagplain`), all
four runs passed both original gates. In the short runs 28 / 32 of
1,000 commands were late. In two 2.5 s runs all 320,000 rows published
inside the window and 9,999 of 10,000 commands arrived before recovery.
**9,704 / 7,747 commands were late** with medians of 255,673 / 251,851 ns.
The polling loops each occupied roughly a full logical CPU in a live
snapshot. This is an experimental placement. It leaves little timing
margin and does not qualify 4,000 Hz operation.

## Reproduction and audit

The 2026-12-28 runs (Pacific time) used the [isolated worker procedure](README.md#run-on-rtc)
and [published stack](QUALIFICATION.md#stack-and-placement) at
`rtc-main/JuliaFilterGraph`, branch `main`, commit
`48c25774939258222b1cd152fffe4080e5c061e8`. The sibling PipeWireAO
checkout was on `release/5.0.0` at `30c27539e`. Pre-existing edits
including profiling in both trees stayed outside the benchmark.
Julia 1.13.5 and PipeWireAO_jll 5.0.0+0 matched the qualification.
We checked an empty worker slice before each launch and verified live
affinities, SCHED_OTHER and loaded SDK paths on CPUs 1–7. CPU 1 ran
the daemon, 2 the source and command loops, 3–4 the Julia island,
5 the parameter source and 7 the harness. Only the indicated controls
used CPU 6.

For each rate in the sweep, run twice with fresh daemons. Substitute
these workload flags in the README command, retaining both gates.
Use N=1000 for `base` and N=10000 for `long` at 2,700 Hz.

```bash
--frame-rate 500 --readout-us 200 --sample-frames "$((N + 1000))" \
--overload-frame-rate "$rate" --overload-frames "$N"
```

The source changes its schedule within one graph. Negotiation stays at
16,000 rows/s and 500 commands/s. One priming and 100 warmup frames
precede the probe at sequence 102. Recovery starts at 102 + N and lasts
1,000 frames at 500 Hz. For `diagplain`, keep `rtc-source` on eventfd,
set `rtc-command` to `loop.idle=busy-spin thread.affinity=[ 6 ]` in the
private client, and set `PIPEWIREAO_CONFIG_DIR` only for the island.
Its private client.conf adds a `data.rt` loop named `rtc-graph` with
`loop.idle=busy-spin thread.affinity=[ 3 ]` alongside an eventfd default
loop and sets `filter.properties = { node.loop.name = rtc-graph }`.

[Per-phase CSV](service-limit-phases.csv) covers all 32 phase runs.
`overload` labels the probe at every rate. `published`, `pub_in_window`
and `callbacks` count rows. Other work counts are frames. Window counts
include only the phase's own work before the next nominal boundary.
Latency statistics use nearest rank on successful commands from nominal
first row to receipt, omitting p99 below 100 samples. `run_exit` repeats
the full process status for every phase. Independent replay verified
every nominal deadline, rejection, published sequence and offset, FIFO
callback and matched command. All admitted work drained. All 16 nonzero
exits were strict failures with whole-frame rejections.

A separate unmodified 500 Hz regression with 500 µs readout passed both
gates. All 323,232 callbacks and 10,101 commands matched. The 10,000
measured commands had p99 of 517,722 ns and maximum 686,049 ns, with
zero late commands. These synthetic software tests do not validate
hardware timing or numerical equivalence.

Keep the raw journals, receipts, private control patches, launch commands
and replay scripts on `rtc` through issue review in
`~/workspaces/codex/reviews/rtc-limit82.3JKlGu7N`. See `HOWTO.md`.
SHA-256 of `checksums.sha256` is
`14fc48d397f2d22fbe734615e300955b7753b29019d15c474ab508c8ce23a926`.
