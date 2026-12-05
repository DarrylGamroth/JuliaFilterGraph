# Servicing exposure deadlines from the fast PipeWire driver

A 2 kHz PipeWire driver can retire an incomplete slow exposure even when all
its sensors are silent. Its 500 µs period is too coarse to reliably admit
measurements that become available with only 50 µs left. Keep servicing the
scheduled owner on fast wakes for silence and on serialized input arrivals
for prompt measurement updates. A second periodic clock was unnecessary for
the simulated receiver's 100 ms command-age limit.
The [independent sensor-port experiment](INGRESS.md) measures arrival-triggered
updates on four native links.

## Measured CAL2 replay

The source and a separate simulated actuator exchanged FP32 vectors over a
native PipeWire link on an isolated daemon. The host ran Julia 1.13.4 on a
shared Linux Ryzen 7 6800H with ordinary scheduling. The graph used the four
CAL2 LLOWFS modal controllers and replayed 30 recorded residuals and
exposure-averaged applied commands. To exercise independently identified
contributors, the fixture split each residual into odd and even modes and
summed them before the controller. Fast callbacks observed scheduled input
arrivals. The optical loop, independent camera transports, mirror projection
and physical actuator were outside this measurement.

Each run offered 1,024 exposures at 2 ms intervals, including a separate
sensor restart, a schedule restart with delayed old data, duplicates, late
frames, total silence and two overdue exposures serviced together. After a
deliberate 100.5 ms service pause, the receiver had to retain its last command
and accept the next fresh measurement. The input deadline was exclusive at
750 µs after shutter close. The simulated actuator enforced an inclusive
100 ms maximum age from shutter close. The sender also enforced the 0.2 nm
coefficient limit. The host and receiver timestamps shared one monotonic clock.

We ran both expiry policies three times at each shutter phase. Phase is the
shutter epoch offset from the first observed callback. Each entry below counts
admitted measurements over offered measurements across six runs.

| Final input available after shutter close | 0 µs phase | 275 µs phase |
| --- | ---: | ---: |
| By 200 µs, ordinary arrivals including duplicates and reversed order | 3,040 / 3,060 | 3,057 / 3,060 |
| At 700 µs, 50 µs before the deadline | 0 / 762 | 698 / 762 |

The driver delivered 52,320 callbacks over 52,498 native slots. Of the
12,288 offered exposures, 41 had already expired at registration and 12 were
cancelled by the schedule restart. The two policies together admitted 6,795
measurements. Hold-last retained state on 2,712 expiries and predict-only
advanced the controller on 2,728. All twelve runs recovered after the blackout.
The six aged predictions were withheld before queueing.

| Pooled timing outside deliberate service pauses | Observations | Median | p99 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Native slot to observed fast wake | 49,838 | 18.7 µs | 54.7 µs | 366 µs |
| Deadline to retirement of a silent exposure | 1,519 | 288 µs | 494 µs | 533 µs |
| Decision to pre-queue age check | 9,505 | 13.4 µs | 60.4 µs | 78.13 ms |
| Shutter close to simulated application | 9,505 | 1.006 ms | 1.740 ms | 81.08 ms |

Wake latency describes callbacks that ran. Missed native slots are counted
separately. These pooled nearest-rank percentiles describe this host under
load. They do not establish a worst-case latency for an instrument.

A native source-queue return and a receiver application are separate events.
All 9,511 source handoffs in the final series reached the receiver within
the 100 ms budget. Across two preceding series, 3 of 18,763 handoffs had no
receipt. The series that captured post-queue timestamps also recorded the
corresponding drain timeouts. A separate control stalled every nineteenth
source callback for 6 ms. All 52 stalled commands returned successfully from
the queue and went unobserved at the receiver in that run. This reproduces
loss under a scheduling disruption at the sender and receiver boundaries.

A follow-up trace localized the first missing predict-only receipt. Command 1
was a measured update. The queue call returned while its source callback was
still active. The 2 kHz driver started subsequent cycles before that callback
finished. PipeWire then published command 1 and the next predicted command
61–83 µs apart in three reproductions. The simulated sink dequeued command 2
and had no native input dequeue for command 1. The first handoff was lost
before receiver decoding or the receiver's age check.

The independent trace replay checked every registration, contributor
identity, deadline decision and available transport record. All received
FP32 vectors matched their staged values exactly. Neither an expired nor a
duplicate command was applied in the deliberate fault controls. A confirmed
application here is the simulated endpoint's acceptance time. Physical mirror
response would need a hardware timestamp.

## First command on a cold replay

A fresh Julia process with synthetic startup frames and the probe replay
removed reproduced compilation inside the first sender callback. Thread CPU
and Julia compilation counters attributed 1.81 ms of its 1.82 ms after
queueing to compilation of a receipt-bookkeeping assignment. A later trace
isolated another 4.6 ms of first-use compilation in the scheduled output
availability check before queueing the first measured command.

The example compiles the concrete graph and transport callbacks before
starting the replay. The source and receiver first enter idle PipeWire cycles
to establish readiness. The recorded exposures start on the next driver wake
after admission. The simulated receiver verifies commands with the loop open.
The model takes its applied-command input from the recorded CAL2 data.

Three fresh Julia 1.13.4 processes ran the 1,024-exposure CAL2 replay on
private 2 kHz cores with the standard Julia sysimage and no synthetic warmup.
Every first command came from a measurement and reached the receiver with
the expected payload. The sender reached its completion marker 49.3–51.5 µs
after the scheduled wake. The first receipt followed the sender's queue
return by 470.1–472.8 µs. Across all three runs, the receiver applied 3,062 of
3,063 queued commands and applied none after expiry. The sole miss was
command 557 in one run. Its sender finished 121.4 µs into its slot, and the
next scheduled driver callback was absent from the trace.

### Skipped client callbacks after rebasing

On JuliaFilterGraph main at `5d50085`, three fresh private-core predict-only
runs delivered all 3,063 queued commands. The first sender finished
45.2–57.2 µs after its scheduled wake. The client missed three driver
positions across the runs, including one that delayed a receipt to 1.46 ms
after queue return. The runs used recorded CAL2 input, open integrators,
the 500 µs driver period and no synthetic warmup.

A longer replay on PipeWireAO `72a4850e6` reproduced an on-time send followed
by a missing callback and receipt. Times below are relative to the
scheduled start of driver cycle 265.

| Elapsed | Native observation |
| ---: | --- |
| 85.4 µs | The sender finished command 5 in cycle 265. |
| 516.6 µs | The daemon signalled cycle 266. |
| 1,011.4 µs | The daemon signalled cycle 267 with both client activations for 266 still pending. |
| 1,358.5 µs | The client read two eventfd notifications in one read and processed cycle 267. |
| 1,368.7 µs | Command 6 overwrote the unread command 5 in the same slot of the asynchronous Link. |
| 1,541.7 µs | The receiver accepted command 6. |

The normal-priority Julia ThreadLoop hosted both client callbacks. It used
only 51.8 µs of thread CPU between its reads in cycles 265 and 267, so it
spent at least 790 µs off CPU after the cycle 266 signal. The daemon advanced
both graph cycles. An eventfd read returns the number of pending wakes, but
PipeWire processes the current activation once. The asynchronous Link
alternates two I/O records by cycle parity. When the receiver misses the
intervening cycle, a fresh command can replace an unread one. The older
command 557 had the same trace signature up to the skipped client position.
Its run did not collect eventfd and port-level evidence.

One longer diagnostic also recorded a separate 23.5 ms sender callback
with 23.4 ms of thread CPU after it had queued a command. Two longer
diagnostics failed the clock-grid check, one with a timestamp one slot
ahead of its cycle counter and one with a repeated cycle counter. The
three short validation runs passed the full receipt and clock checks.

### Allocation-free correction path

An allocation profile of the 256-exposure CAL2 replay counted 8,929
Julia heap allocations on the ThreadLoop that ran the sender and receiver.
Scheduled input admission, decision and metadata dispatch, and filter
publication and receipt contributed to that count. The same profile recorded
zero allocations on that task after the fixes, with Julia's collector enabled.
The test exercised measured and predict-only commands, missing and duplicate
inputs, and idle cycles with open integrators and no synthetic warmup.

Graph preparation, port setup and trace export may allocate outside the
correction interval. Julia work that must allocate while corrections are
active needs a separate process to avoid sharing the controller's collector.

Two unprofiled replays with the client ThreadLoop at FIFO priority 10
delivered all 9,210 queued commands with zero skipped driver positions.
The first sender finished 33.5–34.4 µs into its 500 µs slot. Three wakes
arrived after their slot, including two that sent commands. A second
8,192-exposure trial failed the clock-grid check. It skipped 661 driver
positions, missed 26 receipts and rejected one out-of-order receipt.
The longest sender callback took 263 µs and the latest wake arrived
9.1 ms after its slot. These runs qualify the allocation change and
leave the 500 µs scheduling requirement open.

## Reproduce

From the repository root, prepare the public package test environment in a
temporary directory and run the self-contained two-mode example on Linux.
Native packing requires PipeWireAO.jl with `queue_ndarray!` and a matching
PipeWireAO build that exports `pw_filter_queue_ndarray`. The rebased runs
used binding commit `8f5acec` and native commit `72a4850e6`. The allocation
check uses binding commit `1f9faf9` or later. When using local sources,
develop the binding in the test environment and override the PipeWireAO
JLL artifact with the native installation prefix. The example starts its
private daemon from that artifact.

```sh
envdir=$(mktemp -d)
cp julia/FilterGraphPipeWire/test/Project.toml "$envdir/"
julia --startup-file=no --project="$envdir" .github/scripts/prepare_cpu_tests.jl
example=examples/multirate-exposure
julia --startup-file=no --threads=2,1 --project="$envdir" "$example/run-live.jl" "$envdir/hold" hold_last
python3 "$example/check-live.py" --run hold_last "$envdir/hold"
```

For a calibrated replay, append `BANK.tsv SAMPLES.tsv 1024 PHASE_NS` to the
Julia command. Each bank row is one mode in the documented
[modal LQG coefficient order](../../julia/FilterGraphAlgorithms/src/algorithms/control/modal_lqg.jl).
A sample row contains the modal residuals followed by the realized mean
commands, in the same mode order and units as the bank. Set the policy to
`predict_only` to advance the calibrated model on missing samples. Use a new
output directory for each run. The checker fails on any missing receipt by
default. Add `--require-first-receipt` to also require an on-time sender and a
receipt for the first exposure's measured command. The `--allow-unreceived`
option reports each unobserved handoff while checking every observed
application.

The earlier phase sweep traces, calibration inputs and verification scripts
are in the separate evidence archive `scheduled-pipewire-driver-20261201.tar.gz`
(SHA-256 `e7c5c0522d3a68149abb8e268fc53abda09dd7edf32ff9d14971dd5f760593a2`).
