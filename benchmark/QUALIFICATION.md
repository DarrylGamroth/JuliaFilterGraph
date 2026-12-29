# PipeWireAO #1 connected SDK 5 qualification

## Sustained target

Both isolated target trials passed the [strict 500 Hz procedure](README.md) on
2026-12-28 Pacific time. In each trial all 323,232 scheduled rows were
published and reached exactly one Julia callback in sequence and offset
order. All 10,101 frames produced a matched command, including one priming
frame, 100 warmup frames and 10,000 measured frames. There were no omitted
trace records, frame rejections, incomplete frames, missing commands,
zero measured commands, trigger failures or pending or reserved rows at exit.
Both gates passed and each process exited successfully.

### Sustained measurements

Each trial used a fresh private daemon. Rates negotiated at 16,000 row
blocks/s and 500 commands/s. Both sources negotiated 32 loans of 512 bytes.
The source offered the 32 rows at 15,625 ns intervals over a 500 µs
readout window every 2 ms. It did not wait for command receipt.

| Counter | Trial 1 | Trial 2, final port |
|---|---:|---:|
| Accepted triggers | 323,232 | 323,232 |
| Busy trigger returns | 94,184 | 109,573 |
| Unavailable source dequeues | 11,990 | 18,764 |
| RequestProcess commands | 92,574 | 106,657 |
| Peak pending / reserved rows, limit 64 | 10 / 32 | 11 / 32 |
| Timer catch-up expirations | 0 | 2 |
| Rows published at or after the next row deadline | 9,953 | 10,367 |
| Maximum publication lateness, ns | 164,135 | 206,782 |

The source retained pending identities across unavailable loans. Busy
returns and row lateness occurred even when every command arrived within
its frame period. Trigger counts are local bookkeeping. The source journal,
callback trace and command CSV establish delivery.

| Measured latency in ns | Median | p99 | p99.9 | Maximum |
|---|---:|---:|---:|---:|
| Trial 1, nominal first row to command | 504,005 | 523,981 | 561,378 | 573,841 |
| Trial 2, nominal first row to command | 507,863 | 541,480 | 562,384 | 571,962 |
| Trial 1, terminal publication to command | 10,040 | 28,900 | 31,340 | 35,080 |
| Trial 2, terminal publication to command | 16,580 | 32,280 | 34,590 | 38,810 |

These are nearest-rank statistics computed directly from the 10,000 raw
samples per trial. The JSON reports three-significant-figure HDR histogram
bucket values. An independent CSV replay also checked nominal deadlines,
publication order, callback identity and time bounds, command order and
all measured latency fields. Both journal and trace hashes matched the
runner receipts.

## Stack and placement

- Julia 1.13.5, FilterGraphs 0.12.2, FilterGraphAlgorithms 0.14.2,
  FilterGraphPipeWire 0.6.2, PipeWireAO 0.10.0, PipeWireAO_jll 5.0.0+0.
  The project requires Julia 1.13 and excludes the 1.10.14 LTS.
- The [published JLL](https://github.com/DarrylGamroth/PipeWireAO_jll.jl/blob/89465e03250552d53afc398e9eb65443158c4be3/README.md#L11-L14)
  pins native `337bd2bb1`. Live process maps showed artifact
  `619e9d3b458ffa48cdec0006d252bb6f6098ea9b` in every process.
- The port was developed in `rtc-main/JuliaFilterGraph` on `main` at
  `048f5d6d3`. The adjacent PipeWireAO tree was on `release/5.0.0`
  at `30c27539e`. Both had pre-existing edits including profiling.
  Neither checkout supplied the installed dependencies.
- Host `rtc`, Ryzen 9 9950X3D, Linux 6.12.122+deb13-amd64, powersave
  governor, GCC 14.2.0 with `-O3 -DNDEBUG`. The worker slice was empty
  before each run. Other Julia activity was observed on housekeeping CPUs.
  The launcher reported CPUs 1–7 using `taskset -pc $$` because this
  taskset rejected PID 0. Live snapshots showed SCHED_OTHER on all threads.
  The daemon used CPU 1, source and sink 2, island 3 and 4, parameter
  follower 5 and harness 7. The filter and data loop were pinned to 3.
- Trial 2 uses direct ThreadPinning access, explicit callback capacity,
  fresh-output checks and the final SDK 5 field casts. The two builds
  produced identical source/sink binaries. The silent follower's unused
  mask schema was corrected between trials.

## Setup and housekeeping failures

The initial setup lacked the private client configuration. After restoring
it, the row link still failed with `EINVAL`. Negotiation logs showed
identical size and stride values but different SPA types. The SDK 5 input
required Long values and the archived client offered Int. The C regression
test failed with both old fields and passed after switching them to Long.
The native source contracts and all 69 Julia assertions passed.

A diagnostic run on shared housekeeping CPUs used 5 warmup and 20 measured
frames. The strict gate failed. Sequences 5, 9, 15 and 25 were rejected in
full. At sequence 5's nominal deadline, the last published row was sequence
3, offset 42, and sequence 4 was also admitted. The remaining reservation
could not fit a new 32-row frame. All 704 published rows reached Julia in
order, with 22 matched commands and no backlog after drain. The records
localize the loss to source admission. They do not establish the cause of
the service delay.

## Pressure and recovery

On 2026-12-28 the [pressure procedure](README.md#repeat-the-pressure-and-recovery-cases)
used the final port above. The harness, Julia environment, native binaries,
fixture, callback owner and admitted-work oracle matched the final sustained
run by SHA-256. All five fresh runs used the same placement and SCHED_OTHER
policy, verified during streaming. The worker slice was idle before each.
Each run included one priming and 100 warmup frames, all commanded.

| Case | Offered frames | Source rejects | Published rows = exact callbacks | Matched commands | Strict gate |
|---|---:|---:|---:|---:|---|
| 750 Hz | 1,101 | 0 | 35,232 | 1,101 | Pass |
| 1,000 Hz | 1,101 | 0 | 35,232 | 1,101 | Pass |
| 1,500 Hz | 1,101 | 0 | 35,232 | 1,101 | Pass |
| 500 → 4,000 → 500 Hz, trial 1 | 2,101 | 320 | 56,992 | 1,781 | Fail |
| 500 → 4,000 → 500 Hz, trial 2 | 2,101 | 305 | 57,472 | 1,796 | Fail |

All five passed the admitted-work check. Both failed runs exited 1 at the
subsequent strict gate. Independent replay verified every scheduled deadline,
sequence, row offset, publication, callback and command against the original
CSVs. Rejected frames had 32 unpublished rows each and no command. All runs
ended with zero pending and reserved rows, zero trace omissions, zero trigger
failures and zero published frames missing commands.

| Case | Peak pending / reserved | Busy triggers | Unavailable dequeues | RequestProcess | Max row lateness, ns |
|---|---:|---:|---:|---:|---:|
| 750 Hz | 12 / 32 | 238 | 76 | 220 | 236,732 |
| 1,000 Hz | 14 / 32 | 420 | 78 | 389 | 225,017 |
| 1,500 Hz | 12 / 32 | 74 | 31 | 63 | 178,192 |
| Phase trial 1 | 50 / 64 | 33,241 | 33,219 | 33,097 | 595,088 |
| Phase trial 2 | 53 / 64 | 34,281 | 34,278 | 30,877 | 671,772 |

### Per-phase timing

Nearest-rank times in ns run from the nominal first row to command receipt.
Percentiles include completed frames only. The count within one frame
period includes all 1,000 offered frames in its denominator. This is a
timing diagnostic separate from the strict completeness gate.

| Measured phase | Commands | Within one period / offered | Median | p99 | Maximum |
|---|---:|---:|---:|---:|---:|
| 750 Hz | 1,000 | 1,000 / 1,000 | 498,425 | 506,410 | 517,375 |
| 1,000 Hz | 1,000 | 1,000 / 1,000 | 497,990 | 506,316 | 644,626 |
| 1,500 Hz | 1,000 | 1,000 / 1,000 | 496,353 | 506,253 | 506,525 |
| Trial 1 overload | 680 | 0 / 1,000 | 629,694 | 767,787 | 803,748 |
| Trial 1 recovery | 1,000 | 1,000 / 1,000 | 369,168 | 504,149 | 671,403 |
| Trial 2 overload | 696 | 0 / 1,000 | 608,432 | 745,458 | 880,102 |
| Trial 2 recovery | 999 | 999 / 1,000 | 513,817 | 564,696 | 770,340 |

### First divergence and recovery

The source offered 32,000 rows over 250 ms during overload, sequences
102–1101. It published 21,749 and 22,237 of them within that window.
The remaining admitted work drained into recovery. The first rejections
were sequences 106 and 105, respectively. The trials rejected 320 and 304
overload frames. No admitted overload command arrived within its 250 µs
period. These trials do not isolate the limiting component.

[Source admission](scripts/julia_progressive_rtc_latency_client.c#L655-L677)
reserves 32 slots at the first row. Each [successful publication](scripts/julia_progressive_rtc_latency_client.c#L501-L513)
releases one. With a 64-row bound, 33 or more prior reservations cause
whole-frame rejection. A separate C fixture exercised every prior count
from 0 to 64 and released all prior work immediately after the decision.
At 32 the frame fit. At 33 the full frame stayed rejected and the next
frame could start after drain.

- Trial 1 rejected sequence 1101. At the first recovery deadline, 11 prior
  rows remained unpublished. Sequence 1102 fit and its command arrived
  491,605 ns after that deadline.
- Trial 2 admitted sequence 1101. At the same boundary 35 prior rows were
  unpublished. The source rejected sequence 1102. The last overload command
  arrived 402,627 ns into recovery. Sequence 1103 and all subsequent frames
  succeeded without reconnecting. The first recovery command arrived
  2,553,615 ns after the rate change, 553,615 ns after its own deadline.

The backlog figures use publication timestamps at nominal frame deadlines.
The journal does not timestamp the admission decision itself. All 625
rejections had at least 33 prior rows unpublished at the nominal boundary.
Some frames with that much backlog at the boundary were subsequently
admitted as publications caught up before the decision.

## Scope and evidence

The requested [PipeWireAO #1](https://github.com/DarrylGamroth/PipeWireAO/issues/1)
rate matrix has now run on the published SDK. No published input was lost
before callback admission. The strict overload failures and one rejected
recovery frame remain failures of offered-load completeness. Any requirement
to accept every overload frame or guarantee the first recovery frame needs
separate source and capacity work. These synthetic software trials do not
establish a hardware latency bound or cover host changes after the release.

The local evidence directory on `rtc` is
`~/workspaces/codex/reviews/fifo-sdk5.uc3yfJoa`. It contains the
`strict1` and `strict2` receipts, affinity snapshots, raw journals,
traces, commands, replay and failed setup and housekeeping diagnostics.
The `pressure/` subdirectory holds all five new runs, the campaign
script, the independent replay, the reservation test and checksums.
The SHA-256 of `pressure/checksums.sha256` is
`6223c82a2265c14ad669e416593c4cd25cf4bcc409c49a76b4ce8b0537a035c8`.
Keep the raw data through issue review.

| SHA-256 | Final sustained trial |
|---|---|
| Harness | `80ffba12d144d1e8e4b1543a28e5dd891e2869c3f171b4e50053b8339dbb1f66` |
| Source and sink binary | `68b53ba9e54d8e45cc0808de21ab456e575c6e8ea2ceb366b415fed0e0f1fb03` |
| Arrival journal | `f9ee40903e943c8acc45ff53c8ec325879b09d300a4a4eaa8f62b6ded75ba1be` |
| Callback trace | `0e6970bc2bf88eabb2aadb3fefe30275c340062e7cfe0e43a439455b40d0a93f` |
