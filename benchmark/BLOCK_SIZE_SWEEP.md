# Progressive readout at 4,000 Hz by block size

**Eight rows per block met the 250 µs command deadline on both CPU and
CUDA in both runs.** All 40,000 pressure commands arrived on time.
It was the only tested size to do so. It also passed both completeness
gates through priming, warmup and recovery. This is a tested operating
point for [JuliaFilterGraph #82](https://github.com/DarrylGamroth/JuliaFilterGraph/issues/82)
on `rtc`, measured 2026-12-28 Pacific time. It does not establish a
worst-case bound.

At eight rows, the slowest CPU command arrived 236.939 µs after
exposure start, 36.939 µs after the final pixel. The slowest CUDA
command arrived at 248.099 µs, leaving **1.901 µs** of margin.
Use eight rows as the first candidate for longer qualification with
this workload. Production defaults remain unchanged.

## Two trials per configuration

Each cell shows trial A / trial B. Each run offered 10,000 pressure
frames. Durations are in µs, computed by nearest rank over commands
for those frames, including any that arrived during recovery.
On-time counts use all offers as the denominator. The
[trial CSV](block-size-sweep.csv) also gives rejection and late counts,
p99.9, absolute maxima, terminal publication timing and the original
whole-run exit status.

| Rows | Backend | Delivered | On time | Exposure p50 | Exposure p99 | Final pixel p50 | Final pixel p99 | Final pixel max |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 2 | CPU | 7,224 / 7,184 | 0 / 0 | 590.445 / 595.562 | 718.762 / 726.764 | 390.445 / 395.562 | 518.762 / 526.764 | 540.853 / 648.525 |
| 2 | CUDA | 6,107 / 6,128 | 0 / 0 | 733.191 / 725.170 | 856.792 / 857.987 | 533.191 / 525.170 | 656.792 / 657.987 | 669.356 / 680.627 |
| 4 | CPU | 10,000 / 10,000 | 10,000 / 9,994 | 215.590 / 213.612 | 223.184 / 222.837 | 15.590 / 13.612 | 23.184 / 22.837 | 34.862 / 196.016 |
| 4 | CUDA | 10,000 / 9,994 | 10,000 / 9,836 | 231.893 / 234.260 | 240.783 / 279.319 | 31.893 / 34.260 | 40.783 / 79.319 | 49.652 / 516.338 |
| 8 | CPU | 10,000 / 10,000 | 10,000 / 10,000 | 215.855 / 216.131 | 225.778 / 226.353 | 15.855 / 16.131 | 25.778 / 26.353 | 36.939 / 28.159 |
| 8 | CUDA | 10,000 / 10,000 | 10,000 / 10,000 | 227.214 / 227.905 | 239.414 / 240.060 | 27.214 / 27.905 | 39.414 / 40.060 | 42.459 / 48.099 |
| 16 | CPU | 10,000 / 10,000 | 10,000 / 9,995 | 222.463 / 222.422 | 232.996 / 233.721 | 22.463 / 22.422 | 32.996 / 33.721 | 46.702 / 182.470 |
| 16 | CUDA | 10,000 / 10,000 | 10,000 / 9,999 | 231.093 / 230.976 | 242.079 / 242.239 | 31.093 / 30.976 | 42.079 / 42.239 | 44.110 / 50.338 |
| 32 | CPU | 10,000 / 10,000 | 10,000 / 9,989 | 234.255 / 235.482 | 245.155 / 246.212 | 34.255 / 35.482 | 45.155 / 46.212 | 46.409 / 236.874 |
| 32 | CUDA | 10,000 / 10,000 | 9,994 / 9,967 | 233.988 / 234.512 | 246.122 / 246.818 | 33.988 / 34.512 | 46.122 / 46.818 | 50.638 / 51.262 |
| 64 | CPU | 10,000 / 10,000 | 0 / 0 | 254.911 / 255.882 | 264.685 / 266.961 | 54.911 / 55.882 | 64.685 / 66.961 | 125.090 / 126.882 |
| 64 | CUDA | 10,000 / 10,000 | 9,348 / 9,290 | 246.269 / 246.332 | 256.236 / 256.520 | 46.269 / 46.332 | 56.236 / 56.520 | 88.790 / 90.492 |

The **64-row** entries use a private one-block control. The other sizes
use the released algorithms.

## What changed

- Two rows require 128,000 graph cycles/s. Both backends rejected
  whole frames and missed every pressure deadline. Eight rows cut
  that to 32,000 cycles/s while still allowing work during readout.
- Four rows gave the lowest CPU median, but trial B missed its first
  six deadlines. CUDA B rejected six frames and returned 158 late.
  Around the CUDA misses the trace contains a 218.020 µs callback at
  sequence 4145 and a separate 269.531 µs gap before offset 32 of
  sequence 4220. The traces locate the stalls without identifying
  their cause.
- Increasing block height reduces handoffs but leaves more work
  until the last pixel. CPU median terminal callback duration rose
  from about 8.7 µs at eight rows to more than 23 µs at 32 rows.
  In the 32-row CUDA A run, all six late commands spent under 40 µs
  after terminal publication. About 11.5 µs between final pixel and
  publication was enough to push them past 50 µs.
- Waiting for a whole frame left only 50 µs for the entire calculation,
  transport and command return. Both backends delivered every pressure
  frame, but CPU missed every deadline and CUDA missed 652 / 710.
  A throughput-only test would miss this distinction.

## What the clocks mean

The benchmark uses a synthetic 64 × 64 detector with uniform 200 µs
readout. There is no physical shutter, integration time or camera DMA
timestamp. Exposure start here means the start of that scheduled readout.
An r-row block becomes available only after all r rows have arrived.

For B = 64 / r blocks per frame and Δ = 200,000 / B ns, the
[source](scripts/julia_progressive_rtc_latency_client.c#L178-L190)
records the nominal **first block** time in the journal. The source
spaces successive block deadlines by Δ and successive frame starts by
250,000 ns during the probe. For each command the replay uses

```text
exposure start       = first nominal block time − Δ
final pixel arrival  = last nominal block time = exposure start + 200,000 ns
exposure latency     = command receipt − exposure start
final pixel latency  = command receipt − final pixel arrival
on time              = exposure latency ≤ 250,000 ns
```

This includes timer lateness, queued work, pixel generation and source
publication delay after the last nominal arrival. The last block cannot
be published early. For the one-block case, the entire frame becomes
available at 200 µs. Using first block time as exposure start would
give this case a 200 µs head start. Using terminal **publication** as
final arrival would hide source backlog. The CSV reports this additional
transport measurement separately. Compare the two-row results with the
[earlier CUDA comparison](CUDA_COMPARISON.md) by adding 6.25 µs to its
first-block-to-command latencies.

## Reproduction

Use JuliaFilterGraph `48c25774939258222b1cd152fffe4080e5c061e8` on
`main` in `rtc-main/JuliaFilterGraph`. The earlier benchmark reports
and unrelated profiling changes were already present. This study used
private benchmark copies on `rtc` and left the installed libraries and
production defaults unchanged.

- Use the [isolated procedure](README.md#run-on-rtc), Julia 1.13.5 and
  the [released asynchronous adapter](CUDA_COMPARISON.md#reproduce)
  with CUDA.jl 6.6.0 and an RTX 3080. Keep CPU pyramid measurement,
  221 × 3,600 Float32 reconstruction and the CPU leaky integrator.
  Only dense reconstruction moves to CUDA. The adapter waits for the
  final result once per admitted frame. Use no per-block wait override.
- Set both the native `ROW_BLOCK_ROWS` and fixture `row_block_rows`
  to r and set `blocks_per_sample` to B. Match the runner's block height,
  blocks per frame, expected loan size (256r bytes) and negotiated source
  rate (500B blocks/s). Keep 32 source loans, two pending frames, FIFO
  delivery, no CPU helper workers and both original gates. Rebuild clients
  per size on housekeeping CPUs.
- The released pyramid row plan requires r < 64. For the single-block
  control only, use a private FilterGraphAlgorithms 0.14.2 copy that
  permits equality in `pyramid_pixel_row.jl` and use `:complete_frame`
  preparation. All other cases use the released packages and
  `:row_block` preparation. No calculation or terminal check was changed.
- Verify CPUs 1–7 with `rtc-run`. Use SCHED_OTHER, daemon on 1, source
  and sink on 2, island on 3–4, parameter source on 5 and runner on 7.
  Each run has a fresh graph. Place one priming and 100 warmup frames
  at 500 Hz before 10,000 pressure frames at 4,000 Hz and 1,000 recovery
  frames at 500 Hz. Keep the schedule open loop across rate changes.

```sh
--frame-rate 500 --readout-us 200 --sample-frames 11000 \
--overload-frame-rate 4000 --overload-frames 10000 \
--require-success --require-admitted-work
```

Trial A tested 8, 16, 32, 4, 2 and 64 rows, alternating which backend
ran first. Trial B reversed all 12 launches. Each trial used the same
rate schedule. The negotiated base remains 500 frames/s. The native
source switches to 4,000 Hz for sequences 102 through 10101, then
returns to 500 Hz without reconnecting.

## Verification and scope

The 24 runs offered 240,000 pressure frames. Of those, 13,363 were
rejected at source before publication, 178,412 returned on time and
48,225 returned late. All 2,092,480 published pressure blocks reached
exactly one Julia callback in FIFO order. Every admitted frame returned
one command. All runs drained. No CUDA frame fell back to CPU.

Seven runs failed the original strict completeness gate. Both two-row
pairs and four-row CUDA B rejected pressure frames. Both 64-row CUDA
trials rejected 17 warmup frames each, and two-row CUDA B rejected 19
warmup frames. These three runs had first-frame terminal callbacks
lasting about 41 ms, consistent with the [earlier startup observation](CUDA_COMPARISON.md#startup-recovery-and-release-check).
No unpublished backlog remained at any pressure boundary. All 24 runs
returned all 1,000 recovery commands within their 2 ms periods. Late
commands alone do not fail the completeness gate.

Before live timing, a separate 64-frame replay per configuration
checked the deterministic pixels and controller against the
[numerical reference](CUDA_COMPARISON.md#isolated-computation-and-synchronization-checks).
Maximum absolute command error was below 2.28 × 10⁻⁷. After timing,
independent replay checked all block deadlines, sequence and offset
pairs, command identities and both latency distributions. A second
calculation used the native command CSV and the last nominal block of
the priming frame to reconstruct exposure starts independently. This
is software evidence for a synthetic input. It does not validate
camera or actuator timing.

Retain the 320 MiB evidence directory on `rtc` through issue review
at `~/workspaces/codex/reviews/rtc-blocks82.oOW6HdAF`. See `HOWTO.md`
for raw data, receipt validation and reproduction.
The SHA-256 of `checksums.sha256` is
`4fc6578ba15237a2441cf2b4cda6ac4f360e2de07f42f4983de2c85bceae6e6c`.
